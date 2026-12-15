"""Candidate-aware L3 cross-attention over pre-cutoff user history."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import gc
import json

import numpy as np
import polars as pl
import torch
from torch import nn

from recommender.candidates.als import fit_als
from recommender.candidates.neural.sequential_data import (
    CONTEXT_KEYS,
    build_sequences,
)
from recommender.candidates.tiny_two_tower import lookup_vectors
from recommender.validation import HOUR_US, build_requests
from recommender.ranking.neural_reranker import RankingData


CACHE_VERSION = "cross_context_v1"


@dataclass
class CrossRankingData(RankingData):
    """
    Reuse the existing flat L3 dataset and add compact history context.

    Each item vector is stored only once per day. Candidate and history
    indices point into the same local item table; index 0 is padding.
    """

    vectors: np.ndarray
    known: np.ndarray
    candidate_indices: np.ndarray
    anchor_indices: np.ndarray
    history_indices: np.ndarray
    event_codes: np.ndarray
    time_features: np.ndarray

    def batch(self, groups: np.ndarray, device: torch.device) -> dict:
        batch = super().batch(groups, device)
        cand = self.candidate_indices[batch["positions"]]
        anchor = self.anchor_indices[groups]
        hist = self.history_indices[groups]

        def tensor(array):
            return torch.from_numpy(array).to(device)

        # The existing train_epoch/predict_topk call model(batch["x"]).
        # Change only x, preserving all the original grouping/masks/labels.
        batch["x"] = {
            # Let: B - batch size, K - n_candidates, L - history_len, D - als embedding dim
            "tabular": batch["x"],  # (B, K, n_features)
            "candidate_vectors": tensor(self.vectors[cand]),  # (B, K, D)
            "anchor_vectors": tensor(self.vectors[anchor]),  # (B, D)
            "history_vectors": tensor(self.vectors[hist]),  # (B, L, D)
            "candidate_ids": tensor(cand),  # (B, K)
            "anchor_ids": tensor(anchor),
            "history_ids": tensor(hist),  # (B, L)
            "candidate_known": tensor(self.known[cand]),
            "anchor_known": tensor(self.known[anchor]),
            "history_known": tensor(self.known[hist]),
            "events": tensor(self.event_codes[groups].astype(np.int64)),  # (B, L)
            "time": tensor(self.time_features[groups]),  # (B, L, 3)
        }

        return batch


def context_fingerprint(
    data: RankingData,
    history_path: Path,
    cutoff: int,
    max_len: int,
    als_gpu: bool,
) -> str:
    """Reject cached arrays when the cutoff or ordered shortlist changes."""

    stat = history_path.stat()
    digest = sha256(
        json.dumps(
            [
                CACHE_VERSION,
                str(history_path.resolve()),
                stat.st_size,
                stat.st_mtime_ns,
                cutoff,
                max_len,
                als_gpu,
                pl.__version__,
                np.__version__,
            ]
        ).encode()
    )

    # Alignment matters: the same set of candidates in a different
    # order is a different cache.
    digest.update(np.ascontiguousarray(data.item_ids).tobytes())
    digest.update(np.ascontiguousarray(data.offsets).tobytes())

    for rid in data.request_ids:
        digest.update(rid.encode())
        digest.update(b"\0")

    return digest.hexdigest()


def prepare_context(
    data: RankingData,
    history_path: Path,
    cutoff: int,
    max_len: int = 32,
    als_gpu: bool = True,
    cache_path: Path | None = None,
) -> CrossRankingData:
    """Construct pre-cutoff history context without materializing Q x K x L.

    The raw ALS coordinates are used only to compute cosine similarities
    inside the model. They never enter a trainable linear layer.
    """

    if max_len < 1:
        raise ValueError("max_len must be positive")

    history_path = Path(history_path)

    fingerprint = context_fingerprint(data, history_path, cutoff, max_len, als_gpu)

    if cache_path is not None:
        cache_path = Path(cache_path)

        if cache_path.is_file():
            with np.load(cache_path, allow_pickle=False) as cache:
                if cache["fingerprint"].item() == fingerprint:
                    print(f"Loading Cross-Encoder context: {cache_path}")

                    arrays = {
                        name: cache[name]
                        for name in cache.files
                        if name != "fingerprint"
                    }

                    return CrossRankingData(**vars(data), **arrays)

    history = pl.scan_parquet(history_path)

    # Reconstruct the same historical requests as L1/L2.
    # Do not use any targets to build user context.
    ordered = pl.DataFrame({"request_id": data.request_ids})

    requests = ordered.join(
        build_requests(history, cutoff),
        on="request_id",
        how="left",
        maintain_order="left",
        validate="1:1",
    )

    if requests["anchor_item_id"].null_count():
        raise ValueError("Some L2 request IDs have no historical anchor")

    sequences = build_sequences(
        history=history,
        cutoff=cutoff,
        max_len=max_len,
        lookback_days=14,
        contexts=requests,
    )

    aligned = requests.join(
        sequences,
        on=CONTEXT_KEYS,
        how="left",
        maintain_order="left",
        validate="m:1",
    )

    if aligned["request_id"].to_list() != data.request_ids:
        raise ValueError("History sequence alignment changed request order")

    n = len(data)
    sequence_ids = np.zeros((n, max_len), dtype=data.item_ids.dtype)
    events = np.zeros((n, max_len), dtype=np.uint8)

    # Three time channels: age, previous event gap, time relative to anchor.
    time_features = np.zeros((n, max_len, 3), dtype=np.float32)

    anchor_ids = aligned["anchor_item_id"].to_numpy()

    rows = aligned.select("anchor_view_offset_us", "items", "events", "times")

    for i, (anchor_time, items, event_types, times) in enumerate(rows.iter_rows()):
        if not items:
            continue

        size = len(items)
        times = np.asarray(times, dtype=np.int64)

        # All events strictly before the cutoff
        if np.any(times >= cutoff):
            raise ValueError("Future event in sequence")

        if size > max_len:
            raise ValueError("Sequence longer than max_len")

        sequence_ids[i, :size] = items

        # 0: padding, 1: view, 2: favorite, 3: first text message, 4: unknown event
        event_types = np.asarray(event_types, dtype=np.uint8)
        events[i, :size] = np.where(event_types == 0, 4, event_types)

        gaps = np.diff(times, prepend=times[0]) / HOUR_US
        relative_time = (times - anchor_time) / HOUR_US

        # Age - сколько времени прошло с момента события до cutoff
        time_features[i, :size, 0] = np.log1p((cutoff - times) / HOUR_US)
        # Gap - интервал между текущим и предыдущим событиями
        time_features[i, :size, 1] = np.log1p(np.maximum(gaps, 0))
        # Relative time - время события относительно просмотра anchor
        time_features[i, :size, 2] = np.sign(relative_time) * np.log1p(
            np.abs(relative_time)
        )

    valid = events != 0

    # A cold item still needs its own index, to retain exact ID matches
    # even when it has no ALS vector.
    item_vocab = np.unique(
        np.concatenate(
            [
                data.item_ids,
                anchor_ids,
                sequence_ids[valid],
            ]
        )
    )

    candidate_indices = (np.searchsorted(item_vocab, data.item_ids) + 1).astype(
        np.int32
    )

    anchor_indices = (np.searchsorted(item_vocab, anchor_ids) + 1).astype(np.int32)

    history_indices = np.zeros_like(sequence_ids, dtype=np.int32)

    history_indices[valid] = (
        np.searchsorted(item_vocab, sequence_ids[valid]) + 1
    ).astype(np.int32)

    del requests, sequences, aligned, rows, sequence_ids
    gc.collect()

    # Each day uses only its own pre-cutoff ALS snapshot.
    factors = fit_als(
        history=history,
        cutoff=cutoff,
        use_gpu=als_gpu,
    )

    item_vectors, has_vector = lookup_vectors(item_vocab, factors)

    # Reserve index zero for padding.
    vectors = np.zeros(
        (len(item_vocab) + 1, item_vectors.shape[1]),
        dtype=np.float32,
    )
    vectors[1:] = item_vectors

    known = np.zeros(len(item_vocab) + 1, dtype=bool)
    known[1:] = has_vector

    del factors, item_vectors, has_vector, item_vocab
    gc.collect()

    arrays = {
        "vectors": vectors,
        "known": known,
        "candidate_indices": candidate_indices,
        "anchor_indices": anchor_indices,
        "history_indices": history_indices,
        "event_codes": events,
        "time_features": time_features,
    }

    print(
        f"Context: {n:,} queries, {len(vectors) - 1:,} unique items, "
        f"{valid.sum():,} events, "
        f"{known[1:].mean():.2%} ALS-vector coverage"
    )

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)

        # Atomic replacement: do not leave partial caches after a crash.
        temp = cache_path.with_suffix(".tmp.npz")

        np.savez(
            temp,
            fingerprint=np.asarray(fingerprint),
            **arrays,
        )
        temp.replace(cache_path)

    return CrossRankingData(**vars(data), **arrays)


class CandidateCrossEncoder(nn.Module):
    """Candidate-aware cross-attention with an exactly initialized L2 residual."""

    def __init__(
        self,
        mean: np.ndarray,
        std: np.ndarray,
        max_len: int = 32,
        hidden: int = 64,
        n_heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()

        if hidden % n_heads != 0:
            raise ValueError("hidden must be divisible by n_heads")

        self.hidden = hidden
        self.n_heads = n_heads
        self.head_dim = hidden // n_heads

        self.register_buffer("mean", torch.from_numpy(mean))
        self.register_buffer("std", torch.from_numpy(std))

        self.event_embedding = nn.Embedding(
            num_embeddings=5,
            embedding_dim=8,
            padding_idx=0,
        )

        self.position_embedding = nn.Embedding(
            num_embeddings=max_len, embedding_dim=hidden
        )

        # Event embedding (8), temporal channels (3), anchor cosine (1),
        # exact anchor match (1), ALS-vector availability (1).
        self.history_project = nn.Linear(14, hidden)

        # Bidirectional history context attention is safe: every
        # token occured before the cutoff, and we are not predicting next tokens.
        self.history_encoder = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=n_heads,
            dim_feedforward=2 * hidden,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        # Tabular values + missing flags + anchor-item sim
        # + candidate & anchor embedding availability.
        self.candidate_encoder = nn.Sequential(
            nn.Linear(2 * len(mean) + 3, 2 * hidden),
            nn.LayerNorm(2 * hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * hidden, hidden),
            nn.GELU(),
        )

        self.q_proj = nn.Linear(hidden, hidden)
        self.k_proj = nn.Linear(hidden, hidden)
        self.v_proj = nn.Linear(hidden, hidden)

        self.pair_bias = nn.Linear(3, n_heads, bias=False)

        # Candidate representation, attended history, weighted pair
        # features for each head, and three interaction summaries.
        self.head = nn.Sequential(
            nn.Linear(2 * hidden + 3 * n_heads + 3, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        missing = ~torch.isfinite(x)
        x = torch.where(missing, 0.0, x)

        x = torch.sign(x) * torch.log1p(torch.abs(x))
        x = ((x - self.mean) / self.std).clamp(-8, 8)
        x = torch.where(missing, 0.0, x)

        return torch.cat([x, missing.float()], dim=-1)

    def forward(self, x: dict) -> torch.Tensor:
        tabular = x["tabular"]
        base_score = tabular[..., -1]

        candidate = x["candidate_vectors"]  # B x K x D
        history = x["history_vectors"]  # B x L x D
        anchor = x["anchor_vectors"]  # B x D

        events = x["events"]
        history_mask = events != 0

        # ALS coordinates never enter the neural projections:
        # only cosine similarities computed within this snapshot.

        # For each history event calc similarity with anchor item
        # Shape: (B, L)
        anchor_history_cos = (history * anchor[:, None, :]).sum(-1)

        anchor_candidate_cos = (candidate * anchor[:, None, :]).sum(-1)

        exact_anchor = (x["history_ids"] == x["anchor_ids"][:, None]) & history_mask

        # Unite all history event features
        tokens = torch.cat(
            [
                self.event_embedding(events),  # 8
                x["time"],  # 3
                anchor_history_cos.unsqueeze(-1),  # 1
                exact_anchor.float().unsqueeze(-1),  # 1
                x["history_known"].float().unsqueeze(-1),  # 1
            ],
            dim=-1,
        )

        length = tokens.size(1)
        position = torch.arange(length, device=tokens.device)

        tokens = (
            self.history_project(tokens) + self.position_embedding(position)[None, :, :]
        )

        # Prevent a fully masked Transformer sequence for empty history.
        # The real mask is still used for candidate cross-attention below.
        padding = ~history_mask
        padding = padding.clone()
        padding[:, 0] = False

        states = self.history_encoder(tokens, src_key_padding_mask=padding)

        states = states.masked_fill(~history_mask[..., None], 0.0)

        anchor_available = x["anchor_known"][:, None].expand_as(x["candidate_known"])

        candidate_features = torch.cat(
            [
                self.normalize(tabular),  # 45 + 45 missing indicators
                anchor_candidate_cos.unsqueeze(-1),  # 1
                x["candidate_known"].float().unsqueeze(-1),  # 1
                anchor_available.float().unsqueeze(-1),  # 1
            ],
            dim=-1,
        )

        # (B, K, hidden)
        # Each candidate gets its own representation
        candidate_state = self.candidate_encoder(candidate_features)

        # Interaction features: (B, K, L)
        # Calc similarity between each candidate and each history event
        cosine = torch.bmm(candidate, history.transpose(1, 2))

        # Exact ID match: useful for repeated interactions and cold-start items
        # without ALS-embeddings.
        exact = (
            x["candidate_ids"][:, :, None] == x["history_ids"][:, None, :]
        ) & history_mask[:, None, :]

        both_known = (
            x["candidate_known"][:, :, None]
            & x["history_known"][:, None, :]
            & history_mask[:, None, :]
        )

        # Unite three interaction features
        # Shape: (B, K, L, 3)
        pair = torch.stack(
            [
                cosine,
                exact.float(),
                both_known.float(),
            ],
            dim=-1,
        )

        # Candidate queries, context keys/values. Histories are encoded
        # once per user/query, rather than once for every candidate.
        b, k, _ = candidate_state.shape

        # Q, K, V projections
        q = self.q_proj(candidate_state).reshape(b, k, self.n_heads, self.head_dim)
        keys = self.k_proj(states).reshape(b, length, self.n_heads, self.head_dim)
        values = self.v_proj(states).reshape(b, length, self.n_heads, self.head_dim)

        # Attention logits: standard scaled dot-product attention.
        # For each batch element, each attention head we obtain a separate importance score for each hist event.
        logits = torch.einsum("bkhd,blhd->bhkl", q, keys) / self.head_dim**0.5

        # Add our three (3 -> n_heads proj) explicit interaction features between candidate and history item
        logits = logits + self.pair_bias(pair).permute(0, 3, 1, 2)

        valid = history_mask[:, None, None, :]

        # Softmax over the history events: each candidate gets its own attention distribution over history
        logits = logits.masked_fill(~valid, -1e9)
        attention = logits.softmax(dim=-1) * valid

        # Get Values corresponding to attention
        context = torch.einsum("bhkl,blhd->bkhd", attention, values).reshape(
            b, k, self.hidden
        )

        # Also pass candidate-specific interaction information through
        # the values path, not only as bias on attention probabilities.
        # For each attn head we calc weighted mean of 3 pair features:
        # cosine sim, exact match, ALS availability
        pair_summary = torch.einsum("bhkl,bklc->bkhc", attention, pair).reshape(
            b, k, self.n_heads * 3
        )

        # Max similarity for each candidate with history item
        max_cosine = cosine.masked_fill(~both_known, -1.0).amax(-1)

        max_cosine = torch.where(both_known.any(-1), max_cosine, 0.0)

        # Has the user interacted with this candidate
        repeat_count = exact.sum(-1).float()

        summary = torch.stack(
            [
                max_cosine,
                (repeat_count > 0).float(),
                torch.log1p(repeat_count),
            ],
            dim=-1,
        )

        # Combine everything: total 143
        combined = torch.cat(
            [
                candidate_state,  # 64
                context,  # 64
                pair_summary,  # 12
                summary,  # 3
            ],
            dim=-1,
        )

        # Residual
        delta = self.head(combined).squeeze(-1)

        return base_score + delta
