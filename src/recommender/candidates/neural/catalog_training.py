"""Segment-wise Two-Tower with point-in-time ALS inputs and exact softmax."""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import polars as pl
import torch
from torch import nn
from torch.nn import functional as F

from recommender.candidates.als import ALSFactors
from recommender.candidates.baseline import build_personal
from recommender.candidates.tiny_two_tower import build_query_inputs, lookup_vectors
from recommender.validation import DAY_US, SEGMENT


class CatalogTwoTower(nn.Module):
    """Learn rotation-invariant query weights, item priors and exact-ID scores."""

    def __init__(self):
        super().__init__()
        self.query_gate = nn.Sequential(nn.Linear(3, 16), nn.Tanh(), nn.Linear(16, 1))
        self.item_bias = nn.Sequential(nn.Linear(4, 32), nn.Tanh(), nn.Linear(32, 1))
        self.repeat_bias = nn.Sequential(nn.Linear(3, 32), nn.Tanh(), nn.Linear(32, 1))
        for head in (self.query_gate, self.item_bias, self.repeat_bias):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)
        self.log_scale_delta = nn.Parameter(torch.zeros(()))

    def encode_query(self, inputs):
        anchor, history = inputs.chunk(2, dim=-1)
        features = torch.stack(
            [anchor.norm(dim=1), history.norm(dim=1), (anchor * history).sum(1)], dim=1
        )
        weight = 0.5 + 0.4 * self.query_gate(features).tanh()
        scale = 5 * torch.exp(1.6 * self.log_scale_delta.tanh())
        vectors = scale * F.normalize(weight * anchor + (1 - weight) * history)
        return torch.cat([vectors, torch.ones_like(weight)], dim=1)

    def encode_items(self, vectors, features):
        bias = 6 * self.item_bias(features).tanh()
        return torch.cat([vectors, bias], dim=1)

    def score_repeats(self, features):
        age, views, favorite = features.unbind(1)
        prior = 4 - age + views + favorite
        return prior + 4 * self.repeat_bias(features).squeeze(1).tanh()


@dataclass
class Segment:
    request_ids: pl.Series
    query_inputs: np.ndarray
    item_ids: np.ndarray
    item_vectors: np.ndarray
    item_features: np.ndarray
    repeats: list[list[tuple[int, tuple[float, float, float]]]]
    excluded: list[list[int]]
    targets: list[list[int]]
    tokens: np.ndarray | None = None


def prepare_segments(
    history: pl.LazyFrame,
    requests: pl.DataFrame,
    catalog: pl.DataFrame,
    blocked: pl.DataFrame,
    cutoff: int,
    factors: ALSFactors,
    targets: pl.DataFrame | None = None,
    sequential: bool = False,
) -> list[Segment]:
    """Assemble per-segment inputs using the catalog and history available at cutoff."""
    requests = requests.drop_nulls(SEGMENT)
    users = requests.select("user_id").unique()
    history = history.join(users.lazy(), on="user_id", how="semi")
    blocked = blocked.join(users, on="user_id", how="semi")
    catalog = catalog.join(requests.select(SEGMENT).unique(), on=SEGMENT, how="semi")

    inputs, _ = build_query_inputs(history, requests, factors, cutoff)
    tokens = None
    if sequential:
        from .contact_sasrec import sequence_inputs

        tokens = sequence_inputs(history, requests, factors, cutoff)
    requests_by_segment = requests.with_row_index("_row").partition_by(
        SEGMENT, as_dict=True
    )

    by_user = {}
    personal = build_personal(history, requests, catalog, blocked, cutoff)
    for user, item, age, views, favorite in personal.select(
        "user_id",
        "item_id",
        ((cutoff - pl.col("last_seen_us")) / DAY_US).log1p(),
        pl.col("n_views").log1p(),
        "has_favorite",
    ).iter_rows():
        by_user.setdefault(user, []).append((item, (age, views, float(favorite))))

    blocks = dict(blocked.group_by("user_id").agg("item_id").iter_rows())
    truth = (
        {}
        if targets is None
        else dict(
            targets.group_by("request_id").agg(pl.col("item_id").unique()).iter_rows()
        )
    )
    segments = []
    for key, items in catalog.partition_by(SEGMENT, as_dict=True).items():
        req = requests_by_segment[key]
        item_ids = items["item_id"].to_numpy()
        vectors, _ = lookup_vectors(item_ids, factors)
        features = (
            items.select(
                pl.col("views_7d", "favorites_7d", "messages_7d").fill_null(0).log1p(),
                (
                    (cutoff - pl.col("last_seen_us")).fill_null(30 * DAY_US) / DAY_US
                ).log1p(),
            )
            .to_numpy()
            .astype(np.float32)
        )
        positions = {item: index for index, item in enumerate(item_ids)}
        repeats, excluded, positives = [], [], []
        for rid, user, anchor in req.select(
            "request_id", "user_id", "anchor_item_id"
        ).iter_rows():
            forbidden = {anchor, *blocks.get(user, ())}
            repeats.append(
                [
                    (positions[i], features)
                    for i, features in by_user.get(user, ())
                    if i in positions
                ]
            )
            excluded.append([positions[i] for i in forbidden if i in positions])
            positive = [
                positions[i]
                for i in truth.get(rid, ())
                if i in positions and i not in forbidden
            ]
            if targets is not None and not positive:
                raise ValueError(f"No eligible training target for request {rid}")
            positives.append(positive)
        segments.append(
            Segment(
                req["request_id"],
                inputs[req["_row"].to_numpy()],
                item_ids,
                vectors,
                features,
                repeats,
                excluded,
                positives,
                tokens[req["_row"].to_numpy()] if sequential else None,
            )
        )
    return segments


DEFAULT_BATCH_SIZE = 4096
DEFAULT_MAX_SCORES = 3_000_000


def _batches(order, batch_size, catalog_size, max_scores=DEFAULT_MAX_SCORES):
    # Bound the largest score matrix independently of the segment size.
    size = max(1, min(batch_size, max_scores // catalog_size))
    for start in range(0, len(order), size):
        yield order[start : start + size]


def _copy(data, device, dtype=None):
    return torch.as_tensor(data, dtype=dtype).to(device, non_blocking=True)


def _check_finite(value, message):
    if value.is_cuda:
        torch._assert_async(torch.isfinite(value), message)
    elif not torch.isfinite(value):
        raise RuntimeError(message)


def _scores(model, segment, rows, item_embeddings, device):
    queries = _copy(segment.query_inputs[rows], device)
    if hasattr(model, "encode_sequence"):
        if segment.tokens is None:
            raise ValueError("ContactSASRec requires sequential=True")
        encoded = model.encode_sequence(queries, _copy(segment.tokens[rows], device))
    else:
        encoded = model.encode_query(queries)
    scores = (encoded @ item_embeddings.T).float()
    r, c, features = [], [], []
    excluded_rows, excluded_cols = [], []
    for row, index in enumerate(rows):
        for col, values in segment.repeats[index]:
            r.append(row)
            c.append(col)
            features.append(values)
        excluded_rows.extend([row] * len(segment.excluded[index]))
        excluded_cols.extend(segment.excluded[index])
    if r:
        r, c = _copy(r, device), _copy(c, device)
        scores[r, c] += model.score_repeats(
            _copy(features, device, torch.float32)
        ).float()
    if excluded_rows:
        scores[_copy(excluded_rows, device), _copy(excluded_cols, device)] = -torch.inf
    return scores


def train_catalog_epoch(
    model,
    segments,
    optimizer,
    rng,
    batch_size=DEFAULT_BATCH_SIZE,
    *,
    max_scores=DEFAULT_MAX_SCORES,
    bf16=False,
) -> float:
    """Cross-entropy against every eligible item, with equal mass on each positive."""
    model.train()
    device = next(model.parameters()).device
    total, examples = torch.zeros((), device=device), 0
    for index in rng.permutation(len(segments)):
        segment = segments[index]
        vectors = _copy(segment.item_vectors, device)
        features = _copy(segment.item_features, device)
        for rows in _batches(
            rng.permutation(len(segment.query_inputs)),
            batch_size,
            len(vectors),
            max_scores,
        ):
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                scores = _scores(
                    model, segment, rows, model.encode_items(vectors, features), device
                )
            # FP32 for the full-catalog reduction even with BF16 matmul.
            r, c, weights = [], [], []
            for row, index in enumerate(rows):
                targets = segment.targets[index]
                r.extend([row] * len(targets))
                c.extend(targets)
                weights.extend([1 / len(targets)] * len(targets))
            loss = (
                scores.logsumexp(1).sum()
                - (
                    scores[_copy(r, device), _copy(c, device)]
                    * _copy(weights, device, torch.float32)
                ).sum()
            ) / len(rows)
            _check_finite(loss, "Non-finite catalog loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            _check_finite(norm, "Non-finite gradient norm")
            optimizer.step()
            total.add_(loss.detach(), alpha=len(rows))
            examples += len(rows)
    if not examples:
        raise ValueError("No catalog training examples")
    return total.item() / examples


@torch.inference_mode()
def retrieve_catalog_batches(
    model,
    segments,
    k=100,
    batch_size=DEFAULT_BATCH_SIZE,
    *,
    max_scores=DEFAULT_MAX_SCORES,
) -> Iterator[pl.DataFrame]:
    """Yield exact top-k batches from the same score and eligibility rules as training."""
    model.eval()
    device = next(model.parameters()).device
    for segment in segments:
        items = model.encode_items(
            _copy(segment.item_vectors, device),
            _copy(segment.item_features, device),
        )
        for rows in _batches(
            np.arange(len(segment.query_inputs)), batch_size, len(items), max_scores
        ):
            scores = _scores(model, segment, rows, items, device)
            values, positions = scores.topk(min(k, len(items)), dim=1)
            values = values.cpu().numpy()
            r, c = np.nonzero(np.isfinite(values))
            yield pl.DataFrame(
                {
                    "request_id": segment.request_ids.gather(rows[r]),
                    "item_id": segment.item_ids[positions.cpu().numpy()[r, c]],
                    "score": values[r, c],
                    "rank": (c + 1).astype(np.int32),
                }
            )
