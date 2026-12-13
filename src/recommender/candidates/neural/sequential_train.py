from pathlib import Path

import numpy as np
import polars as pl
import torch

from torch.nn import functional as F

from recommender.validation import SEGMENT

from .data import ItemVocabulary
from .sasrec import SASRec
from .train import to_device


def build_segment_pools(
    catalog: pl.DataFrame,
    vocab: ItemVocabulary,
) -> dict:
    """Build segment-specific pools of known embedding indices."""

    frame = catalog.select(
        "item_id",
        *SEGMENT,
    ).drop_nulls(SEGMENT)

    frame = frame.with_columns(
        pl.Series(
            "_idx",
            vocab.encode(frame["item_id"].to_numpy()),
        )
    ).filter(pl.col("_idx") != 0)

    return {
        segment: group["_idx"].to_numpy()
        for segment, group in (
            frame.partition_by(
                SEGMENT,
                as_dict=True,
            ).items()
        )
    }


def sample_negatives(
    segments: np.ndarray,
    pools: dict,
    rng: np.random.Generator,
    n_negatives: int = 64,
):
    """Sample random same-segment items for each sequence."""

    result = np.zeros(
        (len(segments), n_negatives),
        dtype=np.int32,
    )

    unique_segments, inverse = np.unique(
        segments,
        axis=0,
        return_inverse=True,
    )

    inverse = inverse.reshape(-1)

    for idx, segment in enumerate(unique_segments):
        rows = np.flatnonzero(inverse == idx)

        pool = pools.get(tuple(segment))

        if pool is None or len(pool) == 0:
            continue

        positions = rng.integers(
            0,
            len(pool),
            size=(
                len(rows),
                n_negatives,
            ),
        )

        result[rows] = pool[positions]

    return result


def compute_pretraining_loss(
    model: SASRec,
    ids,
    events,
    gaps,
    valid_next,
    negative_ids,
):
    """Weighted next-item prediction across sequence positions."""

    input_ids = ids[:, :-1]

    positive_ids = ids[:, 1:]

    states = model.encode_states(
        input_ids,
        events[:, :-1],
        gaps[:, :-1],
    )

    positive_vectors = model.encode_ids(positive_ids)

    negative_vectors = model.encode_ids(negative_ids)

    # Shape: [B, L, 1].
    positive_scores = (states * positive_vectors).sum(
        dim=-1,
        keepdim=True,
    )

    # Shape: [B, L, N].
    negative_scores = torch.einsum(
        "bld,bnd->bln",
        states,
        negative_vectors,
    )

    # Avoid sampling other observed sequence items as negatives.
    observed = (negative_ids[:, :, None] == ids[:, None, :]).any(dim=-1)

    negative_mask = (negative_ids != 0) & ~observed

    negative_scores = negative_scores.masked_fill(
        ~negative_mask[:, None, :],
        float("-inf"),
    )

    logits = torch.cat(
        [
            positive_scores,
            negative_scores,
        ],
        dim=-1,
    )

    logits = logits / model.temperature

    valid = valid_next.bool() & (positive_ids != 0) & negative_mask.any(dim=-1)[:, None]

    if not valid.any():
        return None, 0

    selected_logits = logits[valid]

    labels = torch.zeros(
        selected_logits.shape[0],
        dtype=torch.long,
        device=ids.device,
    )

    losses = F.cross_entropy(
        selected_logits,
        labels,
        reduction="none",
    )

    # Contact events are more important than views.
    event_weights = torch.tensor(
        [0.0, 1.0, 2.0, 4.0],
        device=ids.device,
    )

    weights = event_weights[events[:, 1:].long()][valid]

    loss = (losses * weights).sum() / weights.sum().clamp_min(1e-8)

    return loss, int(valid.sum().item())


def build_sasrec_optimizers(
    model: SASRec,
    dense_lr: float = 3e-4,
    embedding_lr: float = 3e-4,
):
    """Separate sparse embedding and dense Transformer updates."""

    embedding = model.item_embedding.weight

    dense_parameters = [
        p for p in model.parameters() if (p.requires_grad and id(p) != id(embedding))
    ]

    dense_optimizer = torch.optim.AdamW(
        dense_parameters,
        lr=dense_lr,
        weight_decay=1e-4,
    )

    sparse_optimizer = None

    if embedding.requires_grad:
        sparse_optimizer = torch.optim.SparseAdam(
            [embedding],
            lr=embedding_lr,
        )

    return dense_optimizer, sparse_optimizer


def optimization_step(
    loss,
    model,
    dense_optimizer,
    sparse_optimizer,
):
    """Perform one sparse/dense optimization step."""

    if not torch.isfinite(loss):
        raise RuntimeError("Non-finite training loss")

    dense_optimizer.zero_grad(set_to_none=True)

    if sparse_optimizer is not None:
        sparse_optimizer.zero_grad(set_to_none=True)

    loss.backward()

    dense_parameters = [
        parameter
        for group in dense_optimizer.param_groups
        for parameter in group["params"]
    ]

    torch.nn.utils.clip_grad_norm_(
        dense_parameters,
        max_norm=2.0,
        error_if_nonfinite=True,
    )

    if sparse_optimizer is not None:
        grad = model.item_embedding.weight.grad

        if grad is not None:
            assert grad.is_sparse

            if not torch.isfinite(grad._values()).all():
                raise RuntimeError("Non-finite embedding gradient")

        sparse_optimizer.step()

    dense_optimizer.step()


def pretrain_one_epoch(
    model: SASRec,
    shard_paths: list[Path],
    segment_pools: dict,
    dense_optimizer,
    sparse_optimizer,
    rng: np.random.Generator,
    batch_size: int = 256,
    n_negatives: int = 64,
):
    """Train SASRec on chronological next-item transitions."""

    model.train()

    device = next(model.parameters()).device

    total_loss = 0.0
    total_targets = 0

    for shard_idx in rng.permutation(len(shard_paths)):
        path = shard_paths[shard_idx]

        # Load only one data shard into RAM.
        with np.load(path) as data:
            ids = data["ids"]
            events = data["events"]
            gaps = data["gaps"]
            valid_next = data["valid_next"]
            segments = data["segments"]

        order = rng.permutation(len(ids))

        for start in range(
            0,
            len(order),
            batch_size,
        ):
            idx = order[start : start + batch_size]

            negatives = sample_negatives(
                segments=segments[idx],
                pools=segment_pools,
                rng=rng,
                n_negatives=n_negatives,
            )

            batch = to_device(
                {
                    "ids": ids[idx],
                    "events": events[idx],
                    "gaps": gaps[idx],
                    "valid_next": valid_next[idx],
                    "negative_ids": negatives,
                },
                device,
            )

            loss, count = compute_pretraining_loss(
                model=model,
                **batch,
            )

            if loss is None:
                continue

            optimization_step(
                loss=loss,
                model=model,
                dense_optimizer=dense_optimizer,
                sparse_optimizer=sparse_optimizer,
            )

            total_loss += loss.item() * count

            total_targets += count

        print(f"Completed {path.name}, targets processed: {total_targets:,}")

    if total_targets == 0:
        raise RuntimeError("No valid next-item targets")

    return {
        "pretraining_loss": (total_loss / total_targets),
        "n_targets": total_targets,
    }


def compute_contact_loss(
    model: SASRec,
    query_batch,
    candidate_ids,
):
    """Train SASRec directly on future contact targets."""

    interests, _, _ = model.encode_query(query_batch)

    queries = interests[:, 0]

    candidates = model.encode_ids(candidate_ids)

    scores = torch.einsum(
        "bd,bnd->bn",
        queries,
        candidates,
    )

    scores = scores / model.temperature

    # Candidate zero is the positive.
    # Unknown candidate embeddings are excluded.
    valid = candidate_ids != 0

    scores = scores.masked_fill(
        ~valid,
        float("-inf"),
    )

    labels = torch.zeros(
        scores.shape[0],
        dtype=torch.long,
        device=scores.device,
    )

    return F.cross_entropy(
        scores,
        labels,
    )


def finetune_one_epoch(
    model,
    training_fold,
    sas_queries,
    dense_optimizer,
    sparse_optimizer,
    rng,
    batch_size=256,
):
    """Fine-tune SASRec using existing supervised candidate pools."""

    model.train()

    device = next(model.parameters()).device

    # Ensure query indices refer to the same requests.
    assert sas_queries.requests["request_id"].equals(
        training_fold.queries.requests["request_id"]
    )

    # Resolve candidate snapshot rows to embedding IDs.
    candidate_ids = training_fold.items.ids[training_fold.candidate_rows]

    query_indices = training_fold.query_indices

    has_history = (sas_queries.ids[query_indices] != 0).any(axis=1)

    valid = (
        (candidate_ids[:, 0] != 0)
        & (candidate_ids[:, 1:] != 0).any(axis=1)
        & has_history
    )

    order = rng.permutation(np.flatnonzero(valid))

    total_loss = 0.0
    total_examples = 0

    for start in range(
        0,
        len(order),
        batch_size,
    ):
        idx = order[start : start + batch_size]

        query_batch = to_device(
            sas_queries.batch(query_indices[idx]),
            device,
        )

        candidates = torch.as_tensor(
            candidate_ids[idx],
            device=device,
        )

        loss = compute_contact_loss(
            model=model,
            query_batch=query_batch,
            candidate_ids=candidates,
        )

        optimization_step(
            loss=loss,
            model=model,
            dense_optimizer=dense_optimizer,
            sparse_optimizer=sparse_optimizer,
        )

        total_loss += loss.item() * len(idx)

        total_examples += len(idx)

    if total_examples == 0:
        raise RuntimeError("No valid contact training examples")

    return {
        "finetuning_loss": (total_loss / total_examples),
        "n_examples": total_examples,
    }
