from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from recommender.validation import SEGMENT

from .sampling import TrainingFold
from .two_tower import MultiInterestTwoTower


@dataclass(frozen=True)
class TrainingConfig:
    """Hyperparameters for supervised retrieval training."""

    epochs: int = 5
    batch_size: int = 1024
    dense_lr: float = 1e-4
    embedding_lr: float = 3e-4
    weight_decay: float = 1e-4
    inbatch_weight: float = 0.0
    repeat_weight: float = 1.0
    grad_clip: float = 2.0
    random_seed: int = 42
    patience: int = 2
    monitor: str = "recall@100"


def build_optimizers(
    model: MultiInterestTwoTower,
    config: TrainingConfig,
):
    """Create separate optimizers for sparse and dense parameters."""

    embedding = model.shared.item.weight

    dense_parameters = [
        parameter
        for parameter in model.parameters()
        if (parameter.requires_grad and id(parameter) != id(embedding))
    ]

    dense_optimizer = torch.optim.AdamW(
        dense_parameters,
        lr=config.dense_lr,
        weight_decay=config.weight_decay,
    )

    sparse_optimizer = None

    if embedding.requires_grad:
        sparse_optimizer = torch.optim.SparseAdam(
            [embedding],
            lr=config.embedding_lr,
        )

    print(f"Dense parameters: {sum(p.numel() for p in dense_parameters):,}")

    print(
        f"Trainable item embedding parameters: "
        f"{embedding.numel() if embedding.requires_grad else 0:,}"
    )

    return dense_optimizer, sparse_optimizer


def to_device(batch, device):
    """Move a dictionary of feature arrays to a device."""

    return {
        name: torch.as_tensor(
            values,
            device=device,
        )
        for name, values in batch.items()
    }


def build_inbatch_eligibility(fold, query_indices, candidate_rows):
    """Exclude every true target, anchor and blocked item for each receiving query."""
    positives = fold.items.raw_ids[candidate_rows[:, 0] - 1]
    queries, inverse = np.unique(query_indices, return_inverse=True)
    mask = np.stack([~np.isin(positives, fold.excluded_ids[q]) for q in queries])[
        inverse
    ]
    np.fill_diagonal(mask, True)
    return mask


def compute_training_loss(
    model: MultiInterestTwoTower,
    query_batch,
    item_batch,
    candidate_rows,
    users,
    segments,
    inbatch_eligible,
    inbatch_weight: float = 0.3,
    repeat_weight: float = 1.0,
):
    """Compute sampled and optional in-batch contrastive loss."""

    interests, interest_mask, interest_bias = model.encode_query(query_batch)

    item_vectors, item_bias = model.encode_item(item_batch)

    # 1. Score explicit positive and negative candidates.
    sampled_scores = model.score_sampled(
        interests,
        interest_mask,
        interest_bias,
        item_vectors,
        item_bias,
    )

    sampled_scores = model.add_repeat_scores(
        sampled_scores,
        query_batch,
        item_batch["raw_ids"],
        repeat_weight=repeat_weight,
    )

    sampled_scores = sampled_scores / model.temperature

    # Exclude padding candidates.
    candidate_mask = candidate_rows != 0

    sampled_scores = sampled_scores.masked_fill(
        ~candidate_mask,
        float("-inf"),
    )

    sampled_labels = torch.zeros(
        candidate_rows.shape[0],
        dtype=torch.long,
        device=candidate_rows.device,
    )

    sampled_loss = F.cross_entropy(
        sampled_scores,
        sampled_labels,
    )

    sampled_accuracy = (sampled_scores.argmax(dim=1) == 0).float().mean().detach()

    # Avoid constructing the B x B matrix
    # when in-batch loss is disabled.
    if inbatch_weight == 0.0:
        return sampled_loss, {
            "sampled_loss": sampled_loss.detach(),
            "inbatch_loss": sampled_loss.new_zeros(()),
            "sampled_accuracy": sampled_accuracy,
            "mean_inbatch_negatives": (sampled_loss.new_zeros(())),
        }

    # 2. Use positives of other queries as negatives.
    positive_vectors = item_vectors[:, 0]

    positive_bias = item_bias[:, 0]

    inbatch_scores = model.score_shared(
        interests,
        interest_mask,
        interest_bias,
        positive_vectors,
        positive_bias,
    )

    inbatch_scores = model.add_repeat_scores(
        inbatch_scores,
        query_batch,
        item_batch["raw_ids"][:, 0],
        repeat_weight=repeat_weight,
    )

    inbatch_scores = inbatch_scores / model.temperature

    same_segment = (segments[:, None] == segments[None, :]).all(dim=-1)

    different_user = users[:, None] != users[None, :]

    positive_rows = candidate_rows[:, 0]

    different_item = positive_rows[:, None] != positive_rows[None, :]

    diagonal = torch.eye(
        len(users),
        dtype=torch.bool,
        device=users.device,
    )

    # Preserve positives, but exclude invalid comparisons.
    valid = diagonal | (
        same_segment & different_user & different_item & inbatch_eligible
    )

    inbatch_scores = inbatch_scores.masked_fill(
        ~valid,
        float("-inf"),
    )

    usable = valid.sum(dim=1) > 1

    if usable.any():
        inbatch_labels = torch.arange(
            len(users),
            device=users.device,
        )

        inbatch_loss = F.cross_entropy(
            inbatch_scores[usable],
            inbatch_labels[usable],
        )

    else:
        inbatch_loss = sampled_loss.new_zeros(())

    loss = sampled_loss + inbatch_weight * inbatch_loss

    return loss, {
        "sampled_loss": sampled_loss.detach(),
        "inbatch_loss": inbatch_loss.detach(),
        "sampled_accuracy": sampled_accuracy,
        "mean_inbatch_negatives": (valid.sum(dim=1).float() - 1).mean().detach(),
    }


def make_training_order(
    fold: TrainingFold,
    rng: np.random.Generator,
) -> np.ndarray:
    """Increase the number of valid in-batch negatives."""

    request_segments = fold.queries.requests.select(SEGMENT).to_numpy()

    example_segments = request_segments[fold.query_indices]

    _, segment_ids = np.unique(
        example_segments,
        axis=0,
        return_inverse=True,
    )

    segment_ids = segment_ids.reshape(-1)

    permutation = rng.permutation(len(fold))

    # Stable sorting preserves random ordering within segments.
    order = permutation[
        np.argsort(
            segment_ids[permutation],
            kind="stable",
        )
    ]

    return order


def train_one_epoch(
    model: MultiInterestTwoTower,
    folds: list[TrainingFold],
    dense_optimizer,
    sparse_optimizer,
    device,
    rng: np.random.Generator,
    config: TrainingConfig,
):
    """Train one epoch with independent sparse and dense updates."""

    model.train()

    totals = {
        "loss": 0.0,
        "sampled_loss": 0.0,
        "inbatch_loss": 0.0,
        "sampled_accuracy": 0.0,
        "mean_inbatch_negatives": 0.0,
    }

    n_examples = 0

    dense_parameters = [
        parameter
        for group in dense_optimizer.param_groups
        for parameter in group["params"]
    ]

    for fold_idx in rng.permutation(len(folds)):
        fold = folds[fold_idx]

        order = make_training_order(
            fold,
            rng,
        )

        all_users = fold.queries.requests["user_id"].to_numpy()

        all_segments = fold.queries.requests.select(SEGMENT).to_numpy()

        # Keep same-segment examples together,
        # but randomize the order of segment batches.
        starts = np.arange(
            0,
            len(order),
            config.batch_size,
        )

        for start in rng.permutation(starts):
            example_idx = order[start : start + config.batch_size]

            query_idx = fold.query_indices[example_idx]

            candidate_rows = fold.candidate_rows[example_idx]

            query_batch = to_device(
                fold.queries.batch(query_idx),
                device,
            )

            item_batch = to_device(
                fold.items.batch(candidate_rows),
                device,
            )

            inbatch_eligible = None

            if config.inbatch_weight > 0:
                inbatch_eligible = torch.as_tensor(
                    build_inbatch_eligibility(
                        fold,
                        query_idx,
                        candidate_rows,
                    ),
                    device=device,
                )

            loss, diagnostics = compute_training_loss(
                model=model,
                query_batch=query_batch,
                item_batch=item_batch,
                candidate_rows=torch.as_tensor(
                    candidate_rows,
                    device=device,
                ),
                users=torch.as_tensor(
                    all_users[query_idx],
                    device=device,
                ),
                segments=torch.as_tensor(
                    all_segments[query_idx],
                    device=device,
                ),
                inbatch_eligible=inbatch_eligible,
                inbatch_weight=config.inbatch_weight,
                repeat_weight=config.repeat_weight,
            )

            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")

            dense_optimizer.zero_grad(
                set_to_none=True,
            )

            if sparse_optimizer is not None:
                sparse_optimizer.zero_grad(
                    set_to_none=True,
                )

            loss.backward()

            # Clip only dense gradients.
            torch.nn.utils.clip_grad_norm_(
                dense_parameters,
                max_norm=config.grad_clip,
                error_if_nonfinite=True,
            )

            if sparse_optimizer is not None:
                grad = model.shared.item.weight.grad

                if grad is not None:
                    assert grad.is_sparse

                    if not torch.isfinite(grad._values()).all():
                        raise RuntimeError("Non-finite sparse gradients")

                sparse_optimizer.step()

            dense_optimizer.step()

            count = len(example_idx)

            totals["loss"] += loss.item() * count

            for name, value in diagnostics.items():
                totals[name] += value.item() * count

            n_examples += count

    if n_examples == 0:
        raise RuntimeError("No training examples")

    return {name: value / n_examples for name, value in totals.items()}


def fit_retriever(
    model: MultiInterestTwoTower,
    folds: list[TrainingFold],
    checkpoint_path: Path,
    validate,
    config: TrainingConfig,
):
    """Train retrieval model and preserve the best validation checkpoint."""

    rng = np.random.default_rng(config.random_seed)

    torch.manual_seed(config.random_seed)

    device = next(model.parameters()).device

    dense_optimizer, sparse_optimizer = build_optimizers(model, config)

    checkpoint_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    logs = []

    # Epoch 0 is an essential baseline.
    model.eval()

    initial_metrics = validate(model)

    logs.append(
        {
            "epoch": 0,
            **initial_metrics,
        }
    )

    best_score = initial_metrics[config.monitor]

    best_epoch = 0

    epochs_without_improvement = 0

    torch.save(
        model.state_dict(),
        checkpoint_path,
    )

    print("Epoch 0:", initial_metrics)

    for epoch in range(
        1,
        config.epochs + 1,
    ):
        # Resample random negatives each epoch.
        # Hard negatives remain fixed.
        if epoch > 1:
            for fold in folds:
                fold.items, fold.candidate_rows = fold.draw_candidates(rng)

        train_metrics = train_one_epoch(
            model=model,
            folds=folds,
            dense_optimizer=dense_optimizer,
            sparse_optimizer=sparse_optimizer,
            device=device,
            rng=rng,
            config=config,
        )

        model.eval()

        val_metrics = validate(model)

        row = {
            "epoch": epoch,
            **train_metrics,
            **val_metrics,
        }

        logs.append(row)

        print(row)

        monitor_value = val_metrics[config.monitor]

        if monitor_value > best_score:
            best_score = monitor_value
            best_epoch = epoch

            epochs_without_improvement = 0

            torch.save(
                model.state_dict(),
                checkpoint_path,
            )

            print("New best checkpoint")

        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= config.patience:
            print("Early stopping")
            break

    # Restore the best model, including epoch 0
    # if supervised training did not improve retrieval.
    model.load_state_dict(
        torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )
    )

    model.eval()

    print(f"Best epoch: {best_epoch}, {config.monitor}: {best_score:.6f}")

    return model, logs
