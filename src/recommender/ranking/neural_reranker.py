"""Small, query-grouped neural reranker for the L2 top-k shortlist."""

from dataclasses import dataclass
from dis import disco
from pathlib import Path

import numpy as np
from pandas.core.common import dis
import polars as pl
import torch
from torch import nn
from torch.nn import functional as F
from catboost import CatBoostRanker


KEYS = ["request_id", "item_id"]


@dataclass
class RankingData:
    """
    Structure for prepared L3 dataset.

    Flat arrays plus offsets, avoiding padding every group on disk.
    """

    features: np.ndarray  # (n_training_pairs, n_features)
    labels: np.ndarray  # (n_training_pairs,)
    item_ids: np.ndarray  # (n_training_pairs,)
    request_ids: list[str]  # (n_training_queries)
    offsets: np.ndarray  # (n_training_queries)
    n_targets: np.ndarray  # (n_training_queries)

    def __len__(self) -> int:
        return len(self.request_ids)

    def batch(self, groups: np.ndarray, device: torch.device) -> dict:
        """Pad only the current batch, preserving complete query groups."""

        starts = self.offsets[groups]
        ends = self.offsets[groups + 1]

        # Создаем индексы кандидатов для каждого запроса
        positions = starts[:, None] + np.arange(int((ends - starts).max()))[None, :]
        mask = positions < ends[:, None]

        # Заменяем недопустимые индексы последним допустимым индексом группы
        positions = np.minimum(positions, ends[:, None] - 1)

        return {
            # (batch_size, max_candidates, n_features)
            "x": torch.from_numpy(self.features[positions]).to(device),
            "labels": torch.from_numpy(self.labels[positions]).to(device),
            "mask": torch.from_numpy(mask).to(device),
            "n_targets": torch.from_numpy(self.n_targets[groups]).to(device),
            "positions": positions,
        }


def load_ranking_data(
    topk_path: Path,
    dataset_path: Path,
    targets_path: Path,
    l2_model: CatBoostRanker,
    training: bool = False,
    score_batch_size: int = 500_000,
) -> RankingData:
    """
    Attach point-in-time L1/L2 features to the fixed L2 shortlist.

    Keep all validation groups, including those with no retrieved positives.
    Only training may discard groups that provide no ranking signal.
    """

    feature_cols = list(l2_model.feature_names_)

    # Reconstruct the shortlist from the saved L2 predictions,
    # rather than recomputing retrieval
    predictions = pl.read_parquet(topk_path)

    if predictions.select(KEYS).is_duplicated().any():
        raise ValueError(f"Duplicated request/item pairs in {topk_path}")

    predictions = predictions.select(
        *KEYS,
        pl.col("rank").alias("l2_rank"),
    )

    truth = pl.read_parquet(targets_path, columns=KEYS).unique()

    target_counts = truth.group_by("request_id").agg(pl.len().alias("n_targets"))

    shortlist = predictions.join(
        truth.with_columns(pl.lit(1, dtype=pl.UInt8).alias("label")),
        on=KEYS,
        how="left",
    ).with_columns(pl.col("label").fill_null(0))

    del predictions

    if training:
        # Select whole groups with both classes; no candidate-level sampling
        good_queries = (
            shortlist.group_by("request_id")
            .agg(
                pl.len().alias("n_candidates"),
                pl.col("label").sum().alias("n_pos"),
            )
            .filter((pl.col("n_pos") > 0) & (pl.col("n_pos") < pl.col("n_candidates")))
            .select("request_id")
        )

        shortlist = shortlist.join(good_queries, on="request_id", how="semi")

    expected_rows = shortlist.height

    if not expected_rows:
        raise ValueError("The L3 shortlist is empty")

    # Read only model features and only the candidates selected by L2.
    # Labels come from the separate truth table, not from inference features.
    frame = (
        pl.scan_parquet(dataset_path)
        .select(*KEYS, *feature_cols)
        .join(shortlist.lazy(), on=KEYS, how="inner")
        .sort("request_id", "l2_rank")
        .collect(engine="streaming")
    )

    del shortlist

    if frame.height != expected_rows:
        raise ValueError(
            f"Shortlist/feature join changed row count: "
            f"{expected_rows:,} -> {frame.height:,}"
        )

    if frame.select(KEYS).is_duplicated().any():
        raise ValueError("Duplicate pairs after joining ranking features")

    # Recompute raw CatBoost scores on the exact same features schema.
    # In small batches to avoid a second large dense matrix.
    l2_scores = np.empty(frame.height, dtype=np.float32)

    for start in range(0, frame.height, score_batch_size):
        batch = frame.slice(start, score_batch_size)

        scores = l2_model.predict(batch.select(feature_cols).to_numpy())

        l2_scores[start : start + batch.height] = scores

    if not np.isfinite(l2_scores).all():
        raise ValueError("Non-finite CatBoost L2 scores")

    groups = (
        frame.group_by("request_id", maintain_order=True)
        .agg(pl.len().alias("n_rows"))
        .join(target_counts, on="request_id", how="left")
        .with_columns(pl.col("n_targets").fill_null(0))
    )

    query_order = (
        frame.select("request_id").unique(maintain_order=True).with_row_index("_group")
    )
    groups = query_order.join(groups, on="request_id", how="left").sort("_group")

    offsets = np.concatenate(
        [
            np.zeros(1, dtype=np.int64),
            groups["n_rows"].to_numpy().cumsum(dtype=np.int64),
        ]
    )

    # Verify that recomputed scores agree with the saved L2 rank.
    # Ties are allowed and will use the saved order.
    if frame.height > 1:
        within_group = np.ones(frame.height - 1, dtype=bool)
        within_group[offsets[1:-1] - 1] = False

        if np.any((l2_scores[1:] > l2_scores[:-1] + 1e-6) & within_group):
            raise ValueError(
                "Recomputed scores disagree with saved L2 ranks. "
                "Check that top-k predictions and model are from the same run."
            )

    # Float32 storage; missing values are preserved as NaN.
    # The last two columns contain L2 rank and L2 raw score.
    features = np.empty((frame.height, len(feature_cols) + 2), dtype=np.float32)

    for j, name in enumerate(feature_cols):
        features[:, j] = frame[name].cast(pl.Float32).fill_null(float("nan")).to_numpy()

    features[:, -2] = frame["l2_rank"].to_numpy()
    features[:, -1] = l2_scores

    return RankingData(
        features=features,
        labels=frame["label"].to_numpy().astype(np.float32),
        item_ids=frame["item_id"].to_numpy().copy(),
        request_ids=groups["request_id"].to_list(),
        offsets=offsets,
        n_targets=groups["n_targets"].to_numpy().astype(np.int64),
    )


def fit_normalizer(
    features: np.ndarray,
    chunk_size: int = 500_000,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Fit signed-log features statistics on training rows only.

    For CatBoost normalization usually isn't needed,
    for NNs - quite important.
    Our feature have very different scales.
    So we apply two transformations:
        - signed log1p: large absolute values scale down, but sign and order is preserved
        - standardization: subtract mean and divide by std

    returns:
        (mean, variance)
    """

    n_features = features.shape[1]

    count = np.zeros(n_features, dtype=np.float64)
    total = np.zeros(n_features, dtype=np.float64)
    squared = np.zeros(n_features, dtype=np.float64)

    for start in range(0, len(features), chunk_size):
        chunk = features[start : start + chunk_size]
        valid = np.isfinite(chunk)

        transformed = np.sign(chunk) * np.log1p(np.abs(chunk))
        transformed = np.where(valid, transformed, 0.0)

        count += valid.sum(axis=0)
        total += transformed.sum(axis=0, dtype=np.float64)
        squared += (transformed**2).sum(axis=0, dtype=np.float64)

    count = np.maximum(count, 1)
    mean = total / count

    variance = np.maximum(squared / count - mean**2, 0.0)
    std = np.sqrt(variance)
    std = np.where(std < 1e-4, 1.0, std)

    return mean.astype(np.float32), std.astype(np.float32)


class ResidualMLPRanker(nn.Module):
    """Learn a correction to CatBoost instead of replacing its ranking."""

    def __init__(
        self,
        mean: np.ndarray,
        std: np.ndarray,
        hidden_dim: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()

        n_features = len(mean)

        self.register_buffer("mean", torch.from_numpy(mean))
        self.register_buffer("std", torch.from_numpy(std))

        # Give the network explicit missing-value indicators.
        # Missing generator scores/ranks are informative.
        self.encoder = nn.Sequential(
            # 2*n_features из-за missing-value indicators
            nn.Linear(2 * n_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.head = nn.Linear(hidden_dim // 2, 1)

        # Epoch 0 exactly reproduces the CatBoost scores
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # L2 raw score is the last input column
        base = x[..., -1]

        missing = ~torch.isfinite(x)
        x = torch.where(missing, 0.0, x)

        x = torch.sign(x) * torch.log1p(torch.abs(x))
        x = ((x - self.mean) / self.std).clamp(-8, 8)
        x = torch.where(missing, 0.0, x)

        x = torch.cat([x, missing.float()], dim=-1)

        delta = self.head(self.encoder(x)).squeeze(-1)

        return base + delta


def listwise_loss(
    scores: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Multi-positive softmax over all candidates of each training query."""

    scores = scores.masked_fill(~mask, -1e9)
    labels = labels * mask

    log_probs = F.log_softmax(scores, dim=-1)
    log_probs = torch.where(mask, log_probs, 0.0)

    target = labels / labels.sum(dim=-1, keepdim=True).clamp_min(1)

    return -(target * log_probs).sum(dim=-1).mean()


def lambda_ndcg_loss(
    scores: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor,
    n_targets: torch.Tensor,
    k: int = 10,
) -> torch.Tensor:
    """
    RankNet pairwise loss weighted by the
    absolute change in NDCG@k after swapping items.
    """

    # Ranking positions and LambdaRank weights
    # are not differentiable.
    with torch.no_grad():
        masked_scores = scores.masked_fill(~mask, -torch.inf)

        # Sort candidates by current predicted scores
        order = torch.argsort(
            masked_scores,
            dim=-1,
            descending=True,
            stable=True,
        )

        # Convert sorting indices into candidate ranks
        positions = torch.empty_like(order)

        rank_indices = torch.arange(
            scores.size(1),
            device=scores.device,
        ).expand_as(order)

        positions.scatter_(
            dim=1,
            index=order,
            src=rank_indices,
        )

        # DCG discount for each ranking position
        discounts = torch.where(
            (positions < k) & mask,
            1.0 / torch.log2(positions.float() + 2.0),
            0.0,
        )

        # Compute IDCG from ALL eligible targets,
        # including those absent from the L2 shortlist
        ideal_positions = torch.arange(k, device=scores.device)

        ideal_discounts = 1.0 / torch.log2(ideal_positions.float() + 2.0)

        idcg = (
            (ideal_discounts[None, :] * (ideal_positions[None, :] < n_targets[:, None]))
            .sum(dim=-1)
            .clamp_min(1e-8)
        )

        # Only positive-negative pairs are useful
        positive = (labels == 1) & mask
        negative = (labels == 0) & mask

        pair_mask = positive.unsqueeze(2) & negative.unsqueeze(1)

        # Absolute change in NDCG after swapping
        # two candidates with different relevance
        weights = (discounts.unsqueeze(2) - discounts.unsqueeze(1)).abs()

        weights = (weights / idcg[:, None, None]) * pair_mask

    # RankNet loss: penalize negative items scoring above positives
    score_diff = scores.unsqueeze(2) - scores.unsqueeze(1)

    pair_loss = F.softplus(-score_diff)

    # Normalize by total weight for stable gradients
    return (pair_loss * weights).sum() / weights.sum().clamp_min(1e-8)


def train_epoch(
    model: ResidualMLPRanker,
    data: RankingData,
    optimizer: torch.optim.Optimizer,
    rng: np.random.Generator,
    device: torch.device,
    batch_size: int = 128,
    objective: str = "listwise",
) -> float:
    """Shuffle queries, not individual candidate rows."""

    model.train()
    total_loss = 0.0

    groups = rng.permutation(len(data))

    for start in range(0, len(groups), batch_size):
        ids = groups[start : start + batch_size]
        batch = data.batch(ids, device)

        optimizer.zero_grad(set_to_none=True)

        scores = model(batch["x"])

        if objective == "listwise":
            loss = listwise_loss(
                scores,
                batch["labels"],
                batch["mask"],
            )

        elif objective == "lambda_ndcg":
            loss = lambda_ndcg_loss(
                scores,
                batch["labels"],
                batch["mask"],
                batch["n_targets"],
                k=10,
            )

        else:
            raise ValueError("Unknown objective:", objective)

        loss.backward()

        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        total_loss += float(loss.detach() * len(ids))

    return total_loss / len(data)


@torch.inference_mode()
def predict_topk(
    model: ResidualMLPRanker,
    data: RankingData,
    device: torch.device,
    k: int = 10,
    batch_size: int = 1024,
) -> pl.DataFrame:
    """Rerank only the fixed L2 candidates and preserve all query IDs."""

    model.eval()
    parts = []

    for start in range(0, len(data), batch_size):
        groups = np.arange(start, min(start + batch_size, len(data)))
        batch = data.batch(groups, device)

        scores = model(batch["x"]).masked_fill(~batch["mask"], -torch.inf)

        # Stable ties preserve the original L2 rank
        order = (
            torch.argsort(scores, dim=-1, descending=True, stable=True)[:, :k]
            .cpu()
            .numpy()
        )

        positions = np.take_along_axis(batch["positions"], order, axis=1)

        mask = np.take_along_axis(batch["mask"].cpu().numpy(), order, axis=1)

        selected_scores = np.take_along_axis(batch["mask"].cpu().numpy(), order, axis=1)

        r, c = np.nonzero(mask)

        parts.append(
            pl.DataFrame(
                {
                    "request_id": [data.request_ids[groups[i]] for i in r],
                    "item_id": data.item_ids[positions[r, c]],
                    "score": selected_scores[r, c],
                    "rank": (c + 1).astype(np.int32),
                }
            )
        )

    return pl.concat(parts, rechunk=False)
