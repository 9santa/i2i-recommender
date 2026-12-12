import numpy as np
import polars as pl


def evaluate(
    predictions: pl.DataFrame,
    targets: pl.DataFrame,
    n_all_requests: int | None = None,
) -> dict[str, float]:

    target_counts = (
        targets.unique(subset=["request_id", "item_id"])
        .group_by("request_id")
        .agg(pl.len().alias("n_targets"))
    )

    if target_counts.is_empty():
        raise ValueError("No relevant targets for evaluation")

    hits = (
        predictions.filter(pl.col("rank") <= 100)
        .join(
            targets.unique(subset=["request_id", "item_id"]),
            on=["request_id", "item_id"],
            how="inner",
        )
        .group_by("request_id")
        .agg(
            pl.len().alias("hits_100"),
            (pl.col("rank") <= 10).sum().alias("hits_10"),
            (
                pl.when(pl.col("rank") <= 10)
                .then(1.0 / (pl.col("rank").cast(pl.Float64) + 1).log(2))
                .otherwise(0.0)
                .sum()
                .alias("dcg_10")
            ),
        )
    )

    scores = target_counts.join(hits, on="request_id", how="left").with_columns(
        pl.col("hits_100").fill_null(0),
        pl.col("hits_10").fill_null(0),
        pl.col("dcg_10").fill_null(0),
    )

    n_targets = scores["n_targets"].to_numpy()
    dcg = scores["dcg_10"].to_numpy()

    idcg_lookup = np.concat(
        [
            [0.0],
            np.cumsum(1.0 / np.log2(np.arange(2, 12))),
        ]
    )

    idcg = idcg_lookup[np.minimum(n_targets, 10)]

    ndcg = dcg / idcg
    recall = scores["hits_100"].to_numpy() / n_targets
    hitrate = scores["hits_10"].to_numpy() > 0

    result = {
        "ndcg@10": float(ndcg.mean()),
        "recall@100": float(recall.mean()),
        "hitrate@10": float(hitrate.mean()),
    }

    if n_all_requests is not None:
        result["ndcg@10_all"] = float(ndcg.sum() / n_all_requests)

    return result


def get_covered_targets(
    target_context: pl.DataFrame,
    candidates: pl.DataFrame | pl.LazyFrame,
    keys: list[str],
) -> pl.DataFrame:
    """
    Return relevant request-item pairs covered
    by a particular candidate source.
    """

    if isinstance(candidates, pl.DataFrame):
        candidates = candidates.lazy()

    return (
        target_context.lazy()
        .join(
            candidates.select(keys),
            on=keys,
            how="semi",
        )
        .select("request_id", "item_id")
        .unique()
        .collect(engine="streaming")
    )
