from pathlib import Path

import polars as pl


KEYS = ["request_id", "item_id"]


def sample_ranking_dataset(
    path: Path,
    feature_cols: list[str],
    n_hard: int = 64,
    n_random: int = 16,
    seed: int = 42,
) -> pl.DataFrame:
    """
    Preserve all positive candidates and sample
    hard and random negatives within each query.

    Feature columns are loaded only after
    candidate sampling to reduce peak RAM usage.
    """

    dataset = pl.scan_parquet(path)

    # Keep every positive candidate.
    positives = (
        dataset.filter(pl.col("label") == 1).select(KEYS).collect(engine="streaming")
    )

    positive_queries = positives.select("request_id").unique()

    # Restrict negatives to queries containing positives.
    # Load only the columns required for sampling.
    negatives = (
        dataset.filter(pl.col("label") == 0)
        .join(
            positive_queries.lazy(),
            on="request_id",
            how="semi",
        )
        .select(
            *KEYS,
            "rrf_score",
        )
    )

    # Hard negatives are candidates supported
    # by the strongest retrieval signals.
    hard = (
        negatives.sort(
            [
                "request_id",
                "rrf_score",
                "item_id",
            ],
            descending=[False, True, False],
        )
        .group_by(
            "request_id",
            maintain_order=True,
        )
        .head(n_hard)
        .select(KEYS)
        .collect(engine="streaming")
    )

    # Sample random negatives from the remaining pool.
    # Hashing provides reproducible pseudo-random ordering.
    random = (
        negatives.join(
            hard.lazy(),
            on=KEYS,
            how="anti",
        )
        .with_columns(pl.struct(KEYS).hash(seed=seed).alias("_random_key"))
        .sort(
            [
                "request_id",
                "_random_key",
                "item_id",
            ]
        )
        .group_by(
            "request_id",
            maintain_order=True,
        )
        .head(n_random)
        .select(KEYS)
        .collect(engine="streaming")
    )

    selected = pl.concat(
        [
            positives,
            hard,
            random,
        ]
    ).unique()

    print(f"Positives: {positives.height:,}")
    print(f"Hard negatives: {hard.height:,}")
    print(f"Random negatives: {random.height:,}")

    # Load the actual model features only now.
    return (
        dataset.join(
            selected.lazy(),
            on=KEYS,
            how="semi",
        )
        .select(
            *KEYS,
            "label",
            *feature_cols,
        )
        .collect(engine="streaming")
    )
