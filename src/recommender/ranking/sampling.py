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


def sample_query_groups(
    path: Path,
    feature_cols: list[str],
    max_rows: int = 3_000_000,
    seed: int = 42,
) -> pl.DataFrame:
    """
    Sample complete query groups under a row budget.

    All candidates belonging to selected queries are retainted.
    """

    dataset = pl.scan_parquet(path)

    # Compute group sizes without loading model features.
    groups = (
        dataset.group_by("request_id")
        .agg(
            pl.len().alias("n_rows"),
            pl.col("label").sum().alias("n_positive"),
        )
        .filter((pl.col("n_positive") > 0) & (pl.col("n_positive") < pl.col("n_rows")))
        .collect(engine="streaming")
    )

    # Randomly order query groups.
    selected_groups = (
        groups.with_columns(pl.col("request_id").hash(seed=seed).alias("_random_key"))
        .sort(
            "_random_key",
            "request_id",
        )
        .with_columns(
            pl.col("n_rows").cast(pl.UInt64).cum_sum().alias("_cumulative_rows")
        )
        .filter(pl.col("_cumulative_rows") <= max_rows)
    )

    print(f"Selected queries: {selected_groups.height:,} / {groups.height:,}")

    print(f"Selected rows: {selected_groups['n_rows'].sum():,}")

    # Keep every candidate of each selected query.
    return (
        dataset.join(
            selected_groups.select("request_id").lazy(),
            on="request_id",
            how="semi",
        )
        .select(
            "request_id",
            "item_id",
            "label",
            *feature_cols,
        )
        .collect(engine="streaming")
    )
