from enum import unique

from pandas import cut
import polars as pl
from polars.dataframe import group_by

from recommender.validation import DAY_US, SEGMENT, TIME


def build_popularity(
    catalog: pl.DataFrame,
    pool_size: int = 200,
) -> pl.DataFrame:

    return (
        catalog.with_columns(
            (
                pl.col("views_7d")
                + 5.0 * pl.col("favorites_7d")
                + 15.0 * pl.col("messages_7d")
            ).alias("score")
        )
        .select("item_id", *SEGMENT, "score")
        .sort(
            ["score", "item_id"],
            descending=[True, False],
        )
        .group_by(SEGMENT, maintain_order=True)
        .head(pool_size)
    )


def build_personal(
    history: pl.LazyFrame,
    requests: pl.DataFrame,
    catalog: pl.DataFrame,
    blocked: pl.DataFrame,
    cutoff: int,
    lookback_days: int = 14,
) -> pl.DataFrame:

    users = requests.select("user_id").unique()

    interactions = (
        history.filter(
            (pl.col(TIME) < cutoff)
            & (pl.col(TIME) >= cutoff - lookback_days * DAY_US)
            & (pl.col("event_type").is_in(["view", "favorite"]))
        )
        .join(users.lazy(), on="user_id", how="semi")
        .group_by("user_id", "item_id")
        .agg(
            pl.col(TIME).max().alias("last_event_us"),
            (pl.col("event_type") == "view").sum().alias("n_views"),
            (pl.col("event_type") == "favorite").any().alias("has_favorite"),
        )
        .collect(engine="streaming")
    )

    return (
        interactions.join(
            blocked,
            on=["user_id", "item_id"],
            how="anti",
        )
        .join(
            catalog.select("item_id", *SEGMENT),
            on="item_id",
            how="inner",
        )
        .with_columns(
            (
                1.0
                + 2.0 * pl.col("has_favorite").cast(pl.Float64)
                + 0.2 * pl.col("n_views").log1p()
            )
            .mul((-(cutoff - pl.col("last_event_us")) / (3 * DAY_US)).exp())
            .alias("score")
        )
        .select(
            "user_id",
            "item_id",
            *SEGMENT,
            "score",
            "n_views",
            "has_favorite",
            "last_event_us",
        )
        .sort(["score", "item_id"], descending=[True, False])
        .group_by("user_id", *SEGMENT, maintain_order=True)
        .head(200)
    )


def predict_baseline(
    requests: pl.DataFrame,
    popularity: pl.DataFrame,
    blocked: pl.DataFrame,
    personal: pl.DataFrame | None = None,
    k: int = 100,
    batch_size: int = 10_000,
    graphs: list[pl.DataFrame] | None = None,
    user_graphs: list[pl.DataFrame] | None = None,
) -> pl.DataFrame:

    graphs = graphs or []
    user_graphs = user_graphs or []

    # Every candidate source has its own join keys
    graph_sources = [(graph, ["anchor_item_id", *SEGMENT]) for graph in graphs] + [
        (graph, ["user_id", *SEGMENT]) for graph in user_graphs
    ]

    columns = [
        "request_id",
        "user_id",
        "anchor_item_id",
        "item_id",
        "score",
    ]

    blocked = blocked.join(
        requests.select("user_id").unique(),
        on="user_id",
        how="semi",
    )

    predictions = []

    for offset in range(0, requests.height, batch_size):
        batch = requests.slice(offset, batch_size)

        candidates = [
            batch.join(popularity, on=SEGMENT, how="inner")
            .select(columns)
            .with_columns(pl.lit(0).alias("priority"))
        ]

        for priority, (graph, keys) in enumerate(reversed(graph_sources), start=1):
            candidates.append(
                batch.join(graph, on=keys, how="inner")
                .select(columns)
                .with_columns(pl.lit(priority).alias("priority"))
            )

        if personal is not None:
            candidates.append(
                batch.join(
                    personal,
                    on=["user_id", *SEGMENT],
                    how="inner",
                )
                .select(columns)
                .with_columns(pl.lit(len(graph_sources) + 1).alias("priority"))
            )

        ranked = (
            pl.concat(candidates)
            .filter(pl.col("item_id") != pl.col("anchor_item_id"))
            .join(
                blocked,
                on=["user_id", "item_id"],
                how="anti",
            )
            .sort(
                ["request_id", "priority", "score", "item_id"],
                descending=[False, True, True, False],
            )
            .unique(
                subset=["request_id", "item_id"],
                keep="first",
                maintain_order=True,
            )
            .with_columns(
                pl.col("item_id").cum_count().over("request_id").alias("rank")
            )
            .filter(pl.col("rank") <= k)
            .select("request_id", "item_id", "rank")
        )

        predictions.append(ranked)

    return pl.concat(predictions)
