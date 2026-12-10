import numpy as np
from pandas import cut
import polars as pl

from recommender.validation import (
    DAY_US,
    HOUR_US,
    TIME,
    SEGMENT,
)


EDGE_KEYS = ["anchor_item_id", "item_id", *SEGMENT]
SCORE_COLS = ["covis_score", "directed_score"]


def aggregate_edges(edges: pl.DataFrame) -> pl.DataFrame:
    return edges.group_by(EDGE_KEYS).agg(pl.col(SCORE_COLS).sum())


def build_edges(
    history: pl.LazyFrame,
    anchor_ids: np.ndarray,
    cutoff: int,
    lookback_days: int = 14,
    max_neighbors: int = 10,
    n_shards: int = 8,
) -> pl.DataFrame:

    # weights for: (view, favorite, message)
    weights = np.array([1.0, 2.0, 4.0])

    shard_tables = []

    for shard in range(n_shards):
        # All events of a user belong to one shard
        shard_expr = (pl.col("user_id") % n_shards + n_shards) % n_shards

        events = (
            history.filter(
                (pl.col(TIME) < cutoff)
                & (pl.col(TIME) >= cutoff - lookback_days * DAY_US)
                & (shard_expr == shard)
                & pl.col("region_id").is_not_null()
                & pl.col("event_type").is_in(["view", "favorite", "first_text_message"])
            )
            .select(
                "user_id",
                "item_id",
                *SEGMENT,
                TIME,
                pl.when(pl.col("event_type") == "view")
                .then(0)
                .when(pl.col("event_type") == "favorite")
                .then(1)
                .otherwise(2)
                .cast(pl.UInt8)
                .alias("event_code"),
            )
            .unique()
            .sort(["user_id", *SEGMENT, TIME, "item_id", "event_code"])
            .collect(engine="streaming")
        )

        if events.height < 2:
            continue

        users = events["user_id"].to_numpy()
        items = events["item_id"].to_numpy()
        cats = events["microcat_id"].to_numpy()
        regions = events["region_id"].to_numpy()
        times = events[TIME].to_numpy()
        types = events["event_code"].to_numpy()

        # Check which items exist in anchor_ids
        is_anchor = np.isin(items, anchor_ids, kind="sort")

        parts = []

        for step in range(1, min(max_neighbors + 1, len(items))):
            left = slice(None, -step)  # without last steps elements
            right = slice(step, None)  # first steps elements

            dt = times[right] - times[left]

            valid = (
                (users[left] == users[right])
                & (cats[left] == cats[right])
                & (regions[left] == regions[right])
                & (items[left] != items[right])
                & (dt >= 0)
            )

            co = valid & (dt <= 2 * HOUR_US)

            directed = (
                valid
                & (dt > 0)
                & (dt <= DAY_US)
                & (types[left] == 0)
                & (types[right] == 2)
            )

            # Forward and reverse endges (bidirectinal graph)
            for forward in [True, False]:
                src = left if forward else right
                dst = right if forward else left

                mask = is_anchor[src] & ((co | directed) if forward else co)

                if not mask.any():
                    continue

                delta = dt[mask]

                covis_score = np.where(
                    co[mask],
                    (weights[types[src][mask]] * weights[types[dst][mask]])
                    / (1 + delta / HOUR_US),
                    0.0,
                )

                if forward:
                    directed_score = np.where(
                        directed[mask],
                        np.exp(-delta / (6 * HOUR_US)),
                        0.0,
                    )
                else:
                    directed_score = np.zeros(mask.sum(), dtype=np.float64)

                edges = pl.DataFrame(
                    {
                        "anchor_item_id": items[src][mask],
                        "item_id": items[dst][mask],
                        "microcat_id": cats[src][mask],
                        "region_id": regions[src][mask],
                        "covis_score": covis_score,
                        "directed_score": directed_score,
                    }
                )

                parts.append(aggregate_edges(edges))

        if parts:
            shard_tables.append(aggregate_edges(pl.concat(parts)))

        print(f"Shard {shard + 1}/{n_shards} done")

    if not shard_tables:
        raise ValueError("No co-visitation edges found")

    return aggregate_edges(pl.concat(shard_tables))


def get_neighbors(
    edges: pl.DataFrame,
    catalog: pl.DataFrame,
    score_col: str,
    k: int = 100,
) -> pl.DataFrame:

    return (
        edges.filter(pl.col(score_col) > 0)
        .join(
            catalog.select("item_id", *SEGMENT),
            on=["item_id", *SEGMENT],
            how="semi",
        )
        .select(*EDGE_KEYS, pl.col(score_col).alias("score"))
        .sort(
            ["score", "item_id"],
            descending=[True, False],
        )
        .group_by(
            "anchor_item_id",
            *SEGMENT,
            maintain_order=True,
        )
        .head(k)
    )
