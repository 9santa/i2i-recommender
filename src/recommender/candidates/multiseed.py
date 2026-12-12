import polars as pl

from recommender.validation import (
    DAY_US,
    HOUR_US,
    TIME,
    SEGMENT,
)


USER_SEGMENT = ["user_id", *SEGMENT]


def build_seeds(
    history: pl.LazyFrame,
    requests: pl.DataFrame,
    cutoff: int,
    lookback_hours: int = 48,
    max_seeds: int = 5,
) -> pl.DataFrame:
    """
    Select recent distinct items for each requested
    user-segment combination.

    The goal of this function is to answer: "Which recent items
    should represent this user's interests, and how important is each item?".
    """

    # We only need history for user-segment pairs
    # represented in the requests.
    required_contexts = requests.select(USER_SEGMENT).unique()

    seeds = (
        # Filter histoty according to the cutoff
        history.filter(
            (pl.col(TIME) < cutoff)
            & (pl.col(TIME) >= cutoff - lookback_hours * HOUR_US)
            & pl.col("event_type").is_in(
                [
                    "view",
                    "favorite",
                    "first_text_message",
                ]
            )
        )
        # Keep only rows we actually need for recommendations
        .join(
            required_contexts.lazy(),
            on=USER_SEGMENT,
            how="semi",
        )
        # Collapse multiple interactions (view, fav, msg) with the same item
        .group_by(*USER_SEGMENT, "item_id")
        .agg(
            pl.col(TIME).max().alias("last_event_us"),
            (pl.col("event_type") == "favorite").any().alias("has_favorite"),
            (pl.col("event_type") == "first_text_message").any().alias("has_message"),
        )
        # Calc age of each item
        .with_columns(((cutoff - pl.col("last_event_us")) / HOUR_US).alias("age_hours"))
        # Recent items receive a higher weight.
        # Favorite and message indicate stronger interest.
        .with_columns(
            (
                (-pl.col("age_hours") / 24).exp()  # Recency exponential decay
                # Interaction importance
                * (
                    1.0
                    + 0.5 * pl.col("has_favorite").cast(pl.Float64)
                    + pl.col("has_message").cast(pl.Float64)
                )
            ).alias("seed_weight")
        )
        .sort(
            ["last_event_us", "item_id"],
            descending=[True, False],
        )
        # Keep only the latest distinct items in each context
        .group_by(
            USER_SEGMENT,
            maintain_order=True,
        )
        .head(max_seeds)
        .rename(
            {
                "item_id": "seed_item_id",
            }
        )
        .select(
            *USER_SEGMENT,
            "seed_item_id",
            "seed_weight",
            "age_hours",
        )
        .collect(engine="streaming")
    )

    return seeds


def make_seed_requests(
    seeds: pl.DataFrame,
) -> pl.DataFrame:
    """
    Adapt seed items to the existing i2i retrieval API.

    Every unique seed-segment pair is searched only once,
    even if many users interacted with the same item.
    """

    return seeds.select(
        pl.col("seed_item_id").alias("anchor_item_id"),
        *SEGMENT,
    ).unique()


def aggregate_neighbors(
    seeds: pl.DataFrame,
    neighbors: pl.DataFrame,
    blocked: pl.DataFrame,
    neighbors_per_seed: int = 100,
    k: int = 200,
    rrf_constant: float = 10.0,
) -> pl.DataFrame:
    """
    Aggregate i2i neighbors into personalized candidates
    using recency-weighted RRF.
    """

    ranked_neighbors = (
        # Convert raw sim scores into neighbor ranks
        neighbors.sort(
            ["score", "item_id"],
            descending=[True, False],
        )
        .with_columns(
            pl.col("item_id")
            .cum_count()
            .over("anchor_item_id", *SEGMENT)
            .alias("neighbor_rank")
        )
        # Limit neighbors per seed
        .filter(pl.col("neighbor_rank") <= neighbors_per_seed)
        .rename(
            {
                "anchor_item_id": "seed_item_id",
            }
        )
        .select(
            "seed_item_id",
            "item_id",
            *SEGMENT,
            "neighbor_rank",
        )
    )

    candidates = (
        # Expand each seed into its nearest neighbors
        seeds.join(
            ranked_neighbors,
            on=["seed_item_id", *SEGMENT],
            how="inner",
        )
        # Remove previously contacted items
        .join(
            blocked,
            on=["user_id", "item_id"],
            how="anti",
        )
        # Calculate the contribution of every seed
        .with_columns(
            (pl.col("seed_weight") / (rrf_constant + pl.col("neighbor_rank"))).alias(
                "contribution"
            )
        )
        # The same candidate can be retrieved
        # through multiple seed items.
        .group_by(*USER_SEGMENT, "item_id")
        .agg(
            pl.col("contribution").sum().alias("score"),
            pl.col("neighbor_rank").min().alias("best_seed_rank"),
            pl.col("seed_item_id").n_unique().alias("n_matching_seeds"),
        )
        .sort(
            ["score", "item_id"],
            descending=[True, False],
        )
        # Limit the size of the personalized pool
        .group_by(
            USER_SEGMENT,
            maintain_order=True,
        )
        .head(k)
    )

    return candidates
