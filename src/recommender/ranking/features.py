import polars as pl

from recommender.validation import (
    DAY_US,
    HOUR_US,
    TIME,
)


def build_user_item_features(
    history: pl.LazyFrame,
    requests: pl.DataFrame,
    cutoff: int,
    lookback_days: int = 14,
) -> pl.LazyFrame:
    """
    Build point-in-time behavioral features
    for relevant users.

    Unlike the personal retriever, this function
    does not truncate items to Top-K.
    """

    is_view = pl.col("event_type") == "view"

    is_favorite = pl.col("event_type") == "favorite"

    age = cutoff - pl.col(TIME)

    aggregations = [
        # Total interactions within the lookback window.
        is_view.sum().alias("ui_views_14d"),
        is_favorite.sum().alias("ui_favorites_14d"),
        pl.col(TIME).filter(is_view).max().alias("_last_view"),
        pl.col(TIME).filter(is_view).min().alias("_first_view"),
        pl.col(TIME).filter(is_favorite).max().alias("_last_favorite"),
        # Number of distinct days with a view.
        (pl.col(TIME).filter(is_view) // DAY_US).n_unique().alias("ui_view_days"),
    ]

    # Recent activity at different time scales.
    windows = {
        "1h": HOUR_US,
        "6h": 6 * HOUR_US,
        "24h": DAY_US,
        "3d": 3 * DAY_US,
        "7d": 7 * DAY_US,
    }

    for name, window in windows.items():
        aggregations.append((is_view & (age <= window)).sum().alias(f"ui_views_{name}"))

    return (
        history.filter(
            (pl.col(TIME) < cutoff)
            & (pl.col(TIME) >= cutoff - lookback_days * DAY_US)
            & pl.col("event_type").is_in(
                [
                    "view",
                    "favorite",
                ]
            )
        )
        .join(
            requests.select("user_id").unique().lazy(),
            on="user_id",
            how="semi",
        )
        .group_by("user_id", "item_id")
        .agg(aggregations)
        .with_columns(
            ((cutoff - pl.col("_last_view")) / HOUR_US).alias("ui_last_view_hours"),
            ((cutoff - pl.col("_first_view")) / HOUR_US).alias("ui_first_view_hours"),
            ((cutoff - pl.col("_last_favorite")) / HOUR_US).alias(
                "ui_last_favorite_hours"
            ),
            ((pl.col("_last_view") - pl.col("_first_view")) / HOUR_US).alias(
                "ui_view_span_hours"
            ),
        )
        .drop(
            "_last_view",
            "_first_view",
            "_last_favorite",
        )
    )


def retrieval_expressions(
    source_names: list[str],
) -> list[pl.Expr]:
    """
    Aggregate agreement between retrieval models.
    """

    ranks = [pl.col(f"{name}_rank") for name in source_names]

    return [
        # Reciprocal Rank Fusion:
        # missing candidates contribute zero.
        pl.sum_horizontal(
            [(1.0 / (60.0 + rank)).fill_null(0.0) for rank in ranks]
        ).alias("rrf_score"),
        pl.min_horizontal(ranks).alias("best_source_rank"),
        pl.mean_horizontal(ranks).alias("mean_source_rank"),
        pl.sum_horizontal(
            [(rank <= 10).fill_null(False).cast(pl.UInt8) for rank in ranks]
        ).alias("n_sources_top10"),
        pl.sum_horizontal(
            [(rank <= 50).fill_null(False).cast(pl.UInt8) for rank in ranks]
        ).alias("n_sources_top50"),
    ]


def add_ranking_features(
    candidates: pl.LazyFrame,
    history: pl.LazyFrame,
    requests: pl.DataFrame,
    catalog: pl.DataFrame,
    cutoff: int,
    source_names: list[str],
) -> pl.LazyFrame:
    """
    Enrich candidate pairs with behavioral,
    retrieval and anchor-relative features.

    The same implementation is used for
    training folds and final test inference.
    """

    ui = build_user_item_features(
        history,
        requests,
        cutoff,
    )

    anchor_features = catalog.select(
        pl.col("item_id").alias("anchor_item_id"),
        pl.col("views_7d").alias("anchor_views_7d"),
        pl.col("messages_7d").alias("anchor_messages_7d"),
        pl.col("favorites_7d").alias("anchor_favorites_7d"),
    ).lazy()

    count_cols = [
        "ui_views_14d",
        "ui_favorites_14d",
        "ui_view_days",
        "ui_views_1h",
        "ui_views_6h",
        "ui_views_24h",
        "ui_views_3d",
        "ui_views_7d",
    ]

    return (
        candidates
        # Use consistent floating-point precision
        # during feature engineering.
        .with_columns(pl.col(pl.Float32).cast(pl.Float64))
        .join(
            requests.select(
                "request_id",
                "user_id",
                "anchor_item_id",
            ).lazy(),
            on="request_id",
            how="left",
        )
        .join(
            ui,
            on=["user_id", "item_id"],
            how="left",
        )
        .join(
            anchor_features,
            on="anchor_item_id",
            how="left",
        )
        .with_columns(
            # Missing counts indicate no interactions.
            # Missing ages retain their null values.
            pl.col(count_cols).fill_null(0),
            *retrieval_expressions(source_names),
        )
        .with_columns(
            # Distinguish discovery from repeat behavior.
            (pl.col("ui_views_14d") > 0).alias("ui_seen_14d"),
            (pl.col("ui_favorites_14d") > 0).alias("ui_has_favorite"),
            # Fraction of recent views.
            (pl.col("ui_views_24h") / (1.0 + pl.col("ui_views_14d"))).alias(
                "ui_recent_view_share"
            ),
            # Smoothed contact-to-view proxy.
            ((pl.col("messages_7d") + 1.0) / (pl.col("views_7d") + 20.0)).alias(
                "item_contact_view_ratio"
            ),
            ((pl.col("favorites_7d") + 1.0) / (pl.col("views_7d") + 20.0)).alias(
                "item_favorite_view_ratio"
            ),
            # Relative popularity of candidate and anchor.
            (pl.col("views_7d").log1p() - pl.col("anchor_views_7d").log1p()).alias(
                "anchor_view_log_ratio"
            ),
            (
                pl.col("messages_7d").log1p() - pl.col("anchor_messages_7d").log1p()
            ).alias("anchor_contact_log_ratio"),
            # Positive values mean that the candidate
            # was viewed before the anchor interaction.
            (pl.col("ui_last_view_hours") - pl.col("anchor_age_hours")).alias(
                "ui_view_anchor_time_delta"
            ),
        )
        .drop(
            "user_id",
            "anchor_item_id",
        )
    )
