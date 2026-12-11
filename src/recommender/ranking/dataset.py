import polars as pl

from recommender.validation import HOUR_US, SEGMENT


SOURCE_NAMES = [
    "pop",
    "personal",
    "covis",
    "directed",
]

FEATURES = [
    feature
    for source in SOURCE_NAMES
    for feature in [
        f"{source}_score",
        f"{source}_rank",
    ]
] + [
    "n_sources",
    "views_7d",
    "favorites_7d",
    "messages_7d",
    "item_last_seen_hours",
    "anchor_age_hours",
    "user_item_views",
    "user_item_favorite",
    "user_item_age_hours",
]


def build_features(
    requests: pl.DataFrame,
    catalog: pl.DataFrame,
    blocked: pl.DataFrame,
    popularity: pl.DataFrame,
    personal: pl.DataFrame,
    covis: pl.DataFrame,
    directed: pl.DataFrame,
    cutoff: int,
    batch_size: int = 5_000,
) -> pl.DataFrame:

    sources = [
        ("pop", popularity, SEGMENT, 60),
        ("personal", personal, ["user_id", *SEGMENT], 60),
        ("covis", covis, ["anchor_item_id", *SEGMENT], 80),
        ("directed", directed, ["anchor_item_id", *SEGMENT], 30),
    ]

    blocked = blocked.join(
        requests.select("user_id").unique(),
        on="user_id",
        how="semi",
    )

    item_features = catalog.select(
        "item_id",
        "views_7d",
        "favorites_7d",
        "messages_7d",
        ((cutoff - pl.col("last_event_us")) / HOUR_US).alias("item_last_seen_hours"),
    )

    personal_features = personal.select(
        "user_id",
        "item_id",
        pl.col("n_views").alias("user_item_views"),
        pl.col("has_favorite").cast(pl.UInt8).alias("user_item_favorite"),
        ((cutoff - pl.col("last_event_us")) / HOUR_US).alias("user_item_age_hours"),
    )

    batches = []

    for offset in range(0, requests.height, batch_size):
        batch = requests.slice(offset, batch_size)

        source_frames = []

        for name, source, keys, limit in sources:
            candidates = (
                batch.join(source, on=keys, how="inner")
                .select(
                    "request_id",
                    "user_id",
                    "anchor_item_id",
                    "item_id",
                    "score",
                )
                .filter(pl.col("item_id") != pl.col("anchor_item_id"))
                .join(
                    blocked,
                    on=["user_id", "item_id"],
                    how="anti",
                )
                .sort(
                    ["request_id", "score", "item_id"],
                    descending=[False, True, False],
                )
                .with_columns(
                    pl.col("item_id").cum_count().over("request_id").alias("rank")
                )
                .filter(pl.col("rank") <= limit)
                .select(
                    "request_id",
                    "item_id",
                    pl.col("score").cast(pl.Float32),
                    pl.col("rank").cast(pl.UInt16),
                    pl.lit(name).alias("source"),
                )
            )

            source_frames.append(candidates)

        merged: pl.DataFrame = pl.concat(source_frames)

        # Aggregate scores and ranks of every candidate source
        aggregations = [pl.col("source").n_unique().alias("n_sources")]

        for name in SOURCE_NAMES:
            mask = pl.col("source") == name

            aggregations.extend(
                [
                    pl.col("score").filter(mask).max().alias(f"{name}_score"),
                    pl.col("rank").filter(mask).min().alias(f"{name}_rank"),
                ]
            )

        features = (
            merged.group_by("request_id", "item_id")
            .agg(aggregations)
            .join(
                batch.select(
                    "request_id",
                    "user_id",
                    "anchor_view_offset_us",
                ),
                on="request_id",
                how="inner",
            )
            .join(
                item_features,
                on="item_id",
                how="left",
            )
            .join(
                personal_features,
                on=["user_id", "item_id"],
                how="left",
            )
            .with_columns(
                ((cutoff - pl.col("anchor_view_offset_us")) / HOUR_US).alias(
                    "anchor_age_hours"
                )
            )
            .select(
                "request_id",
                "item_id",
                pl.col(FEATURES).cast(pl.Float32),
            )
        )

        batches.append(features)

    return pl.concat(batches)


def attach_labels(
    features: pl.DataFrame,
    targets: pl.DataFrame,
) -> pl.DataFrame:

    return features.join(
        targets.select("request_id", "item_id")
        .unique()
        .with_columns(pl.lit(1).alias("label")),
        on=["request_id", "item_id"],
        how="left",
    ).with_columns(pl.col("label").fill_null(0).cast(pl.UInt8))
