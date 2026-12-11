from dataclasses import dataclass

import polars as pl

HOUR_US = 60 * 60 * 1_000_000
DAY_US = 24 * HOUR_US

TIME = "event_time_offset_us"
SEGMENT = ["microcat_id", "region_id"]


@dataclass
class ValidationFold:
    cutoff: int
    requests: pl.DataFrame
    targets: pl.DataFrame
    raw_targets: pl.DataFrame
    catalog: pl.DataFrame
    blocked: pl.DataFrame


def build_requests(
    history: pl.LazyFrame,
    cutoff: int,
    anchor_hours: int = 6,
) -> pl.DataFrame:
    return (
        history.filter(
            (pl.col("event_type") == "view")
            & (pl.col(TIME) >= cutoff - anchor_hours * HOUR_US)
            & (pl.col(TIME) < cutoff)
        )
        .group_by("user_id", "item_id")
        .agg(
            pl.col(TIME).max().alias("anchor_view_offset_us"),
            pl.col("microcat_id").sort_by(TIME).last(),
            pl.col("location_id").sort_by(TIME).last(),
            pl.col("region_id").sort_by(TIME).last(),
        )
        .rename({"item_id": "anchor_item_id"})
        .filter(pl.col("region_id").is_not_null())
        .with_columns(
            pl.concat_str(
                [
                    pl.lit("r"),
                    pl.col("user_id"),
                    pl.col("anchor_item_id"),
                ],
                separator="_",
            ).alias("request_id")
        )
        .collect(engine="streaming")
    )


def build_catalog(
    history: pl.LazyFrame,
    cutoff: int,
) -> pl.DataFrame:
    """Approximate historical catalog using pre-cutoff events."""

    recent = pl.col(TIME) >= cutoff - 7 * DAY_US

    return (
        history.filter(pl.col(TIME) < cutoff)
        .group_by("item_id", *SEGMENT)
        .agg(
            pl.col(TIME).max().alias("last_event_us"),
            (recent & (pl.col("event_type") == "view")).sum().alias("views_7d"),
            (recent & (pl.col("event_type") == "favorite")).sum().alias("favorites_7d"),
            (recent & (pl.col("event_type") == "first_text_message"))
            .sum()
            .alias("messages_7d"),
        )
        .collect(engine="streaming")
        .sort(
            ["last_event_us", "microcat_id", "region_id"],
            descending=[True, False, False],
        )
        .unique(subset="item_id", keep="first")
        .filter(pl.col("region_id").is_not_null())
    )


def build_blocked(
    history: pl.LazyFrame,
    cutoff: int,
) -> pl.DataFrame:
    """Items contacted before the prediction cutoff."""

    return (
        history.filter(
            (pl.col(TIME) < cutoff) & (pl.col("event_type") == "first_text_message")
        )
        .select("user_id", "item_id")
        .unique()
        .collect(engine="streaming")
    )


def build_targets(
    history: pl.LazyFrame,
    requests: pl.DataFrame,
    blocked: pl.DataFrame,
    catalog: pl.DataFrame,
    cutoff: int,
) -> tuple[pl.DataFrame, pl.DataFrame]:

    future = (
        history.filter(
            (pl.col(TIME) >= cutoff)
            & (pl.col(TIME) < cutoff + DAY_US)
            & (pl.col("event_type") == "first_text_message")
        )
        .select("user_id", "item_id", *SEGMENT)
        .unique()
        .collect(engine="streaming")
        .join(
            blocked,
            on=["user_id", "item_id"],
            how="anti",
        )
    )

    raw = (
        requests.select("request_id", "user_id", "anchor_item_id", *SEGMENT)
        .join(
            future,
            on=["user_id", *SEGMENT],
            how="inner",
        )
        .filter(pl.col("item_id") != pl.col("anchor_item_id"))
    )

    eligible = raw.join(
        catalog.select("item_id", *SEGMENT),
        on=["item_id", *SEGMENT],
        how="semi",
    )

    return (
        eligible.select("request_id", "item_id").unique(),
        raw.select("request_id", "item_id").unique(),
    )


def build_fold(
    history: pl.LazyFrame,
    cutoff: int,
) -> ValidationFold:

    requests = build_requests(history, cutoff)
    blocked = build_blocked(history, cutoff)
    catalog = build_catalog(history, cutoff)

    targets, raw_targets = build_targets(history, requests, blocked, catalog, cutoff)

    return ValidationFold(
        cutoff=cutoff,
        requests=requests,
        targets=targets,
        raw_targets=raw_targets,
        catalog=catalog,
        blocked=blocked,
    )
