from pathlib import Path

import polars as pl

from recommender import validation
from recommender.validation import (
    TIME,
    SEGMENT,
    build_catalog,
    build_blocked,
)


REQUEST_KEYS = [
    "user_id",
    "anchor_item_id",
    "anchor_view_offset_us",
]


def prepare_test_inputs(
    history: pl.LazyFrame,
    active_catalog: pl.LazyFrame,
    requests: pl.DataFrame,
    cutoff: int = 0,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """
    Prepare inference inputs using the real active
    ctalog and historical interaction statistics.
    """

    # Compute item statistics without future events
    historical_catalog = build_catalog(
        history,
        cutoff,
    )

    # The provided catalog defines actual eligibility.
    # Historical observations only provide features.
    catalog = (
        active_catalog.select("item_id", *SEGMENT)
        .unique()
        .collect(engine="streaming")
        .join(
            historical_catalog.select(
                "item_id",
                "views_7d",
                "favorites_7d",
                "messages_7d",
                "last_seen_us",
            ),
            on="item_id",
            how="left",
        )
        .with_columns(
            pl.col(
                [
                    "views_7d",
                    "favorites_7d",
                    "messages_7d",
                ]
            ).fill_null(0)
        )
    )

    # New items may actually have no interaction history.
    # Their last_seen_us remains null.
    if catalog["item_id"].n_unique() != catalog.height:
        raise ValueError("Conflicting item metadata in active catalog")

    del historical_catalog

    # Recover anchor items metadata from the exact view event.
    anchor_metadata = (
        history.filter(
            (pl.col("event_type") == "view")
            & (pl.col(TIME) < cutoff)
            & (pl.col(TIME) >= requests["anchor_view_offset_us"].min())
        )
        .rename(
            {
                "item_id": "anchor_item_id",
                TIME: "anchor_view_offset_us",
            }
        )
        .join(
            requests.select(REQUEST_KEYS).unique().lazy(),
            on=REQUEST_KEYS,
            how="semi",
        )
        .group_by(REQUEST_KEYS)
        .agg(
            pl.col("microcat_id").first(),
            pl.col("region_id").first(),
            pl.col("location_id").first(),
            pl.struct(
                "microcat_id",
                "region_id",
                "location_id",
            )
            .n_unique()
            .alias("_metadata_versions"),
        )
        .collect(engine="streaming")
    )

    requests = requests.join(
        anchor_metadata,
        on=REQUEST_KEYS,
        how="left",
        validate="m:1",
    )

    # Fail explicitly if anchor metadata cannot be recovered
    invalid = requests.filter(
        pl.col("_metadata_versions").is_null() | (pl.col("_metadata_versions") != 1)
    )

    if not invalid.is_empty():
        raise ValueError(f"Invalid anchor metadata: {invalid.height}")

    requests = requests.drop("_metadata_versions")

    blocked = build_blocked(history, cutoff)

    return requests, catalog, blocked


def complete_predictions(
    predictions: pl.DataFrame,
    requests: pl.DataFrame,
    catalog: pl.DataFrame,
    blocked: pl.DataFrame,
    k: int = 10,
) -> pl.DataFrame:
    """
    Fill incomplete recommendation lists using
    eligible catalog items as a fallback.
    """

    counts = predictions.group_by("request_id").agg(pl.len().alias("n_predictions"))

    incomplete = (
        requests.join(
            counts,
            on="request_id",
            how="left",
        )
        .with_columns(pl.col("n_predictions").fill_null(0))
        .filter((pl.col("n_predictions") < k) & pl.col("region_id").is_not_null())
    )

    if incomplete.is_empty():
        return predictions

    # Collect fallback items only for segments
    # containing incomplete requests.
    required_segments = incomplete.select(SEGMENT).unique()

    groups = (
        catalog.join(
            required_segments,
            on=SEGMENT,
            how="semi",
        )
        .sort(
            [
                "messages_7d",
                "favorites_7d",
                "views_7d",
                "item_id",
            ],
            descending=[True, True, True, False],
        )
        .select("item_id", *SEGMENT)
        .partition_by(
            SEGMENT,
            as_dict=True,
        )
    )

    # Previously recommended items by request.
    used = {
        request_id: set(items)
        for request_id, items in (
            predictions.group_by("request_id").agg(pl.col("item_id")).iter_rows()
        )
    }

    # Previously contacted items by user.
    contacted = {
        user_id: set(items)
        for user_id, items in (
            blocked.join(
                incomplete.select("user_id").unique(),
                on="user_id",
                how="semi",
            )
            .group_by("user_id")
            .agg(pl.col("item_id"))
            .iter_rows()
        )
    }

    additions = []

    for row in incomplete.iter_rows(named=True):
        request_id = row["request_id"]
        user_id = row["user_id"]
        anchor = row["anchor_item_id"]

        segment = (
            row["microcat_id"],
            row["region_id"],
        )

        items = groups.get(segment)

        if items is None:
            continue

        selected = used.get(request_id, set())

        forbidden = selected | contacted.get(user_id, set()) | {anchor}

        rank = row["n_predictions"]

        # Search the actual eligible segment, not
        # only the truncated retrieval pool.
        for item_id in items["item_id"]:
            if item_id in forbidden:
                continue

            rank += 1

            additions.append(
                {
                    "request_id": request_id,
                    "item_id": item_id,
                    "rank": rank,
                }
            )

            forbidden.add(item_id)

            if rank >= k:
                break

    if not additions:
        return predictions

    return pl.concat(
        [
            predictions,
            pl.DataFrame(
                additions,
                schema=predictions.schema,
            ),
        ]
    )


def validate_and_export(
    predictions: pl.DataFrame,
    requests: pl.DataFrame,
    catalog: pl.DataFrame,
    blocked: pl.DataFrame,
    output_path: Path,
    k: int = 10,
) -> pl.DataFrame:
    """Validate all constraints and export answer.csv"""

    unknown_requests = predictions.join(
        requests.select("request_id"),
        on="request_id",
        how="anti",
    )

    assert unknown_requests.is_empty(), "Unknown request IDs"

    assert (
        predictions.unique(subset=["request_id", "item_id"]).height
        == predictions.height
    ), "Duplicate recommendations"

    context = predictions.join(
        requests.select(
            "request_id",
            "user_id",
            "anchor_item_id",
            *SEGMENT,
        ),
        on="request_id",
        validate="m:1",
    )

    # The anchor itself can't be recommended
    assert context.filter(pl.col("item_id") == pl.col("anchor_item_id")).is_empty(), (
        "Anchor recommendations found"
    )

    # Validate active catalog membership and segment
    invalid_items = context.join(
        catalog.select("item_id", *SEGMENT),
        on=["item_id", *SEGMENT],
        how="anti",
    )

    assert invalid_items.is_empty(), "Inactive or wrong-segment candidates"

    # Reject previously messaged items
    assert context.join(
        blocked,
        on=["user_id", "item_id"],
        how="inner",
    ).is_empty(), "Previously contacted items found"

    # Validate ranks
    ranking_stats = predictions.group_by("request_id").agg(
        pl.len().alias("n_items"),
        pl.col("rank").min().alias("min_rank"),
        pl.col("rank").max().alias("max_rank"),
        pl.col("rank").n_unique().alias("unique_ranks"),
    )

    assert ranking_stats.filter(
        (pl.col("n_items") > k)
        | (pl.col("min_rank") != 1)
        | (pl.col("max_rank") != pl.col("n_items"))
        | (pl.col("unique_ranks") != pl.col("n_items"))
    ).is_empty(), "Invalid ranking positions"

    # Convert ranked rows into space-separated item IDs
    answer = (
        predictions.sort(["request_id", "rank"])
        .group_by("request_id")
        .agg(pl.col("item_id").cast(pl.String).str.join(" ").alias("item_ids"))
    )

    # Include every original request
    answer = (
        requests.select("request_id")
        .join(
            answer,
            on="request_id",
            how="left",
        )
        .with_columns(pl.col("item_ids").fill_null(""))
    )

    assert answer.height == requests.height
    assert answer["request_id"].n_unique() == requests.height

    n_complete = ranking_stats.filter(pl.col("n_items") == k).height

    print(f"Total requests: {answer.height:,}")
    print(f"Complete requests (all 10 recommendations): {n_complete:,}")

    print(f"Incomplete requests: {answer.height - n_complete:,}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    answer.write_csv(output_path)

    return answer
