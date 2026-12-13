from dataclasses import dataclass

import numpy as np
import polars as pl
import torch

from recommender.candidates.als import fit_als
from recommender.validation import (
    DAY_US,
    HOUR_US,
    SEGMENT,
    TIME,
)

META_COLS = [
    "microcat_id",
    "region_id",
    "location_id",
]

# Hashed categorical embedding vocabularies.
# Index 0 is reserved for missing values.
META_BUCKETS = (8192, 2048, 32768)

EVENT_IDS = {
    "view": 1,
    "favorite": 2,
    "first_text_message": 3,
}

QUERY_NUM_DIM = 4
ITEM_NUM_DIM = 8


@dataclass
class ItemVocabulary:
    """Map original item IDs to contiguous embedding indices."""

    item_ids: np.ndarray

    def encode(self, ids: np.ndarray) -> np.ndarray:
        positions = np.searchsorted(
            self.item_ids,
            ids,
        )

        encoded = np.zeros(
            ids.shape,
            dtype=np.int32,
        )

        if len(self.item_ids) == 0:
            return encoded

        safe = np.minimum(
            positions,
            len(self.item_ids) - 1,
        )

        valid = (positions < len(self.item_ids)) & (self.item_ids[safe] == ids)

        # Shift by one because 0 is reserved
        encoded[valid] = positions[valid] + 1

        return encoded

    @property
    def size(self) -> int:
        return len(self.item_ids) + 1


def initialize_vocabulary(
    history: pl.LazyFrame,
    cutoff: int,
    dim: int = 32,
    random_seed: int = 42,
) -> tuple[ItemVocabulary, torch.Tensor]:
    """Build vocabulary and initialize trainable item embeddings."""

    factors = fit_als(
        history=history,
        cutoff=cutoff,
        factors=dim,
        iterations=10,
        lookback_days=14,
    )

    # Добавим также:
    # - айтемы, с которыми взаимодействовали за последние три дня
    # - айтемы с контактами за последние семь дней
    # Так мы расширим покрытие, но не создадим огромную матрицу из всех 18 млн айтемов каталога
    recent_ids = (
        history.filter(
            (pl.col(TIME) < cutoff)
            & (
                (pl.col(TIME) >= cutoff - 3 * DAY_US)
                | (
                    (pl.col(TIME) >= cutoff - 7 * DAY_US)
                    & (pl.col("event_type") == "first_text_message")
                )
            )
        )
        .select("item_id")
        .unique()
        .collect(engine="streaming")["item_id"]
        .to_numpy()
    )

    all_ids = np.union1d(
        factors.item_ids,
        recent_ids,
    ).astype(np.int32)

    vocab = ItemVocabulary(all_ids)

    generator = torch.Generator()
    generator.manual_seed(random_seed)

    # Initialize additional items randomly
    embeddings = torch.empty(
        size=(vocab.size, dim),
        dtype=torch.float32,
    )

    embeddings.normal_(
        mean=0.0,
        std=0.1,
        generator=generator,
    )

    # Unknown/padding embedding is always zero
    embeddings[0].zero_()

    # Init known items with ALS
    als_indices = vocab.encode(factors.item_ids)

    embeddings[torch.from_numpy(als_indices).long()] = torch.from_numpy(
        np.asarray(
            factors.item_factors,
            dtype=np.float32,
        )
    )

    print(f"ALS vocabulary: {len(factors.item_ids):,}")
    print(f"Extended vocabulary: {vocab.size:,}")

    print(f"Embedding memory: {embeddings.numel() * 4 / 1024**2:.1f} MB")

    return vocab, embeddings


def encode_metadata(df: pl.DataFrame) -> np.ndarray:
    """Encode categorical metadata into fixed-size vocabularies."""

    expressions = []

    for col, buckets in zip(META_COLS, META_BUCKETS):
        value = pl.col(col).cast(pl.Int64)

        # Handle negative original IDs
        hashed = (((value % buckets) + buckets) % buckets) + 1

        expressions.append(hashed.fill_null(0).cast(pl.Int32).alias(col))

    return df.select(expressions).to_numpy()


@dataclass
class QueryTable:
    """Dense arrays containing one sequence per request."""

    requests: pl.DataFrame

    ids: np.ndarray
    cats: np.ndarray
    events: np.ndarray
    numbers: np.ndarray
    mask: np.ndarray
    history_context: np.ndarray
    history_ids: np.ndarray
    history_features: np.ndarray

    def batch(self, indices):
        return {
            "ids": self.ids[indices],
            "cats": self.cats[indices],
            "events": self.events[indices],
            "numbers": self.numbers[indices],
            "mask": self.mask[indices],
            "history_ids": self.history_ids[self.history_context[indices]],
            "history_features": self.history_features[self.history_context[indices]],
        }


def build_query_table(
    history: pl.LazyFrame,
    requests: pl.DataFrame,
    vocab: ItemVocabulary,
    cutoff: int,
    max_seq_len: int = 20,
    lookback_days: int = 7,
) -> QueryTable:
    """Construct recent user-item sequences at a temporal cutoff."""

    requests = requests.drop_nulls(SEGMENT).sort("request_id")

    context_keys = ["user_id", *SEGMENT]

    contexts = requests.select(context_keys).unique()

    # Aggregate repeated interactions with the same item
    recent = (
        history.filter(
            (pl.col(TIME) < cutoff) & (pl.col(TIME) >= cutoff - lookback_days * DAY_US)
        )
        .join(
            contexts.lazy(),
            on=context_keys,
            how="semi",
        )
        .group_by(
            *context_keys,
            "item_id",
        )
        .agg(
            pl.col(TIME).max().alias("last_event_us"),
            pl.col("event_type")
            .sort_by([TIME, "event_type"])
            .last()
            .alias("last_event_type"),
            pl.col("location_id")
            .sort_by([TIME, "location_id"])
            .last()
            .alias("location_id"),
            (pl.col("event_type") == "view").sum().alias("n_views"),
            (pl.col("event_type") == "favorite").any().alias("has_favorite"),
        )
        .sort(
            [
                *context_keys,
                "last_event_us",
                "item_id",
            ],
            descending=[
                *([False] * len(context_keys)),
                True,
                False,
            ],
        )
        .with_columns(
            pl.col("item_id").cum_count().over(context_keys).alias("context_rank")
        )
        .filter(pl.col("context_rank") <= max_seq_len)
        .collect(engine="streaming")
    )

    indexed = requests.with_row_index("_q")

    n = requests.height

    ids = np.zeros(
        shape=(n, max_seq_len),
        dtype=np.int32,
    )

    cats = np.zeros(
        (n, max_seq_len, len(META_COLS)),
        dtype=np.int32,
    )

    events = np.zeros(
        (n, max_seq_len),
        dtype=np.int32,
    )

    numbers = np.zeros(
        (n, max_seq_len, QUERY_NUM_DIM),
        dtype=np.float32,
    )

    mask = np.zeros(
        (n, max_seq_len),
        dtype=bool,
    )

    # Recover anchor location from its recent historical context.
    anchor_metadata = (
        indexed.select(
            "_q",
            "anchor_item_id",
            *context_keys,
        )
        .join(
            recent.select(
                *context_keys,
                pl.col("item_id").alias("anchor_item_id"),
                "location_id",
            ),
            on=[
                *context_keys,
                "anchor_item_id",
            ],
            how="left",
        )
        .sort("_q")
    )

    # Position zero always contains the anchor item
    ids[:, 0] = vocab.encode(requests["anchor_item_id"].to_numpy())

    cats[:, 0] = encode_metadata(anchor_metadata)

    events[:, 0] = EVENT_IDS["view"]

    # Explicit anchor flag
    numbers[:, 0, 3] = 1.0

    mask[:, 0] = True

    # Attach recent history to each request
    rows = (
        indexed.select(
            "_q",
            "anchor_item_id",
            *context_keys,
        )
        .join(
            recent,
            on=context_keys,
            how="inner",
        )
        .filter(pl.col("item_id") != pl.col("anchor_item_id"))
        .sort(["_q", "context_rank"])
        .with_columns(pl.col("item_id").cum_count().over("_q").alias("position"))
        .filter(pl.col("position") < max_seq_len)
    )

    if rows.height:
        q = rows["_q"].to_numpy()
        p = rows["position"].to_numpy()

        ids[q, p] = vocab.encode(rows["item_id"].to_numpy())

        cats[q, p] = encode_metadata(rows)

        events[q, p] = (
            rows["last_event_type"]
            .replace_strict(
                EVENT_IDS,
                default=0,
                return_dtype=pl.Int32,
            )
            .to_numpy()
        )

        age = (cutoff - rows["last_event_us"].to_numpy()) / HOUR_US

        numbers[q, p, 0] = np.log1p(np.maximum(age, 0))

        numbers[q, p, 1] = np.log1p(rows["n_views"].to_numpy())

        numbers[q, p, 2] = rows["has_favorite"].to_numpy().astype(np.float32)

        mask[q, p] = True

    # Keep exact original IDs even for items outside the embedding vocabulary.
    contexts = contexts.with_row_index("_context")
    personal = (
        history.filter(
            (pl.col(TIME) < cutoff)
            & (pl.col(TIME) >= cutoff - 14 * DAY_US)
            & pl.col("event_type").is_in(["view", "favorite"])
        )
        .join(contexts.lazy(), on=context_keys, how="inner")
        .group_by("_context", "item_id")
        .agg(
            pl.col(TIME).max().alias("last_seen"),
            (pl.col("event_type") == "view").sum().alias("views"),
            (pl.col("event_type") == "favorite").any().alias("favorite"),
        )
        .sort(["_context", "last_seen", "item_id"], descending=[False, True, False])
        .group_by("_context")
        .head(200)
        .sort(["_context", "item_id"])
        .with_columns(
            (pl.col("item_id").cum_count().over("_context") - 1).alias("slot")
        )
        .collect(engine="streaming")
    )
    history_context = requests.join(
        contexts, on=context_keys, how="left", maintain_order="left"
    )["_context"].to_numpy()
    # Padding must sort after every signed int32 ID, including zero.
    history_ids = np.full((contexts.height, 200), 2**31, dtype=np.int64)
    history_features = np.zeros((contexts.height, 200, 3), dtype=np.float32)
    slots = (personal["_context"].to_numpy(), personal["slot"].to_numpy())
    history_ids[slots] = personal["item_id"].to_numpy()
    history_features[slots] = personal.select(
        ((cutoff - pl.col("last_seen")) / DAY_US).log1p(),
        pl.col("views").log1p(),
        pl.col("favorite"),
    ).to_numpy()

    return QueryTable(
        requests=requests,
        ids=ids,
        cats=cats,
        events=events,
        numbers=numbers,
        mask=mask,
        history_context=history_context,
        history_ids=history_ids,
        history_features=history_features,
    )


@dataclass
class ItemTable:
    """
    Point-in-time feature snapshot.

    Features used:
        - item id, microcat, region, location embeddings
        - views in 24h and 7d
        - adds to favorites in 24h and 7d
        - messages in 24h and 7d
        - time of last event
        - has interaction history flag
    """

    frame: pl.DataFrame
    raw_ids: np.ndarray

    ids: np.ndarray
    cats: np.ndarray
    numbers: np.ndarray

    def lookup(self, item_ids: np.ndarray) -> np.ndarray:
        """Map original IDs to snapshot rows."""

        result = np.zeros(
            item_ids.shape,
            dtype=np.int32,
        )

        if not len(self.raw_ids):
            return result

        pos = np.searchsorted(
            self.raw_ids,
            item_ids,
        )

        safe = np.minimum(pos, len(self.raw_ids) - 1)

        valid = (pos < len(self.raw_ids)) & (self.raw_ids[safe] == item_ids)

        result[valid] = pos[valid] + 1

        return result

    def batch(self, rows):
        rows = np.asarray(rows)
        valid = rows > 0
        raw_ids = np.full(rows.shape, 2**31, dtype=np.int64)
        raw_ids[valid] = self.raw_ids[rows[valid] - 1]
        return {
            "raw_ids": raw_ids,
            "ids": self.ids[rows],
            "cats": self.cats[rows],
            "numbers": self.numbers[rows],
        }


def build_item_table(
    history: pl.LazyFrame,
    catalog: pl.DataFrame,
    vocab: ItemVocabulary,
    cutoff: int,
) -> ItemTable:
    """Build item-side features using only pre-cutoff events."""

    catalog = catalog.sort("item_id")

    assert catalog["item_id"].n_unique() == catalog.height

    recent_24h = pl.col(TIME) >= cutoff - DAY_US

    stats = (
        history.filter(pl.col(TIME) < cutoff)
        .join(
            catalog.lazy().select("item_id"),
            on="item_id",
            how="semi",
        )
        .group_by("item_id")
        .agg(
            (recent_24h & (pl.col("event_type") == "view")).sum().alias("views_24h"),
            (recent_24h & (pl.col("event_type") == "favorite"))
            .sum()
            .alias("favorites_24h"),
            (recent_24h & (pl.col("event_type") == "first_text_message"))
            .sum()
            .alias("messages_24h"),
            pl.col("location_id")
            .sort_by([TIME, "location_id"])
            .last()
            .alias("historical_location_id"),
        )
        .collect(engine="streaming")
    )

    items = catalog.join(
        stats,
        on="item_id",
        how="left",
    )

    if "location_id" in items.columns:
        items = items.with_columns(
            pl.coalesce(
                "location_id",
                "historical_location_id",
            ).alias("location_id")
        )
    else:
        items = items.with_columns(
            pl.col("historical_location_id").alias("location_id")
        )

    count_cols = [
        "views_7d",
        "favorites_7d",
        "messages_7d",
        "views_24h",
        "favorites_24h",
        "messages_24h",
    ]

    items = items.with_columns(
        pl.col(count_cols).fill_null(0),
        pl.col("last_seen_us").is_not_null().cast(pl.Float32).alias("has_history"),
        ((cutoff - pl.col("last_seen_us")) / HOUR_US)
        .fill_null(720.0)
        .clip(lower_bound=0)
        .alias("activity_age_hours"),
    ).sort("item_id")

    raw_ids = items["item_id"].to_numpy()

    ids = vocab.encode(raw_ids)

    cats = encode_metadata(items)

    # Log-transform skewed popularity and age statistics.
    numbers = (
        items.select(
            *[
                pl.col(col).cast(pl.Float32).log1p()
                for col in [
                    *count_cols,
                    "activity_age_hours",
                ]
            ],
            pl.col("has_history"),
        )
        .to_numpy()
        .astype(np.float32)
    )

    # Snapshot row zero is reserved for padded candidates.
    return ItemTable(
        frame=(items.select("item_id", *SEGMENT).with_row_index("item_row", offset=1)),
        raw_ids=raw_ids,
        ids=np.pad(ids, (1, 0)),
        cats=np.pad(
            cats,
            ((1, 0), (0, 0)),
        ),
        numbers=np.pad(
            numbers,
            ((1, 0), (0, 0)),
        ),
    )
