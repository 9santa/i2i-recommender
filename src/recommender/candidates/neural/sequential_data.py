from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from recommender.validation import (
    DAY_US,
    HOUR_US,
    SEGMENT,
    TIME,
)

from .data import ItemVocabulary


EVENT_IDS = {
    "view": 1,
    "favorite": 2,
    "first_text_message": 3,
}

CONTEXT_KEYS = ["user_id", *SEGMENT]


def build_sequences(
    history: pl.LazyFrame,
    cutoff: int,
    max_len: int = 51,
    lookback_days: int = 14,
    contexts: pl.DataFrame | None = None,
    shard: int | None = None,
    n_shards: int = 8,
) -> pl.DataFrame:
    """Build chronological user-segment sequences for SASRec."""

    events = history.filter(
        (pl.col(TIME) < cutoff) & (pl.col(TIME) >= cutoff - lookback_days * DAY_US)
    ).drop_nulls(SEGMENT)

    if contexts is not None:
        events = events.join(
            contexts.select(CONTEXT_KEYS).unique().lazy(),
            on=CONTEXT_KEYS,
            how="semi",
        )

    if shard is not None:
        events = events.filter(pl.col("user_id").hash(seed=42) % n_shards == shard)

    events = events.with_columns(
        pl.col("event_type")
        .replace_strict(
            EVENT_IDS,
            default=0,
            return_dtype=pl.Int32,
        )
        .alias("event_code")
    )

    sort_keys = [TIME, "item_id", "event_code"]

    return (
        events.group_by(CONTEXT_KEYS)
        .agg(
            pl.col("item_id").sort_by(sort_keys).tail(max_len).alias("items"),
            pl.col("event_code").sort_by(sort_keys).tail(max_len).alias("events"),
            pl.col(TIME).sort_by(sort_keys).tail(max_len).alias("times"),
        )
        .collect(engine="streaming")
    )


@dataclass
class SequenceArrays:
    """Right-padded chronological interaction sequences."""

    ids: np.ndarray
    events: np.ndarray
    gaps: np.ndarray
    valid_next: np.ndarray
    segments: np.ndarray

    def __len__(self):
        return len(self.ids)


def pack_sequences(
    sequences: pl.DataFrame,
    vocab: ItemVocabulary,
    max_len: int = 51,
) -> SequenceArrays:
    """Convert variable-length sequences to padded arrays."""

    n = sequences.height

    ids = np.zeros(
        (n, max_len),
        dtype=np.int32,
    )

    events = np.zeros(
        (n, max_len),
        dtype=np.uint8,
    )

    gaps = np.zeros(
        (n, max_len),
        dtype=np.float32,
    )

    valid_next = np.zeros(
        (n, max_len - 1),
        dtype=bool,
    )

    rows = sequences.select(
        "items",
        "events",
        "times",
    )

    for i, (items, event_types, times) in enumerate(rows.iter_rows()):
        if items is None:
            continue

        encoded = vocab.encode(np.asarray(items, dtype=np.int32))

        event_types = np.asarray(event_types, dtype=np.uint8)

        times = np.asarray(times, dtype=np.int64)

        # SASRec retrieves items with ID embeddings.
        # Unknown items are omitted from this sequence model.

        known = encoded != 0

        encoded = encoded[known][-max_len:]

        event_types = event_types[known][-max_len:]

        times = times[known][-max_len:]

        length = len(encoded)

        if length == 0:
            continue

        ids[i, :length] = encoded
        events[i, :length] = event_types

        # Time between consecutive interactions
        delta_hours = (
            np.diff(
                times,
                prepend=times[0],
            )
            / HOUR_US
        )

        gaps[i, :length] = np.log1p(np.maximum(delta_hours, 0))

        # Predict transitions to another item.
        # Skip ambiguous ordering withing identical timestamps.
        valid_next[i, : length - 1] = (encoded[:-1] != encoded[1:]) & (
            times[:-1] < times[1:]
        )

    return SequenceArrays(
        ids=ids,
        events=events,
        gaps=gaps,
        valid_next=valid_next,
        segments=sequences.select(SEGMENT).to_numpy(),
    )


def prepare_pretraining_data(
    history: pl.LazyFrame,
    vocab: ItemVocabulary,
    cutoff: int,
    output_dir: Path,
    n_shards: int = 8,
    max_sequences_per_shard: int | None = 50_000,
):
    """Prepare reusable on-disk SASRec training shards."""

    output_dir.mkdir(parents=True, exist_ok=True)

    paths = []

    for shard in range(n_shards):
        sequences = build_sequences(
            history=history,
            cutoff=cutoff,
            max_len=51,
            shard=shard,
            n_shards=n_shards,
        )

        sequences = sequences.filter(pl.col("items").list.len() >= 2)

        if max_sequences_per_shard is not None:
            sequences = sequences.sort(CONTEXT_KEYS).sample(
                n=min(max_sequences_per_shard, sequences.height),
                seed=42 + shard,
            )

        arrays = pack_sequences(
            sequences,
            vocab,
            max_len=51,
        )

        # Discard seqs without a valid transition
        valid = arrays.valid_next.any(axis=1)

        path = output_dir / f"shard_{shard}.npz"

        np.savez(
            path,
            ids=arrays.ids[valid],
            events=arrays.events[valid],
            gaps=arrays.gaps[valid],
            valid_next=arrays.valid_next[valid],
            segments=arrays.segments[valid],
        )

        paths.append(path)

        print(
            f"Shard {shard + 1}/{n_shards}: "
            f"{valid.sum():,} sequences, "
            f"{arrays.valid_next[valid].sum():,} targets"
        )

    return paths


@dataclass
class SASQueryTable:
    requests: pl.DataFrame

    ids: np.ndarray
    events: np.ndarray
    gaps: np.ndarray
    anchor_ids: np.ndarray

    def batch(self, indices):

        return {
            "ids": self.ids[indices],
            "events": self.events[indices],
            "gaps": self.gaps[indices],
            "anchor_ids": self.anchor_ids[indices],
        }


def build_sasrec_queries(
    history: pl.LazyFrame,
    requests: pl.DataFrame,
    vocab: ItemVocabulary,
    cutoff: int,
    max_len: int = 50,
) -> SASQueryTable:

    requests = requests.drop_nulls(SEGMENT).sort("request_id")

    sequences = build_sequences(
        history=history,
        cutoff=cutoff,
        max_len=max_len,
        contexts=requests.select(CONTEXT_KEYS).unique(),
    )

    aligned = (
        requests.with_row_index("_row")
        .join(
            sequences,
            on=CONTEXT_KEYS,
            how="left",
        )
        .sort("_row")
    )

    arrays = pack_sequences(
        aligned,
        vocab,
        max_len=max_len,
    )

    return SASQueryTable(
        requests=requests,
        ids=arrays.ids,
        events=arrays.events,
        gaps=arrays.gaps,
        anchor_ids=vocab.encode(requests["anchor_item_id"].to_numpy()),
    )


@dataclass
class SASItemTable:
    frame: pl.DataFrame
    ids: np.ndarray

    def batch(self, rows):

        return {
            "ids": self.ids[rows],
        }


def build_sasrec_items(
    catalog: pl.DataFrame,
    vocab: ItemVocabulary,
) -> SASItemTable:
    """Keep searchable items with known ID embeddings."""

    frame = catalog.select("item_id", *SEGMENT).drop_nulls(SEGMENT).sort("item_id")

    ids = vocab.encode(frame["item_id"].to_numpy())

    known = ids != 0

    frame = frame.filter(pl.Series(known)).with_row_index("item_row")

    return SASItemTable(
        frame=frame,
        ids=ids[known],
    )
