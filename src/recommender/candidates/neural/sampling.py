from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from recommender.validation import SEGMENT, ValidationFold

from .data import (
    ItemTable,
    ItemVocabulary,
    QueryTable,
    build_item_table,
    build_query_table,
)


@dataclass
class TrainingFold:
    """Training examples backed by shared feature tables."""

    queries: QueryTable
    items: ItemTable

    query_indices: np.ndarray
    candidate_rows: np.ndarray
    excluded_ids: list[np.ndarray]
    draw_candidates: Callable

    def __len__(self):
        return len(self.query_indices)


def mine_hard_negatives(
    dataset_path: Path,
    n_hard: int = 8,
) -> dict:
    """Select hard negatives from an existing candidate pool."""

    dataset = pl.scan_parquet(dataset_path)

    rank_cols = [
        col for col in dataset.collect_schema().names() if col.endswith("_rank")
    ]

    if not rank_cols:
        raise ValueError("No candidate source ranks found")

    # A candidate is hard if at least one retrieval
    # source ranked it highly.
    rank_expressions = []

    for name in rank_cols:
        rank = pl.col(name).cast(pl.Float64)

        rank_expressions.append(
            pl.when(rank.is_finite() & (rank > 0)).then(rank).otherwise(float("inf"))
        )

    hard = (
        dataset.filter(pl.col("label") == 0)
        .with_columns(pl.min_horizontal(*rank_expressions).alias("_best_rank"))
        .select(
            "request_id",
            "item_id",
            "_best_rank",
        )
        .sort(
            [
                "request_id",
                "_best_rank",
                "item_id",
            ]
        )
        .group_by("request_id")
        .agg(pl.col("item_id").head(n_hard))
        .collect(engine="streaming")
    )

    return dict(hard.iter_rows())


def sample_training_fold(
    history: pl.LazyFrame,
    fold: ValidationFold,
    vocab: ItemVocabulary,
    cutoff: int,
    dataset_path: Path,
    n_hard: int = 8,
    n_random: int = 8,
    random_seed: int = 42,
) -> TrainingFold:
    """Create positive and negative training examples."""

    rng = np.random.default_rng(random_seed)

    target_groups = fold.targets.group_by("request_id").agg(pl.col("item_id").unique())

    positives_by_request = dict(target_groups.iter_rows())

    requests = fold.requests.join(
        target_groups.select("request_id"),
        on="request_id",
        how="semi",
    )

    queries = build_query_table(
        history=history,
        requests=requests,
        vocab=vocab,
        cutoff=cutoff,
    )

    hard_by_request = mine_hard_negatives(
        dataset_path,
        n_hard=n_hard,
    )

    # Build segment-specific sampling pools
    sampling_catalog = fold.catalog.select("item_id", *SEGMENT).join(
        queries.requests.select(SEGMENT).unique(),
        on=SEGMENT,
        how="semi",
    )

    segment_items = {
        segment: df["item_id"].to_numpy()
        for segment, df in (
            sampling_catalog.partition_by(
                SEGMENT,
                as_dict=True,
            ).items()
        )
    }

    blocked_by_user = dict(
        fold.blocked.join(
            queries.requests.select("user_id").unique(),
            on="user_id",
            how="semi",
        )
        .group_by("user_id")
        .agg("item_id")
        .iter_rows()
    )

    excluded_ids = []
    hard_ids = []
    pools = []
    positive_ids = []
    query_indices = []
    for q, row in enumerate(queries.requests.iter_rows(named=True)):
        rid = row["request_id"]
        segment = tuple(row[col] for col in SEGMENT)
        pool = segment_items[segment]
        positives = positives_by_request[rid]
        excluded = {
            *positives,
            row["anchor_item_id"],
            *blocked_by_user.get(row["user_id"], ()),
        }
        excluded_ids.append(np.asarray(sorted(excluded), dtype=pool.dtype))
        hard_ids.append(
            [i for i in hard_by_request.get(rid, ()) if i not in excluded][:n_hard]
        )
        pools.append(pool)
        query_indices.extend([q] * len(positives))
        positive_ids.extend(positives)

    query_indices = np.asarray(query_indices, dtype=np.int32)
    catalog = fold.catalog
    positive_ids = np.asarray(positive_ids, dtype=np.int32)

    def draw_candidates(rng):
        # Hard negatives stay fixed. Draw distinct random items anew from the
        # entire eligible segment, then materialize features only for this epoch.
        missing = 2**31
        negatives = np.full((len(pools), n_hard + n_random), missing, dtype=np.int64)
        for q, pool in enumerate(pools):
            hard = hard_ids[q]
            excluded = set(excluded_ids[q])
            excluded.update(hard)
            random_items = []
            if n_random:
                sample = rng.choice(
                    pool, size=min(len(pool), max(32, n_random * 3)), replace=False
                )
                random_items = [i for i in sample if i not in excluded][:n_random]
                if len(random_items) < n_random and len(sample) < len(pool):
                    remaining = np.setdiff1d(pool, list(excluded.union(random_items)))
                    random_items.extend(
                        rng.choice(
                            remaining,
                            min(len(remaining), n_random - len(random_items)),
                            replace=False,
                        )
                    )
            selected = hard + random_items
            negatives[q, : len(selected)] = selected

        raw = np.column_stack((positive_ids, negatives[query_indices]))
        ids = np.unique(raw[raw != missing]).astype(np.int32)
        selected_catalog = catalog.join(
            pl.DataFrame({"item_id": ids}), on="item_id", how="semi"
        )
        items = build_item_table(history, selected_catalog, vocab, cutoff)
        rows = items.lookup(raw)
        if not np.array_equal(rows != 0, raw != missing):
            raise ValueError("A candidate is missing from its historical item snapshot")
        return items, rows

    items, rows = draw_candidates(rng)
    return TrainingFold(
        queries, items, query_indices, rows, excluded_ids, draw_candidates
    )
