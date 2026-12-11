from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from gensim.models import Word2Vec

from recommender.validation import (
    DAY_US,
    HOUR_US,
    TIME,
    SEGMENT,
)
from recommender.candidates.embedding_search import (
    retrieve_embeddings,
)


@dataclass
class Item2VecFactors:
    """Item embeddings and their original identifiers."""

    item_ids: np.ndarray
    item_factors: np.ndarray


def build_corpus(
    history: pl.LazyFrame,
    cutoff: int,
    output_path: Path,
    lookback_days: int = 14,
    session_gap_hours: int = 2,
    n_shards: int = 8,
) -> Path:
    """
    Convert historical interactions into a text corpus.

    Each line represents one user session containing
    whitespace-separated item identifiers.
    """

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    total_sessions = 0
    total_tokens = 0

    with output_path.open("w", encoding="utf-8") as file:
        for shard in range(n_shards):
            # Keep all interactions of the same user
            # within the same shard.
            shard_expr = (pl.col("user_id") % n_shards + n_shards) % n_shards

            events = (
                history.filter(
                    (pl.col(TIME) < cutoff)
                    & (pl.col(TIME) >= cutoff - lookback_days * DAY_US)
                    & (shard_expr == shard)
                    & pl.col("region_id").is_not_null()
                )
                .select(
                    "user_id",
                    "item_id",
                    *SEGMENT,
                    TIME,
                )
                .sort(["user_id", *SEGMENT, TIME, "item_id"])
                .collect(engine="streaming")
            )

            if events.is_empty():
                continue

            users = events["user_id"].to_numpy()
            items = events["item_id"].to_numpy()
            cats = events["microcat_id"].to_numpy()
            regions = events["region_id"].to_numpy()
            times = events[TIME].to_numpy()

            # A new session begins whenever the user, segment changes
            # or session gap time has passed.
            new_session = np.ones(events.height, dtype=bool)

            new_session[1:] = (
                (users[1:] != users[:-1])
                | (cats[1:] != cats[:-1])
                | (regions[1:] != regions[:-1])
                | (times[1:] - times[:-1] > session_gap_hours * HOUR_US)
            )

            # Convert session boundaries to unique
            # session identifiers within the shard
            session_ids = np.cumsum(new_session)

            # Remove consecutive occurrences of the same item,
            # while preserving repeated visits later
            keep = np.ones(
                events.height,
                dtype=bool,
            )

            keep[1:] = new_session[1:] | (items[1:] != items[:-1])

            sessions = (
                events.with_columns(pl.Series("session_id", session_ids))
                .filter(pl.Series(keep))
                .group_by(
                    "session_id",
                    maintain_order=True,
                )
                .agg(
                    pl.col("item_id").cast(pl.String).str.join(" ").alias("line"),
                    pl.len().alias("n_items"),
                )
                # single-item sessions have no positive skip-gram context pairs for item2vec
                .filter(pl.col("n_items") >= 2)
            )

            # Write one shard at a time instead of storing the entire corpus in memory
            file.write(
                sessions.select("line").write_csv(
                    include_header=False,
                    quote_style="never",
                )
            )

            total_sessions += sessions.height

            total_tokens += int(sessions["n_items"].sum())

            print(f"Shard {shard + 1}/{n_shards}: {sessions.height:,} sessions")

    print(f"Total sessions: {total_sessions:,}")
    print(f"Total tokens: {total_tokens:,}")

    if total_sessions == 0:
        raise ValueError("Empty Item2Vec corpus (no sessions)")

    return output_path


def fit_item2vec(
    corpus_path: Path,
    vector_size: int = 32,
    window: int = 5,
    min_count: int = 2,
    negative: int = 5,
    epochs: int = 3,
    workers: int = 8,
    seed: int = 42,
) -> Item2VecFactors:
    """Train Skip-gram item embeddings on user sessions."""

    model = Word2Vec(
        corpus_file=str(corpus_path),
        # Use skip-gram instead of CBOW
        sg=1,
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        # Negative sampling objective
        negative=negative,
        hs=0,
        sample=1e-3,
        epochs=epochs,
        workers=workers,
        seed=seed,
    )

    # Gensim stores item IDs as string tokens
    # in vocab order.
    item_ids = np.fromiter(
        map(int, model.wv.index_to_key),
        dtype=np.int32,
        count=len(model.wv.index_to_key),
    )

    # Sort IDs to enable vectorized lookup
    # with np.searchsorted during retrieval.
    order = np.argsort(item_ids)

    item_ids = item_ids[order]

    item_factors = np.ascontiguousarray(
        model.wv.vectors[order],
        dtype=np.float32,
    )

    print(f"Vocabulary size: {len(item_ids):,}")
    print(f"Embeddings matrix shape: {item_factors.shape}")

    return Item2VecFactors(
        item_ids=item_ids,
        item_factors=item_factors,
    )


def retrieve_item2vec(
    factors: Item2VecFactors,
    catalog: pl.DataFrame,
    requests: pl.DataFrame,
    k: int = 200,
) -> pl.DataFrame:
    """
    Retrieve item-to-item candidates using
    cosine similarity of Skip-gram embeddings.
    """

    return retrieve_embeddings(
        query_ids=factors.item_ids,
        query_vectors=factors.item_factors,
        item_ids=factors.item_ids,
        item_vectors=factors.item_factors,
        query_col="anchor_item_id",
        catalog=catalog,
        requests=requests,
        cosine=True,
        exclude_self=True,
        k=k,
    )
