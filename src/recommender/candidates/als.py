from dataclasses import dataclass

import faiss
import implicit.gpu
import numpy as np
import polars as pl

from implicit.als import AlternatingLeastSquares
from scipy.sparse import csr_matrix

from recommender.validation import DAY_US, TIME, SEGMENT


@dataclass
class ALSFactors:
    """
    Embeddings and mapping from matrix indices
    to original user/item identifiers.
    """

    user_ids: np.ndarray
    item_ids: np.ndarray

    user_factors: np.ndarray
    item_factors: np.ndarray


def fit_als(
    history: pl.LazyFrame,
    cutoff: int,
    lookback_days: int = 14,
    factors: int = 32,
    iterations: int = 10,
    regularization: float = 0.1,
    min_item_users: int = 2,
    use_gpu: bool = True,
    seed: int = 42,
) -> ALSFactors:
    """
    Train implicit ALS on interactions observed
    strictly before the prediction cutoff.
    """

    # Assign different confidence weights to event types
    event_weight = (
        pl.when(pl.col("event_type") == "view")
        .then(1.0)
        .when(pl.col("event_type") == "favorite")
        .then(3.0)
        .otherwise(6.0)
        .cast(pl.Float32)
    )

    # Aggregate multiple interactions into unique user-item pairs
    pairs = (
        history.filter(
            (pl.col(TIME) < cutoff)
            & (pl.col(TIME) >= cutoff - lookback_days * DAY_US)
            & pl.col("event_type").is_in(["view", "favorite", "first_text_message"])
        )
        .group_by("user_id", "item_id")
        .agg(event_weight.sum().alias("weight"))
        .collect(engine="streaming")
    )

    # Since pairs are unique, the number of rows
    # per item equals its number of users
    supported_items = (
        pairs.group_by("item_id")
        .agg(pl.len().alias("n_users"))
        .filter(pl.col("n_users") >= min_item_users)
        .select("item_id")
    )

    pairs = pairs.join(
        supported_items,
        on="item_id",
        how="semi",
    )

    # Original IDs are arbitrary signed integers.
    # Convert them to contiguous matrix indices.
    user_ids = np.unique(pairs["user_id"].to_numpy())
    item_ids = np.unique(pairs["item_id"].to_numpy())

    if len(user_ids) == 0 or len(item_ids) == 0:
        raise ValueError("Empty ALS interaction matrix")

    rows = np.searchsorted(
        user_ids,
        pairs["user_id"].to_numpy(),
    ).astype(np.int32)

    cols = np.searchsorted(
        item_ids,
        pairs["item_id"].to_numpy(),
    ).astype(np.int32)

    # Log scaling limits the influence of super active user-item pairs
    confidence = (1.0 + 10.0 * np.log1p(pairs["weight"].to_numpy())).astype(np.float32)

    # Construct a sparse user-item matrix
    interactions = csr_matrix(
        (confidence, (rows, cols)),
        shape=(len(user_ids), len(item_ids)),
        dtype=np.float32,
    )

    print(f"Users: {len(user_ids):,}")
    print(f"Items: {len(item_ids):,}")
    print(f"Interactions: {interactions.nnz:,}")
    print(f"Matrix shape: {interactions.shape}")

    # Release temp arrays before training
    del pairs, rows, cols, confidence, supported_items

    model = AlternatingLeastSquares(
        factors=factors,
        iterations=iterations,
        regularization=regularization,
        use_gpu=use_gpu,
        num_threads=8,
        random_state=seed,
    )

    model.fit(interactions, show_progress=True)

    # GPU factors must be transferred to host memory
    # before retrieval with faiss-cpu
    if use_gpu:
        model = model.to_cpu()

    return ALSFactors(
        user_ids=user_ids,
        item_ids=item_ids,
        user_factors=model.user_factors,
        item_factors=model.item_factors,
    )


def retrieve_als(
    factors: ALSFactors,
    catalog: pl.DataFrame,
    requests: pl.DataFrame,
    mode: str = "i2i",
    k: int = 200,
    batch_size: int = 1024,
) -> pl.DataFrame:
    """
    Retrieve candidates within each eligible segment (microcat, region).

    Modes:
        i2i: cosine similarity between item embeddings.
        u2i: inner product between user and item embeddings.
    """

    if mode == "i2i":
        query_col = "anchor_item_id"
        query_ids = factors.item_ids
        query_vectors = factors.item_factors
    elif mode == "u2i":
        query_col = "user_id"
        query_ids = factors.user_ids
        query_vectors = factors.user_factors
    else:
        raise ValueError(f"Unknown retrieval mode: {mode}")

    faiss.omp_set_num_threads(8)

    # Multiple requests can have the same query entity
    # and segment. Search only once in that case.
    queries = requests.select(query_col, *SEGMENT).unique()

    required_segments = queries.select(SEGMENT).unique()

    # Map original item IDs to embedding matrix rows
    item_mapping = pl.DataFrame(
        {
            "item_id": factors.item_ids,
            "_item_idx": np.arange(
                len(factors.item_ids),
                dtype=np.int32,
            ),
        }
    )

    eligible_items = (
        catalog.select("item_id", *SEGMENT)
        .join(
            required_segments,
            on=SEGMENT,
            how="semi",
        )
        .join(
            item_mapping,
            on="item_id",
            how="inner",
        )
    )

    # Group both queries and searchable items by segment,
    # so we can build an index.
    item_groups = eligible_items.partition_by(
        SEGMENT,
        as_dict=True,
    )

    results: list[pl.DataFrame] = []

    for segment, query_group in queries.partition_by(
        SEGMENT,
        as_dict=True,
    ).items():
        segment_items = item_groups.get(segment)

        if segment_items is None:
            continue

        # Map to original signed integer IDs
        original_ids = query_group[query_col].to_numpy()

        positions = np.searchsorted(query_ids, original_ids)

        valid = (positions < len(query_ids)) & (
            query_ids[np.minimum(positions, len(query_ids) - 1)] == original_ids
        )

        if not valid.any():
            continue

        query_group_ids = original_ids[valid]

        q_vectors = np.ascontiguousarray(query_vectors[positions[valid]])

        item_indices = segment_items["_item_idx"].to_numpy()

        i_vectors = np.ascontiguousarray(
            factors.item_factors[item_indices],
            dtype=np.float32,
        )

        # Cosine similarity for item-to-item search.
        # User-to-item uses raw inner products.
        if mode == "i2i":
            faiss.normalize_L2(q_vectors)
            faiss.normalize_L2(i_vectors)

        index = faiss.IndexFlatIP(i_vectors.shape[1])

        index.add(i_vectors)

        # Retrieva one extra item in i2i because
        # the anchor itself may be the nearest neighbor.
        search_k = min(
            k + int(mode == "i2i"),
            len(item_indices),
        )

        searchable_ids = segment_items["item_id"].to_numpy()

        for start in range(0, len(q_vectors), batch_size):
            stop = start + batch_size

            scores, neighbors = index.search(
                q_vectors[start:stop],
                search_k,
            )

            batch_ids = query_group_ids[start:stop]

            # Convert FAISS indices to original item IDs
            retrieved = pl.DataFrame(
                {
                    query_col: np.repeat(batch_ids, search_k),
                    "item_id": searchable_ids[neighbors.ravel()],
                    "score": scores.ravel().astype(np.float64),
                }
            ).with_columns(
                pl.lit(segment[0])
                .cast(catalog.schema["microcat_id"])
                .alias("microcat_id"),
                pl.lit(segment[1]).cast(catalog.schema["region_id"]).alias("region_id"),
            )

            if mode == "i2i":
                retrieved = retrieved.filter(pl.col(query_col) != pl.col("item_id"))

            results.append(retrieved)

        # Keep only one FAISS index in memory
        del index, i_vectors, q_vectors

    if not results:
        return pl.DataFrame(
            schema={
                query_col: requests.schema[query_col],
                "item_id": catalog.schema["item_id"],
                "score": pl.Float64,
                "microcat_id": catalog.schema["microcat_id"],
                "region_id": catalog.schema["region_id"],
            }
        )

    # Ensure no more than k candidates per source
    return (
        pl.concat(results)
        .sort(
            ["score", "item_id"],
            descending=[True, False],
        )
        .group_by(query_col, *SEGMENT, maintain_order=True)
        .head(k)
    )
