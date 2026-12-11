import faiss
import numpy as np
import polars as pl

from recommender.validation import SEGMENT


def retrieve_embeddings(
    *,
    query_ids: np.ndarray,
    query_vectors: np.ndarray,
    item_ids: np.ndarray,
    item_vectors: np.ndarray,
    query_col: str,
    catalog: pl.DataFrame,
    requests: pl.DataFrame,
    cosine: bool = True,
    exclude_self: bool = False,
    k: int = 200,
    batch_size: int = 1024,
) -> pl.DataFrame:
    """
    Perform segmented nearest-neighbor retrieval
    independently of the embedding training method.

    query_ids must be sorted in ascending order.
    """

    faiss.omp_set_num_threads(8)

    # Multiple requests can have the same query entity
    # and segment. Search only once in that case.
    queries = requests.select(query_col, *SEGMENT).unique()

    required_segments = queries.select(SEGMENT).unique()

    # Map original item IDs to embedding matrix rows
    item_mapping = pl.DataFrame(
        {
            "item_id": item_ids,
            "_item_idx": np.arange(
                len(item_ids),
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
            item_vectors[item_indices],
            dtype=np.float32,
        )

        if cosine:
            faiss.normalize_L2(q_vectors)
            faiss.normalize_L2(i_vectors)

        index = faiss.IndexFlatIP(i_vectors.shape[1])

        index.add(i_vectors)

        # Allow room for the query item when excluding it from the results.
        search_k = min(
            k + int(exclude_self),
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

            if exclude_self:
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
