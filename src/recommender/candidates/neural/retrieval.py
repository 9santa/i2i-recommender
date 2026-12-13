import numpy as np
import polars as pl
import torch

from recommender.validation import SEGMENT

from .data import ItemTable, QueryTable
from .train import to_device
from .two_tower import MultiInterestTwoTower


@torch.inference_mode()
def encode_segment_items(
    model: MultiInterestTwoTower,
    item_table: ItemTable,
    rows: np.ndarray,
    device,
    batch_size: int = 8192,
):
    """Precompute item representations for one segment."""

    vectors = []
    biases = []

    for start in range(
        0,
        len(rows),
        batch_size,
    ):
        batch_rows = rows[start : start + batch_size]

        batch = to_device(
            item_table.batch(batch_rows),
            device,
        )

        embeddings, bias = model.encode_item(batch)

        vectors.append(embeddings)
        biases.append(bias)

    return (
        torch.cat(vectors, dim=0),
        torch.cat(biases, dim=0),
    )


def get_excluded_positions(
    requests: pl.DataFrame,
    item_ids: np.ndarray,
    blocked_by_user: dict,
):
    """Locate anchor and blocked items inside a sorted segment."""

    excluded_rows = []
    excluded_cols = []

    for row_idx, (user_id, anchor_id) in enumerate(
        requests.select(
            "user_id",
            "anchor_item_id",
        ).iter_rows()
    ):
        excluded = np.asarray(
            [
                anchor_id,
                *blocked_by_user.get(user_id, []),
            ],
            dtype=item_ids.dtype,
        )

        positions = np.searchsorted(
            item_ids,
            excluded,
        )

        safe = np.minimum(
            positions,
            len(item_ids) - 1,
        )

        found = (positions < len(item_ids)) & (item_ids[safe] == excluded)

        excluded_rows.extend([row_idx] * int(found.sum()))

        excluded_cols.extend(positions[found].tolist())

    return (
        np.asarray(excluded_rows, dtype=np.int64),
        np.asarray(excluded_cols, dtype=np.int64),
    )


@torch.inference_mode()
def retrieve_neural(
    model: MultiInterestTwoTower,
    queries: QueryTable,
    items: ItemTable,
    blocked: pl.DataFrame,
    k: int = 100,
    query_batch_size: int = 32,
    item_batch_size: int = 4096,
    repeat_weight: float = 1.0,
) -> pl.DataFrame:
    """Exact blockwise multi-interest retrieval within segments."""

    model.eval()

    device = next(model.parameters()).device

    request_groups = queries.requests.with_row_index("query_row").partition_by(
        SEGMENT,
        as_dict=True,
    )

    item_groups = items.frame.partition_by(
        SEGMENT,
        as_dict=True,
    )

    blocked_by_user = dict(
        blocked.join(
            queries.requests.select("user_id").unique(),
            on="user_id",
            how="semi",
        )
        .group_by("user_id")
        .agg("item_id")
        .iter_rows()
    )

    results = []

    for segment, request_group in request_groups.items():
        item_group = item_groups.get(segment)

        if item_group is None or item_group.is_empty():
            continue

        item_group = item_group.sort("item_id")

        item_ids = item_group["item_id"].to_numpy()

        raw_ids = torch.tensor(item_ids, device=device)
        item_rows = item_group["item_row"].to_numpy()

        # Encode item features just once for this segment.
        item_vectors, item_bias = encode_segment_items(
            model=model,
            item_table=items,
            rows=item_rows,
            device=device,
        )

        for start in range(
            0,
            request_group.height,
            query_batch_size,
        ):
            batch = request_group.slice(
                start,
                query_batch_size,
            )

            query_rows = batch["query_row"].to_numpy()

            query_batch = to_device(
                queries.batch(query_rows),
                device,
            )

            interests, interest_mask, interest_bias = model.encode_query(query_batch)

            excluded_rows, excluded_cols = get_excluded_positions(
                requests=batch,
                item_ids=item_ids,
                blocked_by_user=blocked_by_user,
            )

            batch_size = batch.height

            # Maintain the global top-k incrementally.
            best_scores = torch.empty(
                (batch_size, 0),
                device=device,
            )

            best_indices = torch.empty(
                (batch_size, 0),
                dtype=torch.long,
                device=device,
            )

            for item_start in range(
                0,
                len(item_ids),
                item_batch_size,
            ):
                item_end = min(
                    item_start + item_batch_size,
                    len(item_ids),
                )

                scores = model.score_shared(
                    interests,
                    interest_mask,
                    interest_bias,
                    item_vectors[item_start:item_end],
                    item_bias[item_start:item_end],
                )

                scores = model.add_repeat_scores(
                    scores,
                    query_batch,
                    raw_ids[item_start:item_end],
                    repeat_weight=repeat_weight,
                )

                # Exclude invalid candidates before Top-K.
                in_block = (excluded_cols >= item_start) & (excluded_cols < item_end)

                if in_block.any():
                    rows = torch.as_tensor(
                        excluded_rows[in_block],
                        device=device,
                    )

                    cols = torch.as_tensor(
                        excluded_cols[in_block] - item_start,
                        device=device,
                    )

                    scores[rows, cols] = float("-inf")

                local_k = min(
                    k,
                    scores.shape[1],
                )

                local_scores, local_indices = torch.topk(
                    scores,
                    k=local_k,
                    dim=1,
                )

                local_indices += item_start

                # Merge current block with previous best results.
                merged_scores = torch.cat(
                    [
                        best_scores,
                        local_scores,
                    ],
                    dim=1,
                )

                merged_indices = torch.cat(
                    [
                        best_indices,
                        local_indices,
                    ],
                    dim=1,
                )

                merge_k = min(
                    k,
                    merged_scores.shape[1],
                )

                best_scores, positions = torch.topk(
                    merged_scores,
                    k=merge_k,
                    dim=1,
                )

                best_indices = torch.gather(
                    merged_indices,
                    dim=1,
                    index=positions,
                )

            scores_np = best_scores.cpu().numpy()

            indices_np = best_indices.cpu().numpy()

            actual_k = scores_np.shape[1]

            valid = np.isfinite(scores_np.ravel())

            result = pl.DataFrame(
                {
                    "request_id": np.repeat(
                        batch["request_id"].to_numpy(),
                        actual_k,
                    )[valid],
                    "item_id": item_ids[indices_np.ravel()][valid],
                    "score": scores_np.ravel()[valid],
                    "rank": np.tile(
                        np.arange(
                            1,
                            actual_k + 1,
                            dtype=np.int32,
                        ),
                        batch_size,
                    )[valid],
                }
            )

            results.append(result)

        del item_vectors, item_bias

    if not results:
        return pl.DataFrame(
            schema={
                "request_id": pl.String,
                "item_id": pl.Int32,
                "score": pl.Float32,
                "rank": pl.Int32,
            }
        )

    return pl.concat(results).with_columns(
        pl.col("request_id").cast(pl.String),
        pl.col("item_id").cast(pl.Int32),
        pl.col("score").cast(pl.Float32),
        pl.col("rank").cast(pl.Int32),
    )
