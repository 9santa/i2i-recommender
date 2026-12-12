import numpy as np
import polars as pl
import torch
from torch import nn
from torch.nn import functional as F

from recommender.candidates.als import ALSFactors, fit_als
from recommender.candidates.multiseed import build_seeds
from recommender.validation import DAY_US, SEGMENT, build_fold


def lookup_vectors(
    ids: np.ndarray, factors: ALSFactors
) -> tuple[np.ndarray, np.ndarray]:
    """Look up normalized ALS item embeddings. Unknown IDs receive zero vectors."""
    positions = np.searchsorted(factors.item_ids, ids)
    valid = positions < len(factors.item_ids)
    valid[valid] = factors.item_ids[positions[valid]] == ids[valid]
    vectors = np.zeros((len(ids), factors.item_factors.shape[1]), dtype=np.float32)
    vectors[valid] = factors.item_factors[positions[valid]]
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors /= np.maximum(norms, 1e-8)
    return vectors, valid


def build_query_inputs(
    history: pl.LazyFrame, requests: pl.DataFrame, factors: ALSFactors, cutoff: int
) -> tuple[np.ndarray, np.ndarray]:
    """Concatenate each anchor with the weighted mean of known recent seeds."""
    seeds = build_seeds(history, requests, cutoff, lookback_hours=48, max_seeds=5)
    keys = ["user_id", *SEGMENT]
    contexts = requests.select(keys).unique().with_row_index("context_idx")
    seeds = seeds.join(contexts, on=keys)
    vectors, known = lookup_vectors(seeds["seed_item_id"].to_numpy(), factors)
    groups = seeds["context_idx"].to_numpy()[known]
    weights = seeds["seed_weight"].to_numpy()[known].astype(np.float32)
    history_vectors = np.zeros((contexts.height, vectors.shape[1]), dtype=np.float32)
    totals = np.zeros(contexts.height, dtype=np.float32)
    np.add.at(history_vectors, groups, vectors[known] * weights[:, None])
    np.add.at(totals, groups, weights)
    history_vectors /= np.maximum(totals[:, None], 1e-8)

    rows = requests.join(contexts, on=keys, how="left", maintain_order="left")
    groups = rows["context_idx"].to_numpy()
    anchors, known = lookup_vectors(rows["anchor_item_id"].to_numpy(), factors)
    return np.concatenate([anchors, history_vectors[groups]], axis=1), known | (
        totals[groups] > 0
    )


def build_training_data(
    history: pl.LazyFrame, factors: ALSFactors, cutoff: int, train_days: int = 3
) -> tuple[np.ndarray, ...]:
    """Build positive pairs and their (query index, item ID, segment) metadata."""
    query_parts, item_parts, metadata_parts = [], [], []
    offset = 0
    for day in range(train_days, 0, -1):
        train_cutoff = cutoff - day * DAY_US
        fold = build_fold(history, train_cutoff)
        requests = fold.requests.join(
            fold.targets.select("request_id").unique(), on="request_id", how="semi"
        ).drop_nulls(SEGMENT)
        queries, known_queries = build_query_inputs(
            history, requests, factors, train_cutoff
        )
        pairs = requests.with_row_index("query_idx").join(fold.targets, on="request_id")
        indices = pairs["query_idx"].to_numpy()
        items, known_items = lookup_vectors(pairs["item_id"].to_numpy(), factors)
        valid = known_queries[indices] & known_items
        query_parts.append(queries[indices[valid]])
        item_parts.append(items[valid])
        metadata = (
            pairs.select("query_idx", "item_id", *SEGMENT).to_numpy().astype(np.int64)
        )
        metadata[:, 0] += offset
        metadata_parts.append(metadata[valid])
        offset += requests.height

    if not any(len(part) for part in query_parts):
        raise ValueError("No positive training pairs have known embeddings")
    return (
        np.concatenate(query_parts),
        np.concatenate(item_parts),
        np.concatenate(metadata_parts),
    )


class TwoTower(nn.Module):
    """Asymmetric neural retrieval model with residual ALS embeddings."""

    def __init__(self, dim: int = 32, hidden_dim: int = 128):
        super().__init__()
        self.dim = dim
        self.query_tower = nn.Sequential(
            nn.Linear(dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim),
        )
        self.item_tower = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim),
        )

    def encode_query(self, x: torch.Tensor) -> torch.Tensor:
        anchor, history = x.split(self.dim, dim=-1)
        return F.normalize(0.5 * (anchor + history) + self.query_tower(x), dim=-1)

    def encode_item(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x + self.item_tower(x), dim=-1)


def train_two_tower(
    queries: np.ndarray,
    items: np.ndarray,
    metadata: np.ndarray,
    epochs: int = 5,
    batch_size: int = 1024,
    learning_rate: float = 1e-3,
    temperature: float = 0.1,
    random_seed: int = 42,
) -> TwoTower:
    """Train with in-batch negatives drawn from the query's segment."""
    rng = np.random.default_rng(random_seed)
    torch.manual_seed(random_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TwoTower(dim=items.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    _, segments = np.unique(metadata[:, 2:], axis=0, return_inverse=True)
    order = np.argsort(segments)
    groups = np.split(order, np.flatnonzero(np.diff(segments[order])) + 1)
    positives = {}
    for query, item in metadata[:, :2]:
        positives.setdefault(query, set()).add(item)

    queries = torch.as_tensor(queries, device=device)
    items = torch.as_tensor(items, device=device)
    for _ in range(epochs):
        batches = []
        for group in groups:
            shuffled = rng.permutation(group)
            batches.extend(
                shuffled[i : i + batch_size] for i in range(0, len(group), batch_size)
            )
        rng.shuffle(batches)
        for batch in batches:
            query_ids, item_ids = metadata[batch, :2].T
            # Repeated items and other targets for this query are never negatives.
            mask = np.array(
                [[item in positives[q] for item in item_ids] for q in query_ids]
            )
            if mask.all():
                continue
            np.fill_diagonal(mask, False)
            rows = torch.as_tensor(batch, device=device)
            logits = (
                model.encode_query(queries[rows]) @ model.encode_item(items[rows]).T
            )
            logits = (logits / temperature).masked_fill(
                torch.as_tensor(mask, device=device), -torch.inf
            )
            loss = F.cross_entropy(logits, torch.arange(len(batch), device=device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model


@torch.inference_mode()
def retrieve_two_tower(
    model: TwoTower,
    factors: ALSFactors,
    history: pl.LazyFrame,
    requests: pl.DataFrame,
    catalog: pl.DataFrame,
    blocked: pl.DataFrame,
    cutoff: int,
    k: int = 100,
    batch_size: int = 64,
) -> pl.DataFrame:
    """Retrieve within each segment, excluding anchors and blocked items before top-k."""
    device = next(model.parameters()).device
    model.eval()
    requests = requests.drop_nulls(SEGMENT)
    inputs, valid = build_query_inputs(history, requests, factors, cutoff)
    requests = requests.with_row_index("query_idx").filter(pl.Series(valid))
    catalog = catalog.select("item_id", *SEGMENT).join(
        requests.select(SEGMENT).unique(), on=SEGMENT, how="semi"
    )
    groups = requests.partition_by(SEGMENT, as_dict=True)
    blocked = blocked.join(
        requests.select("user_id").unique(), on="user_id", how="semi"
    )
    blocked_by_user = dict(blocked.group_by("user_id").agg("item_id").iter_rows())
    results = []
    for segment, candidates in catalog.partition_by(SEGMENT, as_dict=True).items():
        ids = candidates["item_id"].to_numpy()
        vectors, known = lookup_vectors(ids, factors)
        ids = ids[known]
        if not len(ids):
            continue
        vectors = torch.as_tensor(vectors[known], device=device)
        embeddings = torch.cat(
            [model.encode_item(chunk) for chunk in vectors.split(batch_size)]
        )
        positions = {item: i for i, item in enumerate(ids)}
        for batch in groups[segment].iter_slices(batch_size):
            query = torch.as_tensor(
                inputs[batch["query_idx"].to_numpy()], device=device
            )
            scores = model.encode_query(query) @ embeddings.T
            for row, (user, anchor) in enumerate(
                batch.select("user_id", "anchor_item_id").iter_rows()
            ):
                excluded = [
                    positions[i]
                    for i in blocked_by_user.get(user, ())
                    if i in positions
                ]
                if anchor in positions:
                    excluded.append(positions[anchor])
                if excluded:
                    scores[row, excluded] = -torch.inf
            values, indices = scores.topk(min(k, len(ids)), dim=1)
            values = values.cpu().numpy()
            rows, cols = np.nonzero(np.isfinite(values))
            results.append(
                pl.DataFrame(
                    {
                        "request_id": batch["request_id"].gather(rows),
                        "item_id": ids[indices.cpu().numpy()[rows, cols]],
                        "score": values[rows, cols],
                        "rank": (cols + 1).astype(np.int32),
                    }
                )
            )
    schema = {
        "request_id": requests.schema["request_id"],
        "item_id": catalog.schema["item_id"],
        "score": pl.Float32,
        "rank": pl.Int32,
    }
    return pl.concat(results) if results else pl.DataFrame(schema=schema)


def fit_two_tower(
    history: pl.LazyFrame, cutoff: int, train_days: int = 3
) -> tuple[TwoTower, ALSFactors]:
    """Fit ALS before the supervised folds, then train both towers."""
    factors = fit_als(
        history=history,
        cutoff=cutoff - train_days * DAY_US,
        factors=32,
        iterations=10,
        lookback_days=14,
    )
    queries, items, metadata = build_training_data(history, factors, cutoff, train_days)
    print("Query inputs:", queries.shape)
    print("Item inputs:", items.shape)
    return train_two_tower(queries, items, metadata), factors
