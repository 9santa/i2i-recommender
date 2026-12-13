"""Train on D−3, select on D−2, and evaluate on D−1 from the repository root."""

import argparse
import gc
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq
import torch

from recommender.candidates.als import ALSFactors, fit_als
from recommender.candidates.neural.catalog_training import (
    CatalogTwoTower,
    prepare_segments,
    retrieve_catalog_batches,
    train_catalog_epoch,
)
from recommender.metrics import evaluate
from recommender.validation import DAY_US, TIME, build_fold

ROOT = Path("data/processed/neural_retrieval/catalog_training")
HISTORY = Path("data/raw/history.parquet")
KEYS = ["request_id", "item_id"]
SEED = 42


def load_factors(history, day, device):
    id_path = ROOT / f"d{abs(day)}_item_ids.npy"
    vector_path = ROOT / f"d{abs(day)}_item_factors.npy"
    if not id_path.exists() or not vector_path.exists():
        factors = fit_als(history, day * DAY_US, use_gpu=device.type == "cuda")
        np.save(id_path, factors.item_ids)
        np.save(vector_path, factors.item_factors)
    return ALSFactors(
        user_ids=np.empty(0, dtype=np.int32),
        user_factors=np.empty((0, 0), dtype=np.float32),
        item_ids=np.load(id_path, mmap_mode="r"),
        item_factors=np.load(vector_path, mmap_mode="r"),
    )


def prepare_day(history, day, device, sample_size=None):
    factors = load_factors(history, day, device)
    fold = build_fold(history, day * DAY_US)
    cohort = fold.raw_targets if day == -1 else fold.targets
    requests = fold.requests.join(
        cohort.select("request_id").unique(), on="request_id", how="semi"
    )
    if sample_size:
        requests = requests.sort("request_id").sample(
            min(requests.height, sample_size), seed=SEED
        )
    ids = requests.select("request_id")
    targets = fold.targets.join(ids, on="request_id", how="semi")
    raw = fold.raw_targets.join(ids, on="request_id", how="semi")
    segments = prepare_segments(
        history,
        requests,
        fold.catalog,
        fold.blocked,
        fold.cutoff,
        factors,
        targets if day == -3 else None,
    )
    print(
        f"D{day}: {requests.height:,} requests, {targets.height:,} eligible positives",
        flush=True,
    )
    return segments, targets, raw, requests


def collect_hits(predictions, targets):
    frames = [
        batch.join(targets.select(KEYS), on=KEYS, how="semi") for batch in predictions
    ]
    return pl.concat(frames)


def train(history, device, epochs):
    training, _, _, _ = prepare_day(history, -3, device)
    validation, targets, _, _ = prepare_day(history, -2, device, sample_size=8192)
    torch.manual_seed(SEED)
    model = CatalogTwoTower().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    rng = np.random.default_rng(SEED)
    log = []
    best = -np.inf
    for epoch in range(epochs + 1):
        loss = train_catalog_epoch(model, training, optimizer, rng) if epoch else None
        hits = collect_hits(retrieve_catalog_batches(model, validation), targets)
        metrics = evaluate(hits, targets)
        row = dict(epoch=epoch, catalog_loss=loss, **metrics)
        print(row, flush=True)
        log.append(row)
        pl.DataFrame(log).write_csv(ROOT / "validation.csv")
        if metrics["ndcg@10"] > best:
            best = metrics["ndcg@10"]
            torch.save(
                {"epoch": epoch, "weights": model.state_dict()}, ROOT / "best.pt"
            )


def write_candidates(model, segments, path):
    with pq.ParquetWriter(
        path,
        pl.DataFrame(
            schema={
                "request_id": pl.String,
                "item_id": pl.Int32,
                "score": pl.Float32,
                "rank": pl.Int32,
            }
        )
        .to_arrow()
        .schema,
        compression="zstd",
    ) as writer:
        for batch in retrieve_catalog_batches(model, segments):
            writer.write_table(batch.to_arrow())


def evaluate_final(history, device):
    segments, targets, raw, requests = prepare_day(history, -1, device)
    checkpoint = torch.load(ROOT / "best.pt", map_location=device, weights_only=True)
    cutoff = -DAY_US
    context = targets.join(requests.select("request_id", "user_id"), on="request_id")
    user_item = ["user_id", "item_id"]
    views = (
        history.filter((pl.col(TIME) < cutoff) & (pl.col("event_type") == "view"))
        .select(user_item)
        .join(context.lazy().select(user_item).unique(), on=user_item, how="semi")
        .unique()
        .collect(engine="streaming")
    )
    viewed = context.join(views, on=user_item, how="semi").select(KEYS)
    unseen = targets.join(viewed, on=KEYS, how="anti")
    old_pool = pl.scan_parquet(
        "data/processed/ensemble_v2/day_-1/dataset.parquet"
    ).select(KEYS)
    missing = (
        targets.lazy().join(old_pool, on=KEYS, how="anti").collect(engine="streaming")
    )
    torch.manual_seed(SEED)
    model = CatalogTwoTower().to(device)
    log = []
    for name in ("epoch_0", "trained"):
        if name == "trained":
            model.load_state_dict(checkpoint["weights"])
        path = ROOT / f"{name}_candidates.parquet"
        write_candidates(model, segments, path)
        hits = (
            pl.scan_parquet(path)
            .join(raw.lazy(), on=KEYS, how="semi")
            .collect(engine="streaming")
        )
        for group, truth in [
            ("eligible", targets),
            ("raw", raw),
            ("viewed", viewed),
            ("new", unseen),
        ]:
            extra = None
            if group == "eligible":
                extra = missing.join(hits, on=KEYS, how="semi").height
            row = dict(
                model=name,
                target_group=group,
                new_pool_pairs=extra,
                **evaluate(hits, truth),
            )
            print(row, flush=True)
            log.append(row)
    pl.DataFrame(log).write_csv(ROOT / "evaluation.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["train", "evaluate", "all"], default="all")
    parser.add_argument("--epochs", type=int, default=8)
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    history = pl.scan_parquet(HISTORY)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("high")
    if args.phase in ("train", "all"):
        train(history, device, args.epochs)
        gc.collect()
    if args.phase in ("evaluate", "all"):
        evaluate_final(history, device)


if __name__ == "__main__":
    main()
