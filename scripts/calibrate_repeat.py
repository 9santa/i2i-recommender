"""Run from the repository root with argument 'select' (D−2) then 'evaluate' (D−1)."""

import argparse
import gc
from pathlib import Path

import numpy as np
import polars as pl
import torch

from recommender.candidates.neural.data import (
    ItemVocabulary,
    build_item_table,
    build_query_table,
    initialize_vocabulary,
)
from recommender.candidates.neural.retrieval import retrieve_neural
from recommender.candidates.neural.two_tower import MultiInterestTwoTower
from recommender.metrics import evaluate
from recommender.validation import DAY_US, SEGMENT, TIME, build_fold

BASE = Path("data/processed/neural_retrieval/fold_d1_fixed")
OUT = BASE / "repeat_calibration"
KEYS = ["request_id", "item_id"]


def report(predictions, targets, viewed):
    # Metrics normalize by all requests with a target in the relevant group.
    hits = predictions.join(targets.select(KEYS), on=KEYS, how="semi")
    rows = []
    for group, truth in [
        ("all", targets),
        ("viewed", targets.join(viewed, on=KEYS, how="semi")),
        ("new", targets.join(viewed, on=KEYS, how="anti")),
    ]:
        positive = hits.join(truth.select(KEYS), on=KEYS, how="semi")
        rows.append(
            dict(
                group=group,
                targets=truth.height,
                hits10=positive.filter(pl.col("rank") <= 10).height,
                **evaluate(positive, truth.select(KEYS)),
            )
        )
    return rows


def run(select):
    OUT.mkdir(exist_ok=True)
    cutoff = (-2 if select else -1) * DAY_US
    history = pl.scan_parquet("data/raw/history.parquet")
    state = torch.load(
        BASE / "best_model.pt", map_location="cpu", mmap=True, weights_only=True
    )
    vectors = state.pop("shared.item.weight")
    if select:
        del vectors
        vocab, vectors = initialize_vocabulary(history, cutoff)
    else:
        vocab = ItemVocabulary(np.load(BASE / "item_ids.npy"))
    model = MultiInterestTwoTower(vectors)
    missing, extra = model.load_state_dict(state, strict=False)
    assert missing == ["shared.item.weight"] and not extra
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_float32_matmul_precision("high")
    model.to(device).eval()
    del vectors, state
    fold = build_fold(history, cutoff)
    cohort = fold.targets if select else fold.raw_targets
    requests = fold.requests.join(
        cohort.select("request_id").unique(), on="request_id", how="semi"
    )
    if select:
        requests = requests.sort("request_id").sample(
            n=min(8192, requests.height), seed=42
        )
    targets = fold.targets.join(
        requests.select("request_id"), on="request_id", how="semi"
    )
    catalog = fold.catalog.join(
        requests.select(SEGMENT).unique(), on=SEGMENT, how="semi"
    )
    blocked = fold.blocked
    del fold
    queries = build_query_table(history, requests, vocab, cutoff)
    items = build_item_table(history, catalog, vocab, cutoff)
    del catalog
    gc.collect()
    user_items = ["user_id", "item_id"]
    context = targets.join(requests.select("request_id", "user_id"), on="request_id")
    viewed_items = (
        history.filter((pl.col(TIME) < cutoff) & (pl.col("event_type") == "view"))
        .select(user_items)
        .join(context.lazy().select(user_items).unique(), on=user_items, how="semi")
        .unique()
        .collect(engine="streaming")
    )
    viewed = context.join(viewed_items, on=user_items, how="semi").select(KEYS)
    if select:
        weights = [0, 1, 2, 4, 8, 16, 32, 64]
    else:
        selection = (
            pl.read_csv(OUT / "selection.csv")
            .filter(pl.col("group") == "all")
            .sort(["ndcg@10", "weight"], descending=[True, False])
        )
        weights = list(dict.fromkeys([1.0, selection["weight"][0]]))
    results = []
    if not select:
        baseline = pl.read_parquet(BASE / "candidates.parquet")
        results.extend(
            dict(weight=0.0, **row) for row in report(baseline, targets, viewed)
        )
        del baseline
    for weight in weights:
        pred = retrieve_neural(model, queries, items, blocked, repeat_weight=weight)
        if not select:
            pred.write_parquet(OUT / "candidates.parquet")
        rows = [
            dict(weight=float(weight), **row) for row in report(pred, targets, viewed)
        ]
        print(rows[0], flush=True)
        results.extend(rows)
        pl.DataFrame(results).write_csv(
            OUT / ("selection.csv" if select else "evaluation.csv")
        )
        del pred


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["select", "evaluate"])
    run(parser.parse_args().phase == "select")
