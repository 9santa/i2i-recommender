"""Train both catalog retrievers against next-day first messages."""

import argparse
import json
import tempfile
import tomllib
from functools import partial
from pathlib import Path

import numpy as np
import polars as pl
import torch

from recommender.candidates.als import ALSFactors, fit_als
from recommender.candidates.neural import contact_cache
from recommender.candidates.neural.catalog_training import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_MAX_SCORES,
    CatalogTwoTower,
    prepare_segments,
    retrieve_catalog_batches,
    train_catalog_epoch,
)
from recommender.candidates.neural.contact_sasrec import ContactSASRec
from recommender.metrics import evaluate
from recommender.submission import prepare_test_inputs
from recommender.validation import DAY_US, TIME, build_fold

KEY = ["request_id", "item_id"]
PAIR = ["user_id", "item_id"]
MODELS = {"two_tower": CatalogTwoTower, "sasrec": ContactSASRec}


def viewed_pairs(history, requests, cutoff):
    return (
        history.filter((pl.col(TIME) < cutoff) & (pl.col("event_type") == "view"))
        .join(requests.select("user_id").unique().lazy(), on="user_id", how="semi")
        .select(PAIR)
        .unique()
        .collect(engine="streaming")
    )


def prepare_day(history, day, factors, sequential, unseen, sample=0, role=None):
    cutoff = day * DAY_US

    fold = build_fold(history, cutoff)

    # Preserve compatibility with previous tests.
    if role is None:
        role = "train" if day <= -3 else "validation"

    training = role == "train"

    # Training/validation require known eligible targets.
    # Export uses the same population as CatBoost V2.
    population = fold.raw_targets if role == "export" else fold.targets

    requests = fold.requests.join(
        population.select("request_id").unique(),
        on="request_id",
        how="semi",
    ).sort("request_id")

    if sample:
        requests = requests.sample(
            min(sample, requests.height),
            seed=42,
        )
    views = viewed_pairs(history, requests, cutoff)
    context = fold.targets.join(
        requests.select("request_id", "user_id"), on="request_id"
    )
    seen = context.join(views, on=PAIR, how="semi").select(KEY)
    novel = context.join(views, on=PAIR, how="anti").select(KEY)
    blocked = fold.blocked
    if unseen:
        blocked = pl.concat([blocked.select(PAIR), views]).unique()
    truth = novel if unseen else context.select(KEY)
    if truth.is_empty():
        raise ValueError(
            f"No eligible contacts on D{day}. Check history and --train-days."
        )

    if training:
        requests = requests.join(truth, on="request_id", how="semi")
    segments = prepare_segments(
        history,
        requests,
        fold.catalog,
        blocked,
        cutoff,
        factors,
        truth if training else None,
        sequential=sequential,
    )
    return segments, {"all": context.select(KEY), "seen": seen, "unseen": novel}


def factors_at(history, day, cache, gpu):
    # Cache only within this run. Reuse exactly the same ALS snapshot across epochs.
    ids, vectors = (cache / f"{day}_{key}.npy" for key in ("ids", "vectors"))
    if not ids.exists():
        factors = fit_als(history, day * DAY_US, use_gpu=gpu)
        np.save(vectors, factors.item_factors)
        np.save(ids, factors.item_ids)
    return ALSFactors(
        user_ids=np.empty(0, np.int32),
        user_factors=np.empty((0, 0), np.float32),
        item_ids=np.load(ids, mmap_mode="r"),
        item_factors=np.load(vectors, mmap_mode="r"),
    )


def measure(model, segments, groups, path=None, pool=None, **batch_options):
    hits = []
    pending = []
    writer = None
    try:
        for batch in retrieve_catalog_batches(model, segments, **batch_options):
            if path:
                import pyarrow.parquet as pq

                table = batch.to_arrow()
                if writer is None:
                    writer = pq.ParquetWriter(path, table.schema)
                writer.write_table(table)
            if groups:
                pending.append(batch)
                if len(pending) >= 128:
                    hits.append(
                        pl.concat(pending).join(groups["all"], on=KEY, how="semi")
                    )
                    pending.clear()
    finally:
        if writer is not None:
            writer.close()
    if not groups:
        return {}
    if pending:
        hits.append(pl.concat(pending).join(groups["all"], on=KEY, how="semi"))
    matched = pl.concat(hits)
    result = {
        "n_requests": groups["all"]["request_id"].n_unique(),
        "n_contacts": groups["all"].height,
    }
    for group, targets in groups.items():
        if targets.height:
            result.update(
                {f"{group}_{k}": v for k, v in evaluate(matched, targets).items()}
            )
    if pool and pool.exists():
        extra = matched.lazy().join(
            pl.scan_parquet(pool).select(KEY), on=KEY, how="anti"
        )
        result["extra_hits"] = extra.collect(engine="streaming").height
        result["extra_coverage"] = result["extra_hits"] / groups["all"].height
    return result


def run(args, cache):
    history = pl.scan_parquet(args.data / "history.parquet")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    names = list(MODELS) if args.model == "both" else [args.model]
    sequential = "sasrec" in names
    native = device.type == "cuda" and torch.cuda.is_bf16_supported(
        including_emulation=False
    )
    if args.precision == "bf16" and not native:
        raise ValueError("Native CUDA BF16 unavailable. Use --precision auto or fp32.")
    args.use_bf16 = native and args.precision != "fp32"
    if device.type == "cuda":
        torch.set_float32_matmul_precision(
            "highest" if args.precision == "fp32" else "high"
        )
    batch_options = {"batch_size": args.batch_size, "max_scores": args.max_scores}
    evaluate_model = partial(measure, **batch_options)
    print(
        f"device={device} bf16={args.use_bf16} batch_size={args.batch_size} max_scores={args.max_scores}",
        flush=True,
    )
    fold_dir = (
        args.cache_dir or args.data.parent / "processed/contact_cache"
    ) / contact_cache.namespace(
        args.data / "history.parquet", args.mode, sequential, args.als_gpu
    )
    root = args.output / args.mode
    root.mkdir(exist_ok=True, parents=True)
    unseen = args.mode == "unseen"
    monitor = ("unseen" if unseen else "all") + "_" + args.metric
    models, optimizers, rngs = {}, {}, {}
    best = dict.fromkeys(names, -float("inf"))
    for name in names:
        torch.manual_seed(42)
        models[name] = MODELS[name]().to(device)
        lr = args.sasrec_lr if name == "sasrec" else args.tower_lr
        optimizers[name] = torch.optim.AdamW(models[name].parameters(), lr=lr)
        rngs[name] = np.random.default_rng(42)
        (root / name).mkdir(exist_ok=True)

    refreshed = set()

    def prepare(day, sample=0, role="train"):
        # Different populations must not share the same cache.
        path = fold_dir / f"day_{day}_{role}_sample_{sample}.fold"
        if (
            not args.no_cache
            and path.is_file()
            and not (args.refresh_cache and path not in refreshed)
        ):
            print(f"Loading {path}", flush=True)
            return contact_cache.load_fold(path)
        print(f"Preparing D{day}", flush=True)
        factors = (
            fit_als(history, day * DAY_US, use_gpu=args.als_gpu)
            if not args.no_cache
            else factors_at(history, day, cache, args.als_gpu)
        )

        fold = prepare_day(
            history,
            day,
            factors,
            sequential,
            unseen,
            sample,
            role=role,
        )
        if not args.no_cache:
            contact_cache.save_fold(path, fold)
            refreshed.add(path)
        return fold

    def log(name, stage, epoch, metrics):
        row = dict(stage=stage, epoch=epoch, **metrics)
        print(name, row, flush=True)
        with (root / name / "metrics.jsonl").open("a") as out:
            print(json.dumps(row), file=out)

    days = list(
        range(
            args.val_day - args.train_days,
            args.val_day,
        )
    )
    for name in names:
        (root / name / "metrics.jsonl").write_text("")
        (root / name / "config.json").write_text(
            json.dumps(vars(args), default=str, indent=2)
        )
    for epoch in range(args.epochs + 1):
        if epoch:
            # Never run GPU ALS concurrently with neural training on a cold cache.
            ready = all(
                (fold_dir / f"day_{day}_train_sample_0.fold").is_file() for day in days
            )
            prefetch = args.prefetch and (
                not args.als_gpu
                or (
                    ready
                    and not args.no_cache
                    and (not args.refresh_cache or epoch > 1)
                )
            )
            for day, (segments, groups) in contact_cache.training_folds(
                days, prepare, prefetch
            ):
                for name, model in models.items():
                    loss = train_catalog_epoch(
                        model,
                        segments,
                        optimizers[name],
                        rngs[name],
                        bf16=args.use_bf16,
                        **batch_options,
                    )
                    log(name, "train", epoch, {"day": day, "loss": loss})
                    if args.train_metrics:
                        log(
                            name,
                            "train_retrieval",
                            epoch,
                            dict(day=day, **evaluate_model(model, segments, groups)),
                        )
                del segments, groups
        segments, groups = prepare(
            args.val_day,
            args.val_size,
            role="validation",
        )
        for name, model in models.items():
            metrics = evaluate_model(
                model,
                segments,
                groups,
                pool=(args.pool / f"day_{args.val_day}/dataset.parquet"),
            )
            log(name, "validation", epoch, metrics)
            if metrics[monitor] > best[name]:
                best[name] = metrics[monitor]
                torch.save(
                    {
                        "weights": model.state_dict(),
                        "epoch": epoch,
                        "monitor": monitor,
                        "value": best[name],
                        "days": days,
                        "mode": args.mode,
                        "val_day": args.val_day,
                    },
                    root / name / "best.pt",
                )
        del segments, groups

    # Restore the selected model weights only once.

    checkpoints = {}

    for name, model in models.items():
        folder = root / name

        checkpoint = torch.load(
            folder / "best.pt",
            map_location=device,
            weights_only=True,
        )

        model.load_state_dict(checkpoint["weights"])

        model.eval()

        checkpoints[name] = checkpoint

    # Generate out-of-time candidates for the ranker.
    for day in sorted(args.export_days):
        segments, groups = prepare(
            day,
            role="export",
        )

        for name, model in models.items():
            folder = root / name

            metrics = evaluate_model(
                model,
                segments,
                groups,
                folder / f"day_{day}.parquet",
                args.pool / f"day_{day}/dataset.parquet",
            )

            log(
                name,
                "test",
                checkpoints[name]["epoch"],
                {"day": day, **metrics},
            )

        del segments, groups

    if args.predict:
        requests, catalog, blocked = prepare_test_inputs(
            history,
            pl.scan_parquet(args.data / "catalog.parquet"),
            pl.read_parquet(args.data / "requests.parquet"),
        )
        if unseen:
            blocked = pl.concat(
                [blocked.select(PAIR), viewed_pairs(history, requests, 0)]
            ).unique()
        segments = prepare_segments(
            history,
            requests,
            catalog,
            blocked,
            0,
            factors_at(history, 0, cache, args.als_gpu),
            sequential=sequential,
        )
        for name, model in models.items():
            evaluate_model(model, segments, None, root / name / "day_0.parquet")


def main():
    config = Path(__file__).resolve().parents[1] / "configs/contacts.toml"
    settings = (
        tomllib.loads(config.read_text(encoding="utf-8")) if config.exists() else {}
    )
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--val-day",
        type=int,
        default=2,
        help="Temporal cutoff used for checkpoint selection.",
    )
    parser.add_argument(
        "--export-days",
        type=int,
        nargs="+",
        default=[-1],
        help="Historical cutoffs used for candidate export.",
    )
    parser.add_argument("--data", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/contacts"))
    parser.add_argument("--pool", type=Path, default=Path("data/processed/ensemble_v2"))
    parser.add_argument("--model", choices=["both", *MODELS], default="both")
    parser.add_argument("--mode", choices=["all", "unseen"], default="all")
    parser.add_argument(
        "--metric", choices=["recall@100", "ndcg@10"], default="recall@100"
    )
    parser.add_argument("--train-days", type=int, default=6)
    parser.add_argument(
        "--val-size", type=int, default=8192, help="0 for all eligible requests"
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--tower-lr", type=float, default=0.003)
    parser.add_argument("--sasrec-lr", type=float, default=0.0003)
    parser.add_argument("--train-metrics", action="store_true")
    parser.add_argument("--als-gpu", action="store_true")
    parser.add_argument("--predict", action="store_true")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=settings.get("batch_size", DEFAULT_BATCH_SIZE),
        help="Max requests per segment batch",
    )
    parser.add_argument(
        "--max-scores",
        type=int,
        default=settings.get("max_scores", DEFAULT_MAX_SCORES),
        help="Soft cap on score matrix elements",
    )
    parser.add_argument(
        "--precision",
        choices=["auto", "bf16", "fp32"],
        default=settings.get("precision", "auto"),
        help="Training precision",
    )
    parser.add_argument("--cache-dir", type=Path)
    cache_flags = parser.add_mutually_exclusive_group()
    cache_flags.add_argument("--no-cache", action="store_true")
    cache_flags.add_argument("--refresh-cache", action="store_true")
    parser.add_argument(
        "--prefetch",
        action=argparse.BooleanOptionalAction,
        default=settings.get("prefetch", False),
        help="Load one training day ahead (extra RAM)",
    )
    args = parser.parse_args()

    if args.val_day >= 0:
        parser.error("Validation day must be negative")

    if any(day <= args.val_day or day >= 0 for day in args.export_days):
        parser.error("Export days must be after validation and before the test cutoff")

    if (
        args.precision not in {"bf16", "auto", "fp32"}
        or type(args.prefetch) is not bool
    ):
        parser.error("Invalid precision or prefetch in configs/contacts.toml")
    if any(type(x) is not int or x < 1 for x in (args.batch_size, args.max_scores)):
        parser.error("batch-size and max-scores must be positive")
    if args.train_days < 1 or args.epochs < 1 or args.val_size < 0:
        parser.error("Use positive train-days and epochs, non-negative val-size")
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output) as cache:
        run(args, Path(cache))


if __name__ == "__main__":
    main()
