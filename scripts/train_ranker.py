"""Train CatBoost on temporal candidate datasets with optional query sampling.

Example:
    uv run python scripts/train_ranker.py \
        --train-days -3 -2 --val-days -1 \
        --rows-per-day 4000000 --output runs/ranking/v4_groups_dev
"""

import argparse
import gc
import json
from pathlib import Path
from time import perf_counter

import polars as pl
from catboost import CatBoostRanker

from recommender.metrics import evaluate
from recommender.ranking.catbooster import (
    predict_ranker_parquet,
    train_ranker,
)
from recommender.ranking.dataset import get_feature_names
from recommender.ranking.sampling import sample_query_groups


KEYS = ["request_id", "item_id", "label"]

CLASSICAL_SOURCES = [
    "pop",
    "personal",
    "covis",
    "directed",
    "als_i2i",
    "als_u2i",
    "item2vec",
    "multi_covis",
    "multi_als",
    "multi_item2vec",
]

NEURAL_SOURCES = ["contact_tt", "contact_sasrec"]

LITE_FEATURES = [
    "ui_views_1h",
    "ui_views_6h",
    "ui_views_24h",
    "ui_views_14d",
    "ui_favorites_14d",
    "ui_last_view_hours",
    "ui_last_favorite_hours",
    "ui_view_anchor_time_delta",
    "rrf_score",
    "item_contact_view_ratio",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/processed/ensemble_v3"),
        help="Directory containing day_<day>/dataset.parquet.",
    )
    parser.add_argument(
        "--train-days",
        type=int,
        nargs="+",
        required=True,
    )
    parser.add_argument(
        "--val-days",
        type=int,
        nargs="+",
        default=[],
        help="Optional later folds for evaluation on the full candidate pool.",
    )
    parser.add_argument(
        "--rows-per-day",
        type=int,
        default=4_000_000,
        help="Maximum sampled training rows per day; 0 disables sampling.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed for reproducible query-group sampling.",
    )

    features = parser.add_mutually_exclusive_group()

    features.add_argument(
        "--features",
        choices=["v2", "v3", "v4_lite", "all"],
        default="v4_lite",
        help="Feature preset; 'all' uses every non-key dataset column.",
    )
    features.add_argument(
        "--feature-model",
        type=Path,
        help="Reuse the exact feature names/order of an existing .cbm model.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New run directory for model, config, metrics and predictions.",
    )

    args = parser.parse_args()

    if args.rows_per_day < 0:
        parser.error("--rows-per-day must be non-negative")

    if args.seed < 0:
        parser.error("--seed must be non-negative")

    for name in ("train_days", "val_days"):
        days = getattr(args, name)

        if len(set(days)) != len(days):
            parser.error(f"Duplicate days in --{name.replace('_', '-')}")

        if any(day >= 0 for day in days):
            parser.error("Training and validation require labeled days before D0")

        setattr(args, name, sorted(days))

    # A model must not be evaluated on its training days or earlier days.
    if args.val_days and max(args.train_days) >= min(args.val_days):
        parser.error("All validation days must be later than all training days")

    return args


def fold_path(data_dir: Path, day: int) -> Path:
    return data_dir / f"day_{day}" / "dataset.parquet"


def resolve_features(args: argparse.Namespace) -> list[str]:
    """Resolve the feature schema once, before reading any training rows."""

    if args.feature_model is not None:
        model = CatBoostRanker()
        model.load_model(str(args.feature_model))

        return list(model.feature_names_)

    if args.features == "v2":
        return get_feature_names(CLASSICAL_SOURCES)

    if args.features == "all":
        # Intended for our prepared ranking datasets, not raw event tables.
        schema = pl.scan_parquet(
            fold_path(args.data_dir, args.train_days[0])
        ).collect_schema()

        return [col for col in schema.names() if col not in KEYS]

    base = get_feature_names(CLASSICAL_SOURCES + NEURAL_SOURCES)

    if args.features == "v3":
        return base

    return base + LITE_FEATURES


def validate_inputs(args: argparse.Namespace, feature_cols: list[str]) -> None:
    """Fail early if a fold or required feature is missing."""

    if (
        not feature_cols
        or len(set(feature_cols)) != len(feature_cols)
        or set(feature_cols).intersection(KEYS)
    ):
        raise ValueError("Invalid feature schema")

    for day in args.train_days + args.val_days:
        path = fold_path(args.data_dir, day)

        if not path.is_file():
            raise FileNotFoundError(path)

        schema = pl.scan_parquet(path).collect_schema()
        required = set(KEYS + feature_cols)

        missing = required.difference(schema.names())

        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")

        if day in args.val_days:
            for name in ("targets", "raw_targets"):
                target_path = path.parent / f"{name}.parquet"

                if not target_path.is_file():
                    raise FileNotFoundError(target_path)


def load_full_query_groups(
    path: Path,
    feature_cols: list[str],
) -> pl.DataFrame:
    """Load every trainable query group, without a row budget."""

    # Project only the required fields, not the entire enriched dataset.
    dataset = pl.scan_parquet(path).select(*KEYS, *feature_cols)

    # Learns only from queries with both positive and negative candidates,
    # matching the conditions used by sample_query_groups and train_ranker.
    trainable_queries = (
        dataset.select("request_id", "label")
        .group_by("request_id")
        .agg(
            pl.len().alias("n_rows"),
            pl.col("label").sum().alias("n_pos"),
        )
        .filter((pl.col("n_pos") > 0) & (pl.col("n_pos") < pl.col("n_rows")))
        .select("request_id")
    )

    # Semi join keeps ALL candidate rows of the selected query IDs.
    return dataset.join(
        trainable_queries,
        on="request_id",
        how="semi",
    ).collect(engine="streaming")


def load_training_data(
    args: argparse.Namespace,
    feature_cols: list[str],
) -> tuple[pl.DataFrame, list[dict]]:
    """Load each day under its own row budget and merge query groups."""

    parts = []
    summaries = []

    for day in args.train_days:
        print(f"\nPreparing D{day}", flush=True)

        path = fold_path(args.data_dir, day)

        if args.rows_per_day == 0:
            # No sampling: use every trainable group from the entire fold.
            part = load_full_query_groups(path, feature_cols)
        else:
            # Reuse the existing repository implementation. It samples
            # request IDs, not individual positive/negative rows.
            part = sample_query_groups(
                path=path,
                feature_cols=feature_cols,
                max_rows=args.rows_per_day,
                seed=args.seed,
            )

        if part.is_empty():
            raise ValueError(f"D{day}: no trainable query groups selected")

        # Keep identical column order across sampled and full-data runs.
        part = part.select(*KEYS, *feature_cols)

        summary = {
            "day": day,
            "n_rows": part.height,
            "n_queries": part["request_id"].n_unique(),
            "n_positives": int(part["label"].sum()),
        }
        summaries.append(summary)
        print(summary, flush=True)

        # The same user–anchor pair can occur on different days.
        # Prefixing request_id ensures each day has distinct CatBoost groups.
        part = part.with_columns(
            pl.concat_str(
                [pl.lit(f"d{day}:"), pl.col("request_id").cast(pl.String)]
            ).alias("request_id")
        )

        parts.append(part)
        del part
        gc.collect()

    # Avoid eagerly copying every column into one contiguous chunk.
    # CatBoost may still allocate a large matrix when constructing its Pool.
    train = pl.concat(parts, rechunk=False)
    print(f"\nTraining shape: {train.shape}", flush=True)

    return train, summaries


def evaluate_model(
    model: CatBoostRanker,
    args: argparse.Namespace,
) -> list[dict]:
    """Evaluate the full validation pool and save L2 shortlists for L3."""

    results = []

    for day in args.val_days:
        path = fold_path(args.data_dir, day)

        # Do NOT use query sampling on validation folds. All candidates
        # and all ground-truth queries must participate in evaluation.
        predictions = predict_ranker_parquet(
            model=model,
            path=path,
            k=100,
        )

        predictions.write_parquet(args.output / f"day_{day}_top100.parquet")

        for target_type in ("targets", "raw_targets"):
            targets = pl.read_parquet(path.parent / f"{target_type}.parquet")

            metrics = {
                "day": day,
                "target_type": target_type,
                **evaluate(predictions, targets),
            }

            results.append(metrics)
            print(metrics, flush=True)

            del targets

        del predictions
        gc.collect()

    if results:
        pl.DataFrame(results).write_parquet(args.output / "metrics.parquet")

    return results


def write_json(path: Path, data: dict | list) -> None:
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    feature_cols = resolve_features(args)

    validate_inputs(args, feature_cols)

    # Each experiment gets a separate run directory; do not overwrite
    # a previous checkpoint or mistake stale predictions for this run.
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(
            f"{args.output} is not empty. Choose a new run directory."
        )

    args.output.mkdir(parents=True, exist_ok=True)

    config = {
        "data_dir": str(args.data_dir),
        "train_days": args.train_days,
        "val_days": args.val_days,
        "sampling": "none" if args.rows_per_day == 0 else "query_groups",
        "rows_per_day": args.rows_per_day,
        "sampling_seed": args.seed,
        "feature_preset": (args.features if args.feature_model is None else None),
        "feature_model": (
            str(args.feature_model) if args.feature_model is not None else None
        ),
        "feature_cols": feature_cols,
        "n_features": len(feature_cols),
    }

    write_json(args.output / "config.json", config)
    print(json.dumps(config, indent=2), flush=True)

    start = perf_counter()
    train, summaries = load_training_data(args, feature_cols)

    config["training_folds"] = summaries
    config["training_rows"] = train.height
    config["training_queries"] = sum(s["n_queries"] for s in summaries)
    config["training_positives"] = sum(s["n_positives"] for s in summaries)
    config["preparation_seconds"] = perf_counter() - start
    write_json(args.output / "config.json", config)

    # Keep CatBoost parameters identical to the earlier notebook experiments.
    # train_ranker defines the objective, seed, depth, iterations and GPU mode.
    start = perf_counter()

    model = train_ranker(
        train=train,
        feature_cols=feature_cols,
    )

    model.save_model(str(args.output / "ranker.cbm"))
    config["training_seconds"] = perf_counter() - start
    config["model_params"] = model.get_params()
    write_json(args.output / "config.json", config)

    del train
    gc.collect()

    metrics = evaluate_model(model, args)
    write_json(args.output / "metrics.json", metrics)

    print(f"\nSaved run to {args.output}", flush=True)


if __name__ == "__main__":
    main()
