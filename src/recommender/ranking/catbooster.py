import numpy as np
import polars as pl

from catboost import CatBoostRanker, Pool

from recommender.ranking.dataset import FEATURES


def make_pool(
    df: pl.DataFrame,
    feature_cols: list[str] | None = None,
) -> Pool:

    if feature_cols is None:
        feature_cols = FEATURES

    # Catboost requires rows of each group to be sorted
    df = df.sort("request_id")

    request_ids = df["request_id"].to_numpy()

    group_ids = np.zeros(shape=len(request_ids), dtype=np.int64)

    # Assign unique sequantial ID to each contiguous run of identical request ids
    group_ids[1:] = np.cumsum(request_ids[1:] != request_ids[:-1])

    return Pool(
        data=df.select(feature_cols).to_numpy(),
        label=df["label"].to_numpy(),
        group_id=group_ids,
        feature_names=feature_cols,
    )


def train_ranker(
    train: pl.DataFrame,
    feature_cols: list[str] | None = None,
) -> CatBoostRanker:

    # Keep groups containing both classes
    train = train.filter(
        (pl.col("label").sum().over("request_id") > 0)
        & (pl.col("label").sum().over("request_id") < pl.len().over("request_id"))
    )

    model = CatBoostRanker(
        loss_function="YetiRank",
        eval_metric="NDCG:top=10",
        iterations=400,
        depth=6,
        learning_rate=0.1,
        border_count=32,
        random_seed=42,
        thread_count=8,
        task_type="GPU",
        verbose=50,
        allow_writing_files=False,
    )

    model.fit(make_pool(train, feature_cols))

    return model


def predict_ranker(
    model: CatBoostRanker,
    features: pl.DataFrame,
    k: int = 100,
) -> pl.DataFrame:

    # Use exactly the feature schema used during training
    scores = model.predict(features.select(model.feature_names_).to_numpy())

    return (
        features.select("request_id", "item_id")
        .with_columns(pl.Series("score", scores))
        .sort(
            ["request_id", "score", "item_id"],
            descending=[False, True, False],
        )
        .with_columns(pl.col("item_id").cum_count().over("request_id").alias("rank"))
        .filter(pl.col("rank") <= k)
        .select("request_id", "item_id", "rank")
    )
