from pathlib import Path
from time import perf_counter

import polars as pl

from recommender.validation import SEGMENT
from recommender.ranking.dataset import build_features
from recommender.candidates.baseline import (
    build_popularity,
    build_personal,
)
from recommender.candidates.covisitation import (
    build_edges,
    get_neighbors,
)
from recommender.candidates.als import (
    fit_als,
    retrieve_als,
)
from recommender.candidates.item2vec import (
    build_corpus,
    fit_item2vec,
    retrieve_item2vec,
)
from recommender.candidates.multiseed import (
    build_seeds,
    make_seed_requests,
    aggregate_neighbors,
)


def build_ranking_features(
    history: pl.LazyFrame,
    requests: pl.DataFrame,
    catalog: pl.DataFrame,
    blocked: pl.DataFrame,
    cutoff: int,
    work_dir: Path,
    batch_size: int = 4096,
    additional_sources: list[tuple[str, pl.DataFrame, list[str], int]] | None = None,
) -> pl.DataFrame:
    """
    Build features from all retrieval sources.

    The same pipeline is used for historical folds
    and final test inference.
    """

    start = perf_counter()

    work_dir.mkdir(parents=True, exist_ok=True)

    i2i_keys = ["anchor_item_id", *SEGMENT]
    u2i_keys = ["user_id", *SEGMENT]

    # 1. Basic candidate sources
    popularity = build_popularity(catalog=catalog)

    personal = build_personal(
        history=history,
        requests=requests,
        catalog=catalog,
        blocked=blocked,
        cutoff=cutoff,
    )

    print("Popularity and Personal sources prepared")

    # 2. Prepare recent user interests
    seeds = build_seeds(
        history=history,
        requests=requests,
        cutoff=cutoff,
    )

    seed_requsts = make_seed_requests(seeds)

    anchor_requests = requests.select(i2i_keys).unique()

    # Retrieve neighbors for anchors and additional seeds
    # together to avoid duplicate computations
    all_i2i_requests = pl.concat(
        [
            anchor_requests,
            seed_requsts.select(i2i_keys),
        ]
    ).unique()

    # 3. Co-covisitation and directed graph
    edges = build_edges(
        history=history,
        anchor_ids=all_i2i_requests["anchor_item_id"].unique().to_numpy(),
        cutoff=cutoff,
    )

    all_covis = get_neighbors(
        edges=edges,
        catalog=catalog,
        score_col="covis_score",
        k=200,
    )

    covis = all_covis.join(
        anchor_requests,
        on=i2i_keys,
        how="semi",
    )

    directed = get_neighbors(
        edges=edges,
        catalog=catalog,
        score_col="directed_score",
        k=200,
    ).join(
        anchor_requests,
        on=i2i_keys,
        how="semi",
    )

    multi_covis = aggregate_neighbors(
        seeds,
        all_covis,
        blocked=blocked,
    )

    del edges, all_covis

    print("Graph sources prepared")

    # 4. ALS embeddings
    als_factors = fit_als(
        history=history,
        cutoff=cutoff,
    )

    all_als_i2i = retrieve_als(
        factors=als_factors,
        catalog=catalog,
        requests=all_i2i_requests,
        mode="i2i",
        k=200,
    )

    als_i2i = all_als_i2i.join(
        anchor_requests,
        on=i2i_keys,
        how="semi",
    )

    als_u2i = retrieve_als(
        factors=als_factors,
        catalog=catalog,
        requests=requests,
        mode="u2i",
        k=200,
    )

    multi_als = aggregate_neighbors(
        seeds,
        all_als_i2i,
        blocked=blocked,
    )

    del als_factors, all_als_i2i

    print("ALS sources prepared")

    # 5. Item2Vec embeddings.
    # Corpus contains only pre-cutoff interactions.
    corpus_path = build_corpus(
        history=history,
        cutoff=cutoff,
        output_path=work_dir / "sessions.txt",
    )

    item2vec_factors = fit_item2vec(corpus_path=corpus_path)

    all_item2vec = retrieve_item2vec(
        factors=item2vec_factors,
        catalog=catalog,
        requests=all_i2i_requests,
        k=200,
    )

    item2vec = all_item2vec.join(
        anchor_requests,
        on=i2i_keys,
        how="semi",
    )

    multi_item2vec = aggregate_neighbors(
        seeds,
        all_item2vec,
        blocked=blocked,
    )

    del item2vec_factors, all_item2vec

    print("Item2Vec sources prepared")

    # 6. Additional sources follow the same interface
    extra_sources = [
        ("als_i2i", als_i2i, i2i_keys, 60),
        ("als_u2i", als_u2i, u2i_keys, 60),
        ("item2vec", item2vec, i2i_keys, 40),
        ("multi_covis", multi_covis, u2i_keys, 80),
        ("multi_als", multi_als, u2i_keys, 60),
        ("multi_item2vec", multi_item2vec, u2i_keys, 40),
    ]

    # Register external request-level retrievers.
    extra_sources.extend(additional_sources or [])

    # 7. Merge candidates and construct ranker features.
    features = build_features(
        requests=requests,
        catalog=catalog,
        blocked=blocked,
        popularity=popularity,
        personal=personal,
        covis=covis,
        directed=directed,
        cutoff=cutoff,
        batch_size=batch_size,
        extra_sources=extra_sources,
    )

    print(f"Features: {features.shape}")

    print(f"Pipeline elapsed: {perf_counter() - start:.1f} sec")

    return features
