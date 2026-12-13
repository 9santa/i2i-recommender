import numpy as np
import polars as pl
import torch

from recommender.candidates.neural.catalog_training import (
    CatalogTwoTower,
    Segment,
    retrieve_catalog_batches,
    train_catalog_epoch,
)


def test_catalog_loss_and_retrieval_use_the_same_exclusions():
    segment = Segment(
        request_ids=pl.Series(["request"]),
        query_inputs=np.zeros((1, 4), dtype=np.float32),
        item_ids=np.asarray([-1, 0, 3, 5, 6], dtype=np.int32),
        item_vectors=np.zeros((5, 2), dtype=np.float32),
        item_features=np.zeros((5, 4), dtype=np.float32),
        repeats=[[(0, (0.0, 0.0, 0.0)), (1, (0.0, 0.0, 0.0))]],
        excluded=[[0, 4]],
        targets=[[1, 2]],
    )
    model = CatalogTwoTower()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    loss = train_catalog_epoch(model, [segment], optimizer, np.random.default_rng(42))
    # Three eligible logits [4, 0, 0], with two equally weighted positives.
    np.testing.assert_allclose(loss, np.log(np.exp(4) + 2) - 2, rtol=1e-6)
    assert model.repeat_bias[-1].weight.detach().norm() > 0
    predictions = pl.concat(retrieve_catalog_batches(model, [segment], k=4))
    assert predictions["item_id"][0] == 0
    assert set(predictions["item_id"]) == {0, 3, 5}
    assert predictions["rank"].to_list() == [1, 2, 3]


def test_catalog_score_is_invariant_to_als_basis_rotation():
    torch.manual_seed(42)
    model = CatalogTwoTower()
    with torch.no_grad():
        model.query_gate[-1].weight.normal_()
    anchor, history, items = (torch.randn(5, 4) for _ in range(3))
    features = torch.randn(5, 4)
    rotation, _ = torch.linalg.qr(torch.randn(4, 4))
    base = model.encode_query(torch.cat([anchor, history], dim=1))
    rotated = model.encode_query(torch.cat([anchor @ rotation, history @ rotation], dim=1))
    torch.testing.assert_close(
        base @ model.encode_items(items, features).T,
        rotated @ model.encode_items(items @ rotation, features).T,
    )
