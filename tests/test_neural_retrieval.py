from types import SimpleNamespace

import numpy as np
import polars as pl
import torch

from recommender.candidates.neural.data import ItemVocabulary
from recommender.candidates.neural.sampling import sample_training_fold
from recommender.candidates.neural.train import build_inbatch_eligibility
from recommender.candidates.neural.two_tower import MultiInterestTwoTower
from recommender.validation import DAY_US, TIME


def test_false_negative_mask():
    fold = SimpleNamespace(
        items=SimpleNamespace(raw_ids=np.array([-5, 0, 7, 9, 10])),
        excluded_ids=[np.array([-5, 0, 7, 9]), np.array([10])],
    )
    mask = build_inbatch_eligibility(fold, [0, 0, 0, 0, 1], np.arange(1, 6)[:, None])
    np.testing.assert_array_equal(mask[:4, :4], np.eye(4, dtype=bool))
    assert mask[:, 4].all()


def test_resampling_and_exact_history(tmp_path):
    catalog = pl.DataFrame(
        {"item_id": np.arange(-3, 125, dtype=np.int32)}
    ).with_columns(
        microcat_id=pl.lit(1),
        region_id=pl.lit(1),
        views_7d=pl.lit(1),
        messages_7d=pl.lit(0),
        favorites_7d=pl.lit(0),
        last_seen_us=pl.lit(-1),
    )
    req = pl.DataFrame(
        {
            "request_id": ["r"],
            "user_id": [7],
            "anchor_item_id": [-1],
            "anchor_view_offset_us": [-1],
        }
    ).with_columns(microcat_id=pl.lit(1), region_id=pl.lit(1))
    hist = (
        pl.DataFrame(
            {
                "user_id": [7] * 5,
                "item_id": [-1, 0, 1, 2, 3],
                TIME: [-1, -10 * DAY_US, 0, -15 * DAY_US, -2],
                "event_type": [
                    "view",
                    "favorite",
                    "view",
                    "favorite",
                    "first_text_message",
                ],
            }
        )
        .with_columns(microcat_id=pl.lit(1), region_id=pl.lit(1), location_id=pl.lit(1))
        .lazy()
    )
    fold = SimpleNamespace(
        catalog=catalog,
        requests=req,
        targets=pl.DataFrame({"request_id": ["r", "r"], "item_id": [0, 1]}),
        blocked=pl.DataFrame({"user_id": [7], "item_id": [3]}),
    )
    path = tmp_path / "pool.parquet"
    pl.DataFrame(
        {"request_id": ["r"], "item_id": [4], "a_rank": [1], "label": [0]}
    ).write_parquet(path)
    f = sample_training_fold(
        hist, fold, ItemVocabulary(np.array([-1])), 0, path, n_hard=1, n_random=3
    )
    items, rows = f.draw_candidates(np.random.default_rng(77))
    before = f.items.raw_ids[f.candidate_rows - 1]
    after = items.raw_ids[rows - 1]
    np.testing.assert_array_equal(before[:, :2], after[:, :2])
    assert (after[:, 1] == 4).all()
    assert not np.array_equal(before[:, 2:], after[:, 2:])
    assert not np.isin(after[:, 1:], [-1, 0, 1, 3]).any()

    q = {key: torch.as_tensor(val) for key, val in f.queries.batch([0]).items()}
    assert q["history_ids"][0, :2].tolist() == [-1, 0]
    model = MultiInterestTwoTower(torch.zeros(2, 32))
    ids = torch.tensor([0, 1, 2, 3, 2**31])
    a = model.add_repeat_scores(torch.zeros(1, 5), q, ids)
    b = model.add_repeat_scores(torch.zeros(1, 5), q, ids[None, :])
    torch.testing.assert_close(a, b)
    for weight in (0.0, 4.0):
        base = torch.ones_like(a)
        adjusted = model.add_repeat_scores(base.clone(), q, ids, repeat_weight=weight)
        torch.testing.assert_close(adjusted, base + weight * a)
    assert a[0, 0] > 0 and torch.count_nonzero(a) == 1
    catalog_ids = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    from_catalog = model.add_repeat_scores(torch.zeros(1, 4), q, catalog_ids)
    torch.testing.assert_close(from_catalog, a[:, :4])
    a.sum().backward()
    assert model.repeat_mlp[-1].weight.grad is not None
    assert not model.shared.item.weight.requires_grad
