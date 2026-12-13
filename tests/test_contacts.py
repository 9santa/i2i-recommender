import sys

import numpy as np
import polars as pl
import pytest
import torch

from recommender.candidates.als import ALSFactors
from recommender.candidates.neural.catalog_training import (
    retrieve_catalog_batches,
    train_catalog_epoch,
)
from recommender.candidates.neural.contact_sasrec import ContactSASRec
from recommender.validation import DAY_US, HOUR_US, TIME
from scripts.train_contacts import main, prepare_day


def example():
    rows = []
    for user in [21, 22]:
        for item in range(1, 21):
            rows.append((user, item, "view", -10 * DAY_US))
    for day in range(-8, 0):
        cutoff = day * DAY_US
        user = -day
        for item, event, hour in [
            (3, "view", -12),
            (3, "favorite", -11),
            (4, "first_text_message", -9),
            (1, "view", -1),
            (2, "first_text_message", 0),
            (3, "first_text_message", 1),
            (4, "first_text_message", 2),
            (1, "first_text_message", 3),
            (5, "view", 4),
            (6, "first_text_message", 24),
        ]:
            rows.append((user, item, event, cutoff + hour * HOUR_US))
    rows.append((99, 1, "view", -HOUR_US))
    return pl.DataFrame(
        rows, schema=["user_id", "item_id", "event_type", TIME], orient="row"
    ).with_columns(
        pl.lit(1).alias("microcat_id"),
        pl.lit(1).alias("location_id"),
        pl.lit(1).alias("region_id"),
    )


@pytest.mark.parametrize("unseen", [False, True])
def test_contact_window_and_gradients(unseen):
    h = example().lazy()
    factors = ALSFactors(
        np.empty(0),
        np.arange(1, 20),
        np.empty((0, 0)),
        np.random.default_rng(42).standard_normal((19, 8)).astype(np.float32),
    )
    segments, groups = prepare_day(h, -3, factors, True, unseen)
    assert groups["seen"]["item_id"].to_list() == [3]
    assert groups["unseen"]["item_id"].to_list() == [2]
    (segment,) = segments
    assert set(segment.item_ids[segment.targets[0]]) == ({2} if unseen else {2, 3})
    assert segment.tokens[0, :4, -4].tolist() == [1, 2, 3, 1]
    assert not segment.tokens[0, 4:].any()
    assert np.isclose(segment.tokens[0, 3, -2], np.log(2))
    model = ContactSASRec()
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    for _ in range(2):
        loss = train_catalog_epoch(model, segments, opt, np.random.default_rng(42))
        assert np.isfinite(loss)
    assert model.encoder.layers[0].linear1.weight.grad.norm() > 0
    predictions = pl.concat(retrieve_catalog_batches(model, segments))
    forbidden = {1, 4, 3} if unseen else {1, 4}
    assert set(predictions["item_id"]) == set(range(1, 21)) - forbidden


@pytest.mark.parametrize("mode", ["all", "unseen"])
def test_cli(tmp_path, monkeypatch, mode):
    example().write_parquet(tmp_path / "history.parquet")
    pl.DataFrame(
        {"item_id": range(1, 21), "microcat_id": [1] * 20, "region_id": [1] * 20}
    ).write_parquet(tmp_path / "catalog.parquet")
    pl.DataFrame(
        {
            "request_id": ["test"],
            "user_id": [99],
            "anchor_item_id": [1],
            "anchor_view_offset_us": [-HOUR_US],
        }
    ).write_parquet(tmp_path / "requests.parquet")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_contacts",
            "--mode",
            mode,
            "--data",
            str(tmp_path),
            "--output",
            str(tmp_path),
            "--epochs",
            "1",
            "--cache-dir",
            str(tmp_path / "cache"),
            "--batch-size",
            "7",
            "--prefetch",
            "--predict",
            "--train-metrics",
            "--pool",
            str(tmp_path),
        ],
    )
    main()
    assert len(list((tmp_path / "cache").rglob("*.fold"))) == 8
    first = (tmp_path / mode / "sasrec/metrics.jsonl").read_text()

    def fail(*args, **kwargs):
        raise AssertionError("Cache miss on second run")

    monkeypatch.setattr("scripts.train_contacts.prepare_day", fail)
    monkeypatch.setattr(sys, "argv", [v for v in sys.argv if v != "--predict"])
    main()
    assert first == (tmp_path / mode / "sasrec/metrics.jsonl").read_text()
    for name in ("two_tower", "sasrec"):
        folder = tmp_path / mode / name
        assert torch.load(folder / "best.pt", weights_only=True)["days"] == list(
            range(-8, -2)
        )
        assert pl.read_parquet(folder / "day_0.parquet")[
            "request_id"
        ].unique().to_list() == ["test"]
        assert pl.read_parquet(folder / "day_-1.parquet").height == (
            18 if mode == "all" else 17
        )


def test_sequence_basis_and_empty_history():
    torch.manual_seed(8)
    model = ContactSASRec().eval()
    x = torch.randn(2, 16)
    tokens = torch.zeros(2, 50, 12)
    tokens[0, :4, :8] = torch.randn(4, 8)
    tokens[0, :4, 8] = 1
    rotation, _ = torch.linalg.qr(torch.randn(8, 8))
    rotated = tokens.clone()
    rotated[:, :, :8] = tokens[:, :, :8] @ rotation
    xr = torch.cat([v @ rotation for v in x.chunk(2, dim=1)], 1)
    with torch.no_grad():
        torch.testing.assert_close(
            model.encode_sequence(x, tokens), model.encode_query(x)
        )
        model.readout.weight.normal_(std=0.1)
        original = model.encode_sequence(x, tokens)
        transformed = model.encode_sequence(xr, rotated)
        assert torch.isfinite(original).all()
        torch.testing.assert_close(
            original[:, :-1] @ rotation, transformed[:, :-1], atol=1e-5, rtol=1e-5
        )


@pytest.mark.parametrize("sas", [True, False])
def test_bf16_and_cached_features(tmp_path, sas):
    from recommender.candidates.neural.catalog_training import CatalogTwoTower, _batches
    from recommender.candidates.neural.contact_cache import load_fold, save_fold

    assert [len(x) for x in _batches(np.arange(9), 4, 10, 30)] == [3, 3, 3]
    assert [len(x) for x in _batches(np.arange(9), 4, 10, 100)] == [4, 4, 1]
    factors = ALSFactors(
        np.empty(0), np.arange(1, 20), np.empty((0, 0)), np.eye(19, dtype=np.float32)
    )
    original = prepare_day(example().lazy(), -3, factors, sas, False)
    path = tmp_path / "fold"
    save_fold(path, original)
    segments, groups = load_fold(path)
    assert groups["all"].equals(original[1]["all"])
    model = ContactSASRec() if sas else CatalogTwoTower()
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    loss = train_catalog_epoch(
        model, segments, opt, np.random.default_rng(42), bf16=True
    )
    assert np.isfinite(loss)
    assert model.repeat_bias[-1].weight.grad.norm() > 0
