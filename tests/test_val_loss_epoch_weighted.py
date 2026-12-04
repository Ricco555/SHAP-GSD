"""Tests for the epoch-weighted validation loss (specs 77/78).

Regression target: ``Trainer._evaluate`` averaged per-batch
``CrossEntropyLoss(weight=w)`` means, which is NaN for any batch whose labels
all have zero class weight (0/0) and poisons the epoch mean.  The loss is now
``sum(w[y]*l)/sum(w[y])`` over the whole split.
"""
from __future__ import annotations

import json
import logging
import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from src.model.trainer import (  # noqa: E402
    Trainer,
    _epoch_weighted_loss,
    _weighted_ce_sums,
)


def _epoch(logits, labels, weight, bs: int) -> float:
    """Accumulate per-batch sums over bs-sized slices, return epoch loss."""
    num = den = 0.0
    for i in range(0, labels.shape[0], bs):
        n, d = _weighted_ce_sums(logits[i:i + bs], labels[i:i + bs], weight)
        num += n
        den += d
    return _epoch_weighted_loss(num, den)


def _data(n: int = 257, c: int = 6, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(n, c, generator=g)
    labels = torch.randint(0, c, (n,), generator=g)
    w = torch.rand(c, generator=g) + 0.1
    return logits, labels, w


def test_epoch_loss_equals_global_weighted_cross_entropy() -> None:
    logits, labels, w = _data()
    ref = F.cross_entropy(logits.double(), labels, weight=w.double()).item()
    vals = [_epoch(logits, labels, w, bs) for bs in (1, 7, 64, 257)]
    for v in vals:
        assert v == pytest.approx(ref, rel=1e-5)
    for v in vals[1:]:
        assert v == pytest.approx(vals[0], rel=1e-9)


def test_zero_weight_only_batch_is_finite_and_ignored() -> None:
    n, c, bs = 64, 6, 8
    g = torch.Generator().manual_seed(1)
    logits = torch.randn(n, c, generator=g)
    labels = torch.randint(0, 4, (n,), generator=g)
    labels[:bs] = torch.randint(4, 6, (bs,), generator=g)  # whole first batch
    w = torch.tensor([1.0, 2.0, 0.5, 1.5, 0.0, 0.0])

    # Documents the bug: old per-batch mean is NaN on the all-zero-weight batch.
    old = nn.CrossEntropyLoss(weight=w)(logits[:bs], labels[:bs])
    assert torch.isnan(old)

    got = _epoch(logits, labels, w, bs)
    assert math.isfinite(got)
    keep = labels < 4
    only_nonzero = F.cross_entropy(
        logits[keep].double(), labels[keep], weight=w.double()
    ).item()
    assert got == pytest.approx(only_nonzero, rel=1e-6)
    assert got == pytest.approx(_epoch(logits, labels, w, n), rel=1e-9)


def test_all_zero_weight_val_split_returns_nan_and_warns(caplog) -> None:
    n, c = 32, 6
    g = torch.Generator().manual_seed(2)
    logits = torch.randn(n, c, generator=g)
    labels = torch.randint(4, 6, (n,), generator=g)
    w = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0, 0.0])
    num = den = 0.0
    for i in range(0, n, 8):
        a, b = _weighted_ce_sums(logits[i:i + 8], labels[i:i + 8], w)
        num += a
        den += b
    with caplog.at_level(logging.WARNING, logger="src.model.trainer"):
        res = _epoch_weighted_loss(num, den)
    assert math.isnan(res)
    hits = [r for r in caplog.records if "zero total class weight" in r.getMessage()]
    assert len(hits) == 1


def test_weight_none_equals_plain_mean_cross_entropy() -> None:
    logits, labels, _ = _data(seed=3)
    ref = F.cross_entropy(logits.double(), labels).item()
    for bs in (1, 10, 100, 257):
        assert _epoch(logits, labels, None, bs) == pytest.approx(ref, rel=1e-5)


def test_evaluate_with_no_batches_returns_nan_without_raising(monkeypatch) -> None:
    class _DummyGraph:
        def num_edges(self) -> int:
            return 4

    cfg = {
        "model": {
            "batch_size": 2, "max_epochs": 1, "patience": 1,
            "fanouts": [2], "learning_rate": 0.001,
        },
        "compute": {"num_workers": 0, "pin_memory": False},
    }
    trainer = Trainer(
        model=nn.Linear(2, 2), g_train=_DummyGraph(), g_val=_DummyGraph(),
        fs_train=None, fs_val=None, nsm=None, cfg=cfg,
        device=torch.device("cpu"),
    )
    monkeypatch.setattr(trainer, "_index_batches", lambda eids: iter(()))
    val_loss, y_true, y_pred = trainer._evaluate(
        nn.CrossEntropyLoss(weight=torch.ones(2))
    )
    assert math.isnan(val_loss)
    assert len(y_true) == 0 and len(y_pred) == 0


def test_evaluate_loop_with_zero_weight_batch_is_epoch_weighted(monkeypatch) -> None:
    """Drive the real ``_evaluate`` batch loop with stubbed graph/sampler/
    feature store: the first val batch holds only a zero-weight class.
    The old mean-of-batch-means code returned NaN here."""
    import dgl

    import src.model.trainer as trainer_mod

    n, c, bs = 16, 3, 4
    g = torch.Generator().manual_seed(5)
    logits_all = torch.randn(n, c, generator=g)
    labels_all = torch.randint(0, 2, (n,), generator=g)
    labels_all[:bs] = 2                                  # zero-weight batch
    w = torch.tensor([1.0, 2.0, 0.0])

    class _Graph:
        edata = {
            "timestamp": torch.arange(n, dtype=torch.float32),
            dgl.EID: torch.arange(n, dtype=torch.int64),
        }

        def num_edges(self) -> int:
            return n

    class _Block:
        def __init__(self, seeds: torch.Tensor) -> None:
            self.dstdata = {dgl.NID: seeds}

        def to(self, device):
            return self

    class _Sampler:
        def sample_blocks(self, graph, batch_local):
            return batch_local.clone(), batch_local, [_Block(batch_local)]

    class _NSM:
        def get_batch_states(self, nodes, ts):
            return np.zeros((len(nodes), 1), dtype=np.float32)

    class _FS:
        def get_batch(self, eids):
            return logits_all[torch.from_numpy(eids)].numpy()

        def get_labels_batch(self, eids):
            return labels_all[torch.from_numpy(eids)].numpy()

    class _Model(nn.Module):
        def forward(self, blocks, node_feats, edge_feats, src_pos, dst_pos):
            return edge_feats                            # logits = stored rows

    cfg = {
        "model": {
            "batch_size": bs, "max_epochs": 1, "patience": 1,
            "fanouts": [2], "learning_rate": 0.001,
        },
        "compute": {"num_workers": 0, "pin_memory": False},
    }
    trainer = Trainer(
        model=nn.Linear(2, 2), g_train=_Graph(), g_val=_Graph(),
        fs_train=None, fs_val=_FS(), nsm=_NSM(), cfg=cfg,
        device=torch.device("cpu"),
    )
    trainer.model = _Model()
    trainer.sampler = _Sampler()
    monkeypatch.setattr(
        trainer_mod, "build_src_dst_pos",
        lambda graph, seeds, nodes: (torch.zeros(len(seeds)), torch.zeros(len(seeds))),
    )

    val_loss, y_true, y_pred = trainer._evaluate(nn.CrossEntropyLoss(weight=w))

    ref = F.cross_entropy(logits_all.double(), labels_all, weight=w.double()).item()
    assert math.isfinite(val_loss)
    assert val_loss == pytest.approx(ref, rel=1e-6)
    np.testing.assert_array_equal(y_true, labels_all.numpy())
    np.testing.assert_array_equal(y_pred, logits_all.argmax(dim=1).numpy())


def test_nan_val_loss_round_trips_through_curves_json(tmp_path) -> None:
    p = tmp_path / "training_curves.json"
    with open(p, "w") as f:
        json.dump({"val_loss": [float("nan"), 0.5]}, f, indent=2)
    with open(p) as f:
        back = json.load(f)
    assert np.isnan(back["val_loss"][0])
    assert back["val_loss"][1] == 0.5
