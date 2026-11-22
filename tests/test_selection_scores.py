"""Tests for the model-selection score (``compute_selection_scores``).

Regression target: the per-class F1 list used to come from an unpinned
``f1_score(average=None)``, which covers only the classes observed in the
validation labels/predictions, and was then indexed by GLOBAL class id. On
splits missing classes this read the wrong classes' F1 (ToN-IoT-shaped) or
none at all, scoring the minority term 0 every epoch (BoT-IoT-shaped).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.model.trainer import compute_selection_scores

REPO = Path(__file__).resolve().parents[1]


def test_per_class_is_indexed_by_global_class_id() -> None:
    """per_class_f1 has length K and position i is class i, absent classes 0."""
    # K=5; classes 1 and 3 absent from validation.
    y_true = np.array([0, 0, 2, 2, 4, 4])
    y_pred = np.array([0, 0, 2, 0, 4, 4])
    s = compute_selection_scores(y_true, y_pred, 5, [4], 0.5)
    assert len(s["per_class_f1"]) == 5
    assert s["per_class_f1"][1] == 0.0 and s["per_class_f1"][3] == 0.0
    assert s["per_class_f1"][4] == pytest.approx(1.0)
    assert s["labels_present"] == [0, 2, 4]


def test_bot_shaped_no_minority_class_in_validation_falls_back_to_macro() -> None:
    """Only minority class absent from val: composite == macro, not 0.5*macro."""
    # K=5 (Benign, DDoS, DoS, Recon, Theft); minority = Theft (4); val has 0, 1.
    y_true = np.array([0] * 6 + [1] * 4)
    y_pred = np.array([0] * 5 + [1] + [1] * 4)
    s = compute_selection_scores(y_true, y_pred, 5, [4], 0.5)
    assert s["minority_present"] == []
    assert s["minority_macro_f1"] == pytest.approx(s["macro_f1"])
    assert s["composite_f1"] == pytest.approx(s["macro_f1"])
    assert s["composite_f1"] > 0.5  # the old bug capped this at 0.5*macro


def test_ton_shaped_partial_minority_uses_the_right_classes() -> None:
    """Minority term averages exactly the present minority classes' own F1."""
    # K=10; val has classes 0, 2, 6, 9; minority = {1, 5, 6, 7, 9}.
    y_true = np.array([0, 0, 0, 2, 2, 2, 6, 6, 9, 9])
    y_pred = np.array([0, 0, 0, 2, 2, 2, 6, 0, 0, 0])
    s = compute_selection_scores(y_true, y_pred, 10, [1, 5, 6, 7, 9], 0.5)
    assert s["minority_present"] == [6, 9]
    f1_6 = 2 * 1 / (2 * 1 + 0 + 1)  # tp=1, fp=0, fn=1
    f1_9 = 0.0
    assert s["minority_macro_f1"] == pytest.approx((f1_6 + f1_9) / 2)
    # Macro over present classes only (4 of 10), not over all 10.
    present_f1 = [s["per_class_f1"][i] for i in (0, 2, 6, 9)]
    assert s["macro_f1"] == pytest.approx(np.mean(present_f1))


def test_spurious_prediction_of_absent_class_does_not_enter_macro() -> None:
    """Macro is over y_true's classes, matching src/model/evaluator.py."""
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 3, 1, 1])  # class 3 has no validation support
    s = compute_selection_scores(y_true, y_pred, 4, [], 0.5)
    f1_0 = 2 * 1 / (2 * 1 + 0 + 1)
    assert s["macro_f1"] == pytest.approx((f1_0 + 1.0) / 2)
    assert s["composite_f1"] == pytest.approx(s["macro_f1"])  # no minority configured


def test_all_classes_present_matches_legacy_formula() -> None:
    """With every class in validation, scores equal the pre-fix computation."""
    from sklearn.metrics import f1_score

    rng = np.random.default_rng(0)
    y_true = np.concatenate([np.arange(6), rng.integers(0, 6, 200)])
    y_pred = rng.integers(0, 6, y_true.size)
    minority = [2, 5]
    s = compute_selection_scores(y_true, y_pred, 6, minority, 0.5)
    legacy_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
    legacy_pc = f1_score(y_true, y_pred, average=None, zero_division=0)
    legacy_min = np.mean([legacy_pc[i] for i in minority])
    assert s["macro_f1"] == pytest.approx(legacy_macro)
    assert s["minority_macro_f1"] == pytest.approx(legacy_min)
    assert s["composite_f1"] == pytest.approx(0.5 * legacy_macro + 0.5 * legacy_min)


def test_unsw_stored_curves_replay_unchanged() -> None:
    """The published UNSW run saw all 10 classes every epoch, so its selection
    is unaffected: replaying the fixed minority/composite rule over the stored
    per-class vectors reproduces the stored composite curve and best epoch."""
    run = REPO / "runs" / "nf_unsw_nb15_v3" / "artifacts"
    curves_path = run / "training_curves.json"
    labels_path = REPO / "runs" / "nf_unsw_nb15_v3" / "feature_store" / "train" / "labels.npy"
    if not (curves_path.is_file() and labels_path.is_file()):
        pytest.skip("UNSW production run artifacts not present in this checkout")
    curves = json.loads(curves_path.read_text())
    num_classes = len(json.loads((run / "label_map.json").read_text()))
    counts = np.bincount(np.load(labels_path, mmap_mode="r"), minlength=num_classes)
    minority = [i for i, n in enumerate(counts) if n < 5000]
    replay = []
    for macro, per_class in zip(curves["val_macro_f1"], curves["val_per_class_f1"]):
        assert len(per_class) == num_classes  # all classes observed every epoch
        replay.append(0.5 * macro + 0.5 * float(np.mean([per_class[i] for i in minority])))
    assert replay == pytest.approx(curves["val_composite_f1"], abs=1e-12)
    assert int(np.argmax(replay)) + 1 == curves["best_epoch"]
