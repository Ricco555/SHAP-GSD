"""Round-trip tests for the released inter-seed phi_F CSV (NF-UNSW-NB15-v3).

``explore/evaluation/data/seed_confirmation/phi_f_by_seed_unsw_nb15.csv.gz``
must let a reader rebuild the inter-seed Stability statistic and the seed-90
class ranking without the (untracked) run directories. Shape and header are
always checked; the comparisons against run directories and the evaluation
summary skip when those local artefacts are absent.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
CSV = REPO / "explore/evaluation/data/seed_confirmation/phi_f_by_seed_unsw_nb15.csv.gz"
MAPPING = REPO / "explore/evaluation/data/proxy_gt_feature_expectation_mapping.csv"
SUMMARY = REPO / "outputs/figures/evaluation/per_class_explanation_summary.csv"
META = ["run", "model_seed", "class_name", "edge_id", "true_label", "predicted_label"]
RUN_DIRS = {
    "seed90": "nf_unsw_nb15_v3",
    "seed91": "nf_unsw_nb15_v3_s2_seed91",
    "seed92": "nf_unsw_nb15_v3_s2_seed92",
    "seed93": "nf_unsw_nb15_v3_s2_seed93",
    "seed94": "nf_unsw_nb15_v3_s2_seed94",
    "seed90_featonly": "nf_unsw_nb15_v3_s2_seed90_featonly",
}
SEEDS = ["seed90", "seed91", "seed92", "seed93", "seed94"]
N_FLOWS = 1846


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    """The released CSV, parsed with round-trip float precision."""
    return pd.read_csv(CSV, float_precision="round_trip")


def _groups(df: pd.DataFrame) -> list[str]:
    return list(df.columns[len(META):])


def _interseed_std_by_class(df: pd.DataFrame) -> pd.DataFrame:
    """Per flow, per-group std (ddof=0) across seeds 90-94; mean/max over groups;
    averaged per class (the article's inter-seed Stability definition)."""
    groups = _groups(df)
    sub = df[df["run"].isin(SEEDS)]
    stacked = sub.sort_values(["run", "class_name", "edge_id"])
    arr = stacked[groups].to_numpy().reshape(len(SEEDS), -1, len(groups))
    keys = stacked[stacked["run"] == SEEDS[0]][["class_name", "edge_id"]].to_numpy()
    std = arr.std(axis=0, ddof=0)
    per_flow = pd.DataFrame({"class_name": keys[:, 0],
                             "mean_std": std.mean(axis=1), "max_std": std.max(axis=1)})
    return per_flow.groupby("class_name")[["mean_std", "max_std"]].mean()


def test_shape_and_header(frame: pd.DataFrame) -> None:
    """11,076 rows (6 runs x 1,846 flows), metadata columns, then 48 groups."""
    assert list(frame.columns[:len(META)]) == META
    groups = _groups(frame)
    assert len(groups) == 48 and len(set(groups)) == 48
    assert len(frame) == len(RUN_DIRS) * N_FLOWS
    assert frame.groupby("run").size().to_dict() == {r: N_FLOWS for r in RUN_DIRS}
    assert dict(frame.groupby("run")["model_seed"].first()) == {
        "seed90": 90, "seed91": 91, "seed92": 92, "seed93": 93, "seed94": 94,
        "seed90_featonly": 90,
    }
    sets = {r: set(map(tuple, g[["class_name", "edge_id"]].to_numpy()))
            for r, g in frame.groupby("run")}
    assert all(s == sets["seed90"] for s in sets.values())
    assert frame[groups].notna().all().all()
    mapping = pd.read_csv(MAPPING)
    unsw_groups = set(mapping.loc[mapping["dataset"] == "NF-UNSW-NB15-v3", "feature_group"])
    assert unsw_groups
    assert unsw_groups <= set(groups)


def test_values_and_interseed_std_match_run_dirs(frame: pd.DataFrame) -> None:
    """Every value equals the run's JSON exactly; inter-seed std rebuilds to 1e-9."""
    runs_root = REPO / "runs"
    if not all((runs_root / d / "outputs" / "explanations").is_dir() for d in RUN_DIRS.values()):
        pytest.skip("seed run directories not present in this checkout")
    groups = _groups(frame)
    indexed = frame.set_index(["run", "class_name", "edge_id"])
    rows = []
    for run, dirname in RUN_DIRS.items():
        for f in sorted((runs_root / dirname / "outputs" / "explanations").glob("*/*.json")):
            d = json.loads(f.read_text())
            assert d["feature_group_names"] == groups, f
            got = indexed.loc[(run, f.parent.name, int(d["edge_id"])), groups].to_numpy()
            assert np.array_equal(got, np.asarray(d["feature_group_shap"], dtype=float)), f
            rows.append([run, f.parent.name, int(d["edge_id"])] + list(d["feature_group_shap"]))
    from_json = pd.DataFrame(rows, columns=["run", "class_name", "edge_id"] + groups)
    for col in META[1:]:
        if col not in from_json:
            from_json[col] = 0
    expected = _interseed_std_by_class(from_json[META + groups])
    got = _interseed_std_by_class(frame)
    pd.testing.assert_frame_equal(got, expected, atol=1e-9, rtol=0)


def test_seed90_ranking_matches_evaluation_summary(frame: pd.DataFrame) -> None:
    """Seed-90 class-mean |phi_F| ranking/magnitudes equal eval05's UNSW rows."""
    if not SUMMARY.is_file():
        pytest.skip("outputs/figures/evaluation/per_class_explanation_summary.csv not present")
    summary = pd.read_csv(SUMMARY)
    summary = summary[(summary["dataset"] == "unsw_nb15") & (summary["n_flows_aggregated"] > 0)]
    groups = _groups(frame)
    seed90 = frame[frame["run"] == "seed90"]
    for _, row in summary.iterrows():
        means = seed90.loc[seed90["class_name"] == row["class_name"], groups].abs().mean()
        ranking = str(row["full_feature_ranking"]).split("|")
        magnitudes = [float(v) for v in str(row["full_feature_mean_magnitudes"]).split("|")]
        assert np.allclose(means[ranking].to_numpy(), magnitudes, rtol=0, atol=1e-6), row["class_name"]
        order = list(means.sort_values(ascending=False, kind="stable").index)
        top = [g for g, m in zip(ranking, magnitudes) if m > 1e-6]
        assert order[:len(top)] == top, row["class_name"]
