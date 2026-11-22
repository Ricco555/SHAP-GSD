"""Tests for scripts/06f_explain_feature_only.py (phi_F-only Phase 6 wrapper).

The unit tests need no run data. The last test reproduces the stratified flow
sample of the configured run without any model and compares it to that run's
on-disk Phase 6 explanations. It is skipped when those artifacts are absent.
"""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from tests._paths import REPO_ROOT, resolve_cfg
from src.explainer.shap_gsd import ExplanationResult


def _load_wrapper():
    spec = importlib.util.spec_from_file_location(
        "explain_feature_only", REPO_ROOT / "scripts" / "06f_explain_feature_only.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


W = _load_wrapper()


def _full_result() -> ExplanationResult:
    """A result with every granularity filled, as Phase 6 would produce."""
    return ExplanationResult(
        edge_id=7, true_label=1, predicted_label=2,
        predicted_proba=np.array([0.1, 0.3, 0.6]),
        feature_group_names=["A", "B"], feature_group_shap=np.array([0.5, -0.25]),
        neighbor_edge_ids=[3], neighbor_timestamps=[1.0], neighbor_shap=np.array([0.1]),
        node_ids=[4], node_shap=np.array([0.2]),
        src_novelty_shap=0.3, dst_novelty_shap=0.4,
        subgraph_edge_ids=[3], subgraph_shap_weights=[0.1],
        n_degenerate_novelty_players=1, n_dummy_novelty_players=1,
        n_degenerate_feature_players=1, degenerate_feature_groups=["B"],
        f_baseline_feature=1.0, f_logit_feature=1.25,
        f_baseline_temporal=2.0, f_logit_temporal=2.5,
        f_baseline_node=3.0, f_logit_node=3.5,
        runtime_feature_s=0.5, runtime_temporal_s=0.1, runtime_node_s=0.2, runtime_s=0.8,
    )


def test_dict_has_phase6_keys_and_feature_fields() -> None:
    """Same key set as Phase 6; phi_F fields unchanged; phi_T/phi_N emptied."""
    result = _full_result()
    phase6 = W._PHASE6._result_to_dict(result)
    d = W.feature_only_result_to_dict(result)

    assert set(d) == set(phase6)
    for k in ("edge_id", "true_label", "predicted_label", "predicted_proba",
              "feature_group_names", "feature_group_shap",
              "n_degenerate_feature_players", "degenerate_feature_groups",
              "f_baseline_feature", "f_logit_feature", "runtime_feature_s", "runtime_s"):
        assert d[k] == phase6[k], k
    for k in W.EMPTY_LIST_FIELDS:
        assert d[k] == [], k
    for k in W.NULL_SCALAR_FIELDS:
        assert d[k] is None, k
    # Every Phase 6 key is either a phi_F/identity field or explicitly emptied.
    emptied = set(W.EMPTY_LIST_FIELDS) | set(W.NULL_SCALAR_FIELDS)
    assert emptied < set(phase6)
    json.dumps(d)  # serializable


def test_explain_batch_records_failures_instead_of_dropping() -> None:
    """A failing flow is recorded in .failures; the others still return."""
    ex = object.__new__(W.FeatureOnlySHAPGSDExplainer)

    def fake_explain_edge(leid: int) -> ExplanationResult:
        if leid == 5:
            raise RuntimeError("boom")
        r = _full_result()
        r.edge_id = leid
        return r

    ex.explain_edge = fake_explain_edge
    out = ex.explain_batch([4, 5, 6])
    assert [r.edge_id for r in out] == [4, 6]
    assert len(ex.failures) == 1 and ex.failures[0][0] == 5
    assert "boom" in ex.failures[0][1]


def test_compare_to_reference(tmp_path: Path) -> None:
    """Per-class set equality, with missing/extra ids and one-sided classes."""
    for cls, ids in {"A": [1, 2], "B": [3]}.items():
        (tmp_path / cls).mkdir()
        for i in ids:
            (tmp_path / cls / f"{i}.json").write_text("{}")
    (tmp_path / "summary.csv").write_text("")  # non-class files are ignored

    cmp = W.compare_to_reference({"A": {1, 2}, "B": {3, 9}, "C": {4}}, tmp_path)
    assert cmp["A"]["match"] is True
    assert cmp["B"]["match"] is False and cmp["B"]["extra"] == [9]
    assert cmp["C"]["match"] is False and cmp["C"]["n_reference"] == 0
    assert set(cmp) == {"A", "B", "C"}

    cmp2 = W.compare_to_reference({"A": {1}}, tmp_path)
    assert cmp2["A"]["missing"] == [2]
    assert cmp2["B"]["match"] is False and cmp2["B"]["n_explained"] == 0


def test_stratified_sample_matches_run_on_disk() -> None:
    """Model-free: the inherited explain_stratified sample equals the on-disk set.

    The flow sample depends only on ground-truth labels and coalition_seed,
    never on the model, so a stubbed explain_edge reproduces it exactly.
    """
    cfg = resolve_cfg()
    graph_dir = REPO_ROOT / cfg["graph"]["dir"]
    fs_dir = REPO_ROOT / cfg["output"]["feature_store_dir"] / "test"
    expl_dir = REPO_ROOT / cfg["output"]["outputs_dir"] / "explanations"
    label_map_path = REPO_ROOT / cfg["output"]["artifacts_dir"] / "label_map.json"
    if not ((graph_dir / "test.bin").exists() and fs_dir.exists()
            and expl_dir.is_dir() and label_map_path.exists()):
        pytest.skip("test graph / feature store / Phase 6 explanations not found")

    import dgl
    from src.data.feature_store import FeatureStore

    label_map = json.loads(label_map_path.read_text())
    int_to_name = {v: k for k, v in label_map.items()}

    ex = object.__new__(W.FeatureOnlySHAPGSDExplainer)
    ex._dgl = dgl
    ex.g_split = dgl.load_graphs(str(graph_dir / "test.bin"))[0][0]
    ex.fs = FeatureStore(fs_dir)
    ex.num_classes = len(label_map)
    geids = ex.g_split.edata[dgl.EID].numpy()

    def stub(leid: int) -> ExplanationResult:
        r = _full_result()
        r.edge_id = int(geids[leid])
        return r

    ex.explain_edge = stub
    strat = ex.explain_stratified(
        n_per_class=200,
        rng_seed=cfg.get("reproducibility", {}).get("coalition_seed", 123),
    )
    explained = {int_to_name[c]: {r.edge_id for r in rs} for c, rs in strat.items() if rs}
    cmp = W.compare_to_reference(explained, expl_dir)
    assert all(v["match"] for v in cmp.values()), {
        k: (v["n_explained"], v["n_reference"]) for k, v in cmp.items() if not v["match"]
    }
