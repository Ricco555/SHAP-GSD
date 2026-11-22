"""
Phase 6, feature-group granularity only (phi_F).

A thin wrapper around the Phase 6 explainer for re-explaining an existing
run's stratified flow sample under a different checkpoint, for example a model
trained with another ``reproducibility.model_seed``. It computes only phi_F.

What it keeps from ``scripts/06_explain.py``:
  - flow selection: ``SHAPGSDExplainer.explain_stratified``, seeded by
    ``reproducibility.coalition_seed``. Flows are drawn by ground-truth test
    label, so the sample does not depend on the model;
  - the per-flow forward pass that sets ``predicted_label`` and
    ``predicted_proba``;
  - ``FeatureGroupSHAP.explain``, with ``explainer.feature_nsamples``;
  - the cached class-conditional background, ``artifacts/background_*.npy``.
    The background is never recomputed here; a missing cache is an error;
  - KernelSHAP's coalition draws come from numpy's global RNG, which is never
    seeded, exactly as in ``scripts/06_explain.py``.

What differs from ``scripts/06_explain.py``:
  - phi_T and phi_N are not computed. Each per-flow JSON has the same keys as
    the Phase 6 output, but the temporal and node fields are empty:
    - list fields are ``[]``;
    - scalar fields are ``null``;
    - ``runtime_s`` covers sampling, the forward pass and phi_F only.

Outputs (under the run's ``outputs_dir``):
  outputs/explanations/<class_name>/<global_eid>.json
  outputs/explanations/summary.csv
  outputs/metrics/feature_only_run.json   (settings, checkpoint sha256,
                                           failures, edge-id check, runtimes)

With ``--reference-dir`` (an existing run's ``outputs/explanations``), each
class's explained edge-id set must equal the reference set exactly. Any flow
that failed to explain also fails the run (exit status 1), since
``explain_batch`` would otherwise drop it silently.

Usage:
  python scripts/06f_explain_feature_only.py --config <experiment.yaml> \
      --reference-dir runs/nf_unsw_nb15_v3/outputs/explanations
"""

import argparse
import csv
import hashlib
import importlib.util
import json
import logging
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import dgl

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.utils.config import load_config  # noqa: E402
from src.data.feature_store import FeatureStore  # noqa: E402
from src.model.node_state import NodeStateManager  # noqa: E402
from src.explainer.background import BackgroundDistributions  # noqa: E402
from src.explainer.shap_gsd import SHAPGSDExplainer, ExplanationResult  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logging.getLogger("shap").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)


def _load_phase6_module():
    """Import ``scripts/06_explain.py`` (its filename is not a valid identifier)."""
    spec = importlib.util.spec_from_file_location(
        "phase6_explain", ROOT / "scripts" / "06_explain.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_PHASE6 = _load_phase6_module()

# Phase-6 JSON fields that belong to phi_T / phi_N. They keep their keys but
# carry no values in a feature-only run.
EMPTY_LIST_FIELDS: tuple[str, ...] = (
    "neighbor_edge_ids", "neighbor_timestamps", "neighbor_shap",
    "node_ids", "node_shap", "subgraph_edge_ids", "subgraph_shap_weights",
)
NULL_SCALAR_FIELDS: tuple[str, ...] = (
    "src_novelty_shap", "dst_novelty_shap",
    "n_degenerate_novelty_players", "n_dummy_novelty_players",
    "f_baseline_temporal", "f_logit_temporal",
    "f_baseline_node", "f_logit_node",
    "runtime_temporal_s", "runtime_node_s",
)


def feature_only_result_to_dict(result: ExplanationResult) -> dict:
    """Serialize a feature-only result in the Phase 6 JSON format.

    Uses the Phase 6 serializer, so the key set and the phi_F fields are
    identical to ``scripts/06_explain.py``'s output. The phi_T / phi_N fields
    are then emptied: lists become ``[]``, scalars become ``None``.
    """
    d = _PHASE6._result_to_dict(result)
    for k in EMPTY_LIST_FIELDS:
        d[k] = []
    for k in NULL_SCALAR_FIELDS:
        d[k] = None
    return d


class FeatureOnlySHAPGSDExplainer(SHAPGSDExplainer):
    """SHAP-GSD explainer that computes only feature-group SHAP (phi_F).

    Flow selection (``explain_stratified``) is inherited unchanged.
    ``explain_batch`` is overridden only to record failed flows instead of
    dropping them silently.
    """

    failures: list[tuple[int, str]]

    def explain_edge(self, local_eid: int) -> ExplanationResult:
        """Explain one edge with phi_F only; same steps as the parent up to phi_F.

        Args:
            local_eid: local edge ID (0-indexed in g_split).

        Returns:
            ExplanationResult with the phi_F fields filled and the phi_T /
            phi_N fields left empty.
        """
        _t0 = time.time()
        dgl_ = self._dgl
        seed_eid_t = torch.tensor([local_eid], dtype=torch.long)

        input_nodes, _seed_eids, blocks = self.sampler.sample_blocks(
            self.g_split, seed_eid_t
        )
        blocks = [b.to(self.device) for b in blocks]
        input_nodes = input_nodes.to(self.device)

        global_eid = int(self.g_split.edata[dgl_.EID][local_eid])
        target_ts = float(self.g_split.edata["timestamp"][local_eid])

        x_e = self.fs[global_eid].copy()
        true_label = int(self.fs.labels[self.fs._pos_of(global_eid)])

        input_node_ids = input_nodes.cpu().numpy()
        base_node_feats = np.stack([
            self.nsm.get_state_at_time(int(nid), target_ts)
            for nid in input_node_ids
        ])
        node_feats_t = torch.tensor(
            base_node_feats, dtype=torch.float32, device=self.device
        )
        x_e_t = torch.tensor(x_e, dtype=torch.float32, device=self.device).unsqueeze(0)

        from src.model.sage_model import build_src_dst_pos
        seed_nodes_final = blocks[-1].dstdata[dgl_.NID]
        src_pos, dst_pos = build_src_dst_pos(
            self.g_split, seed_eid_t, seed_nodes_final
        )
        src_pos = src_pos.to(self.device)
        dst_pos = dst_pos.to(self.device)

        with torch.no_grad():
            logits = self.model(blocks, node_feats_t, x_e_t, src_pos, dst_pos)
            proba = torch.softmax(logits, dim=1).cpu().numpy()[0]
        predicted_label = int(np.argmax(proba))

        _t_feat = time.time()
        feat_phi_dict, f_baseline_feat, f_logit_feat, degenerate_feature_groups = (
            self.feat_shap.explain(
                true_class=true_label,
                model=self.model,
                blocks=blocks,
                node_feats=node_feats_t,
                x_e=x_e,
                src_pos=src_pos,
                dst_pos=dst_pos,
                nsamples=self._feat_nsamples,
            )
        )
        runtime_feature_s = time.time() - _t_feat
        group_names = list(feat_phi_dict.keys())
        feat_phi_arr = np.array([feat_phi_dict[n] for n in group_names])

        total_s = time.time() - _t0
        return ExplanationResult(
            edge_id=global_eid,
            true_label=true_label,
            predicted_label=predicted_label,
            predicted_proba=proba,
            feature_group_names=group_names,
            feature_group_shap=feat_phi_arr,
            neighbor_edge_ids=[],
            neighbor_timestamps=[],
            neighbor_shap=np.array([]),
            node_ids=[],
            node_shap=np.array([]),
            src_novelty_shap=0.0,
            dst_novelty_shap=0.0,
            subgraph_edge_ids=[],
            subgraph_shap_weights=[],
            degenerate_feature_groups=degenerate_feature_groups,
            n_degenerate_feature_players=len(degenerate_feature_groups),
            f_baseline_feature=f_baseline_feat,
            f_logit_feature=f_logit_feat,
            runtime_feature_s=round(runtime_feature_s, 4),
            runtime_s=round(total_s, 4),
        )

    def explain_batch(self, local_eids: list[int]) -> list[ExplanationResult]:
        """Explain edges in order; record (local_eid, error) for any failure.

        Args:
            local_eids: local edge IDs in g_split.

        Returns:
            list of ExplanationResult for the edges that succeeded.
        """
        if not hasattr(self, "failures"):
            self.failures = []
        results = []
        for i, leid in enumerate(local_eids):
            logger.info(f"Explaining edge {i+1}/{len(local_eids)} (local_eid={leid})")
            try:
                results.append(self.explain_edge(leid))
            except Exception as exc:  # recorded, then reported as a run failure
                logger.exception(f"Failed to explain local_eid={leid}")
                self.failures.append((int(leid), repr(exc)))
        return results


def compare_to_reference(
    explained: dict[str, set[int]], reference_dir: Path
) -> dict[str, dict]:
    """Compare per-class explained edge-id sets against a reference run.

    Args:
        explained:     class name -> set of explained global edge ids.
        reference_dir: a run's ``outputs/explanations`` directory, with one
                       ``<class>/<edge_id>.json`` file per explained flow.

    Returns:
        class name -> {"n_explained", "n_reference", "match", "missing",
        "extra"}. Covers every class present on either side.
    """
    ref_classes = {p.name for p in reference_dir.iterdir() if p.is_dir()}
    out: dict[str, dict] = {}
    for name in sorted(ref_classes | set(explained)):
        ref = {int(p.stem) for p in (reference_dir / name).glob("*.json")} \
            if name in ref_classes else set()
        got = explained.get(name, set())
        out[name] = {
            "n_explained": len(got),
            "n_reference": len(ref),
            "match": got == ref,
            "missing": sorted(ref - got),
            "extra": sorted(got - ref),
        }
    return out


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_head() -> Optional[str]:
    try:
        return subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _stats(arr: np.ndarray) -> dict:
    return {
        "mean_s": round(float(arr.mean()), 4),
        "std_s": round(float(arr.std()), 4),
        "median_s": round(float(np.median(arr)), 4),
        "p95_s": round(float(np.percentile(arr, 95)), 4),
        "sum_s": round(float(arr.sum()), 1),
    }


def main() -> None:
    """Run phi_F-only stratified explanations for one run directory."""
    parser = argparse.ArgumentParser(
        description="SHAP-GSD Phase 6, feature-group SHAP only"
    )
    parser.add_argument("--config", required=True,
                        help="Experiment YAML (merged with default.yaml next to it)")
    parser.add_argument("--n-per-class", type=int, default=200,
                        help="Test edges to explain per class (default 200)")
    parser.add_argument("--reference-dir", default=None,
                        help="An existing run's outputs/explanations directory; "
                             "explained edge-id sets must match it per class")
    args = parser.parse_args()

    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    cfg = load_config(args.config)
    logger.info("=== Phase 6 (feature-group SHAP only) ===")

    artifacts_dir = Path(cfg["output"]["artifacts_dir"])
    fs_test_dir = Path(cfg["output"]["feature_store_dir"]) / "test"
    graphs_dir = Path(cfg["graph"]["dir"])
    nsm_dir = Path(cfg["graph"]["node_state_dir"])
    output_dir = Path(cfg["output"]["outputs_dir"]) / "explanations"
    metrics_dir = Path(cfg["output"]["outputs_dir"]) / "metrics"

    reference_dir = Path(args.reference_dir) if args.reference_dir else None
    if reference_dir is not None:
        if not reference_dir.is_dir():
            raise SystemExit(f"--reference-dir not found: {reference_dir}")
        if reference_dir.resolve() == output_dir.resolve():
            raise SystemExit("--reference-dir must differ from this run's output dir")

    bg_features_path = artifacts_dir / "background_features.npy"
    if not bg_features_path.exists():
        raise SystemExit(
            f"cached background not found at {bg_features_path}; this wrapper "
            "never recomputes it"
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        cfg.get("compute", {}).get("device", "cuda")
        if torch.cuda.is_available() else "cpu"
    )
    logger.info(f"Device: {device}")

    g_test, _ = dgl.load_graphs(str(graphs_dir / "test.bin"))
    g_test = g_test[0]
    fs_test = FeatureStore(fs_test_dir)
    nsm = NodeStateManager.load(
        nsm_dir,
        expected_novelty_mode=cfg["model"].get("novelty_mode", "recent_window"),
    )
    background = BackgroundDistributions.load(artifacts_dir)

    with open(artifacts_dir / "label_map.json") as f:
        label_map = json.load(f)
    cfg["model"]["num_classes"] = len(label_map)
    int_to_name = {v: k for k, v in label_map.items()}

    model = _PHASE6._load_model(cfg, device)
    with open(cfg["output"]["feature_groups_path"]) as f:
        feature_groups = json.load(f)

    explainer = FeatureOnlySHAPGSDExplainer(
        model=model, g_split=g_test, fs=fs_test, nsm=nsm,
        background=background, feature_groups=feature_groups,
        cfg=cfg, device=device,
    )
    explainer.failures = []

    coalition_seed = cfg.get("reproducibility", {}).get("coalition_seed", 123)
    logger.info(
        f"explain_stratified(n_per_class={args.n_per_class}, "
        f"rng_seed={coalition_seed}), feature_nsamples={explainer._feat_nsamples}"
    )
    stratified = explainer.explain_stratified(
        n_per_class=args.n_per_class, rng_seed=coalition_seed
    )

    summary_rows: list[dict] = []
    explained: dict[str, set[int]] = {}
    for c, results in stratified.items():
        class_name = int_to_name.get(c, str(c))
        if not results:
            continue
        class_dir = output_dir / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        explained[class_name] = set()
        for result in results:
            with open(class_dir / f"{result.edge_id}.json", "w") as f:
                json.dump(feature_only_result_to_dict(result), f)
            explained[class_name].add(result.edge_id)
            top = int(np.abs(result.feature_group_shap).argmax()) \
                if len(result.feature_group_shap) > 0 else -1
            summary_rows.append({
                "edge_id": result.edge_id,
                "class_name": class_name,
                "true_label": result.true_label,
                "predicted_label": result.predicted_label,
                "correct": result.true_label == result.predicted_label,
                "top_feature_group": result.feature_group_names[top] if top >= 0 else "",
                "top_feature_shap": float(result.feature_group_shap[top]) if top >= 0 else 0.0,
                "sum_feature_shap": float(result.feature_group_shap.sum()),
                "n_degenerate_feature_players": result.n_degenerate_feature_players,
                # Phase 6 summary columns for phi_T / phi_N, left empty
                "n_neighbors": None,
                "top_neighbor_shap": None,
                "src_novelty_shap": None,
                "dst_novelty_shap": None,
                "subgraph_size": None,
            })

    if summary_rows:
        with open(output_dir / "summary.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)

    comparison = compare_to_reference(explained, reference_dir) if reference_dir else None
    reference_ok = comparison is None or all(v["match"] for v in comparison.values())

    flat = [r for rs in stratified.values() for r in rs]
    provenance = {
        "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "granularities": ["feature_group"],
        "code_commit": _git_head(),
        "config": str(Path(args.config).resolve()),
        "model_seed": cfg.get("reproducibility", {}).get("model_seed"),
        "checkpoint": str((artifacts_dir / "best_model.pt").resolve()),
        "checkpoint_sha256": _sha256(artifacts_dir / "best_model.pt"),
        "background_features_sha256": _sha256(bg_features_path),
        "background_node_state_sha256": _sha256(artifacts_dir / "background_node_state.npy"),
        "n_per_class": args.n_per_class,
        "coalition_seed": coalition_seed,
        "feature_nsamples": explainer._feat_nsamples,
        "kernelshap_global_rng_seeded": False,
        "device": str(device),
        "n_flows_explained": len(flat),
        "n_failures": len(explainer.failures),
        "failures": explainer.failures,
        "reference_dir": str(reference_dir.resolve()) if reference_dir else None,
        "reference_match": comparison,
        "runtime_feature": _stats(np.array([r.runtime_feature_s for r in flat])) if flat else None,
        "runtime_total": _stats(np.array([r.runtime_s for r in flat])) if flat else None,
    }
    metrics_dir.mkdir(parents=True, exist_ok=True)
    with open(metrics_dir / "feature_only_run.json", "w") as f:
        json.dump(provenance, f, indent=2)

    logger.info(
        f"phi_F-only run complete: {len(flat)} flows, {len(explainer.failures)} failures, "
        f"reference match={reference_ok} → {output_dir}"
    )
    if explainer.failures or not reference_ok:
        logger.error("Run FAILED its checks (failures or edge-id mismatch); see "
                     f"{metrics_dir / 'feature_only_run.json'}")
        sys.exit(1)


if __name__ == "__main__":
    main()
