"""
seed90_control_compare.py — seed-90 phi_F-only control vs production (UNSW)
=============================================================================

Why this exists:
  Seeds 91-94 of the adopted NF-UNSW-NB15-v3 configuration were re-explained
  with ``scripts/06f_explain_feature_only.py`` (phi_F only), while seed 90's
  production explanations came from the full ``scripts/06_explain.py``. Seed
  90 is the inter-seed outlier on global coherence, so the script difference
  had to be ruled out: the control re-explains the production seed-90
  checkpoint with the phi_F-only script on the identical 1,846 flows.

What it computes (production seed 90 vs the control, same checkpoint):
  - Per class, the global-coherence rank correlation against the expected
    feature profile, through the article's own scoring path, unchanged:
    eval05 per-class aggregation -> eval04 ``compute_rank_correlation``
    (expected-rank encoding, Benjamini-Hochberg within the dataset).
  - Per class, Spearman agreement of the class-mean |phi_F| vectors.
  - Per class, the median per-flow Pearson r of the phi_F vectors.

Output:
  ``explore/evaluation/data/seed_confirmation/seed90_control_comparison.csv``

Requires the two (untracked) run directories; the per-flow values themselves
are also released in ``phi_f_by_seed_unsw_nb15.csv.gz`` next to the output.

Usage:
  python scripts/seed90_control_compare.py [--runs-root runs] [--out PATH]
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from explore.evaluation import eval04_global_coherence as eval04  # noqa: E402
from explore.evaluation import eval05_per_class_explanations as eval05  # noqa: E402
from explore.evaluation._discover import DatasetRun  # noqa: E402

log = logging.getLogger("seed90_control_compare")

DATASET = "unsw_nb15"
PROD_DIR = "nf_unsw_nb15_v3"
CTRL_DIR = "nf_unsw_nb15_v3_s2_seed90_featonly"
MAPPING_CSV = REPO_ROOT / "explore" / "evaluation" / "data" / "proxy_gt_feature_expectation_mapping.csv"
DEFAULT_OUT = (
    REPO_ROOT / "explore" / "evaluation" / "data" / "seed_confirmation"
    / "seed90_control_comparison.csv"
)
BH_ALPHA = 0.05


def load_phi(run_dir: Path) -> dict[tuple[str, str], np.ndarray]:
    """Per-flow phi_F keyed by (class_name, edge_id) from a run's explanations."""
    out: dict[tuple[str, str], np.ndarray] = {}
    for f in (run_dir / "outputs" / "explanations").glob("*/*.json"):
        d = json.loads(f.read_text())
        out[(f.parent.name, f.stem)] = np.asarray(d["feature_group_shap"], dtype=float)
    return out


def rank_correlation(run_dir: Path, mapping: pd.DataFrame) -> pd.DataFrame:
    """The article's per-class rank-coherence table for one UNSW run.

    Args:
        run_dir: Run directory to score.
        mapping: Validated UNSW rows of the feature-expectation mapping.

    Returns:
        eval04's rank-correlation frame, indexed by ``class_name``.
    """
    run = DatasetRun(name=DATASET, label=DATASET, base_run_id=PROD_DIR,
                     run_dir=run_dir, variant_suffix="")
    per_class = eval05.build_per_class_summary([run])
    return eval04.compute_rank_correlation(per_class, mapping).set_index("class_name")


def compare(runs_root: Path) -> pd.DataFrame:
    """Build the production-vs-control comparison table.

    Args:
        runs_root: Directory holding both run directories.

    Returns:
        One row per class.

    Raises:
        ValueError: When the two runs do not cover the same flows.
    """
    prod_dir, ctrl_dir = runs_root / PROD_DIR, runs_root / CTRL_DIR
    phi_p, phi_c = load_phi(prod_dir), load_phi(ctrl_dir)
    if set(phi_p) != set(phi_c):
        raise ValueError("production and control explain different flow sets")
    first = next((prod_dir / "outputs" / "explanations").glob("*/*.json"))
    groups = set(json.loads(first.read_text())["feature_group_names"])
    mapping = eval04.load_mapping_csv(MAPPING_CSV, {DATASET: groups})
    mapping = mapping[mapping["dataset"] == DATASET]
    rc_p, rc_c = rank_correlation(prod_dir, mapping), rank_correlation(ctrl_dir, mapping)

    rows = []
    for c in sorted({k[0] for k in phi_p}):
        keys = [k for k in phi_p if k[0] == c]
        mean_p = np.mean([np.abs(phi_p[k]) for k in keys], axis=0)
        mean_c = np.mean([np.abs(phi_c[k]) for k in keys], axis=0)
        flow_r = [pearsonr(phi_p[k], phi_c[k])[0] for k in keys
                  if np.std(phi_p[k]) > 0 and np.std(phi_c[k]) > 0]
        row = {
            "dataset": DATASET,
            "class_name": c,
            "n_flows": len(keys),
            "class_mean_abs_phi_spearman": float(spearmanr(mean_p, mean_c)[0]),
            "median_per_flow_pearson_r": float(np.median(flow_r)),
        }
        if c in rc_p.index:
            rp, pp = (float(x) for x in rc_p.loc[c, ["spearman_rho_vs_expected", "p_corrected"]])
            rcc, pc = (float(x) for x in rc_c.loc[c, ["spearman_rho_vs_expected", "p_corrected"]])
            row.update({
                "rho_production": rp, "p_bh_production": pp,
                "rho_control": rcc, "p_bh_control": pc,
                "abs_rho_diff": abs(rp - rcc),
                "same_bh_verdict": (pp < BH_ALPHA) == (pc < BH_ALPHA),
            })
        rows.append(row)
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--runs-root", type=Path, default=REPO_ROOT / "runs")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    table = compare(args.runs_root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False, float_format="%.6g")
    scored = table.dropna(subset=["rho_production"])
    log.info(
        "wrote %s: %d classes, %d scored; max |rho diff| = %.4f; same BH verdict on all: %s",
        args.out, len(table), len(scored), scored["abs_rho_diff"].max(),
        bool(scored["same_bh_verdict"].all()),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
