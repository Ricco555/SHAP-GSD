"""
seed_phi_f_csv.py — export the NF-UNSW-NB15-v3 inter-seed phi_F explanations
=============================================================================

Why this exists:
  The seed 91-94 re-explanations and the seed-90 phi_F-only control live in
  untracked run directories, so a reader cannot rebuild the inter-seed
  Stability table or the per-seed rank correlations from a released checkout.
  This script flattens the per-flow phi_F of every run into one compact,
  git-tracked CSV.

What it writes:
  ``explore/evaluation/data/seed_confirmation/phi_f_by_seed_unsw_nb15.csv.gz``
  One row per (``run``, ``edge_id``). Columns: ``run``, ``model_seed``,
  ``class_name``, ``edge_id``, ``true_label``, ``predicted_label``, then one
  column per feature group, named and ordered exactly as the explanation
  JSONs' ``feature_group_names``, holding ``feature_group_shap``. Floats are
  written with ``repr`` (shortest round-trip) precision, so every value reads
  back bit-identically. The gzip header carries no timestamp, so rebuilding
  from the same inputs gives byte-identical output.

Runs (directory names relative to the runs root):
  seed90           nf_unsw_nb15_v3                    (production, full 06_explain.py)
  seed91..seed94   nf_unsw_nb15_v3_s2_seed91..94      (06f_explain_feature_only.py)
  seed90_featonly  nf_unsw_nb15_v3_s2_seed90_featonly (control, 06f on the seed-90 checkpoint)

Every row's ``feature_group_names`` must equal the header order, and every run
must cover the same edge-id set; either mismatch is a hard error.

Usage:
  python scripts/seed_phi_f_csv.py [--runs-root runs] [--out PATH]
"""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import logging
import sys
from pathlib import Path

log = logging.getLogger("seed_phi_f_csv")

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = (
    REPO_ROOT / "explore" / "evaluation" / "data" / "seed_confirmation"
    / "phi_f_by_seed_unsw_nb15.csv.gz"
)

#: (run label, model_seed, run directory name) in output order.
RUNS: tuple[tuple[str, int, str], ...] = (
    ("seed90", 90, "nf_unsw_nb15_v3"),
    ("seed91", 91, "nf_unsw_nb15_v3_s2_seed91"),
    ("seed92", 92, "nf_unsw_nb15_v3_s2_seed92"),
    ("seed93", 93, "nf_unsw_nb15_v3_s2_seed93"),
    ("seed94", 94, "nf_unsw_nb15_v3_s2_seed94"),
    ("seed90_featonly", 90, "nf_unsw_nb15_v3_s2_seed90_featonly"),
)
META_COLUMNS: tuple[str, ...] = (
    "run", "model_seed", "class_name", "edge_id", "true_label", "predicted_label",
)


def load_run_rows(run_dir: Path) -> tuple[list[str], list[dict]]:
    """Read one run's per-flow explanation JSONs.

    Args:
        run_dir: The run directory (its ``outputs/explanations/<class>/*.json``).

    Returns:
        ``(feature_group_names, records)`` where each record carries
        ``class_name``, ``edge_id``, ``true_label``, ``predicted_label`` and
        ``phi`` (list of floats), sorted by (class_name, edge_id).

    Raises:
        FileNotFoundError: When the run has no explanation JSONs.
        ValueError: When flows within the run disagree on group names/order.
    """
    files = sorted((run_dir / "outputs" / "explanations").glob("*/*.json"))
    if not files:
        raise FileNotFoundError(f"no explanation JSONs under {run_dir}")
    names: list[str] | None = None
    records: list[dict] = []
    for f in files:
        d = json.loads(f.read_text())
        groups = list(d["feature_group_names"])
        if names is None:
            names = groups
        elif groups != names:
            raise ValueError(f"{f}: feature_group_names differ from the run's first flow")
        phi = [float(v) for v in d["feature_group_shap"]]
        if len(phi) != len(names):
            raise ValueError(f"{f}: {len(phi)} phi values for {len(names)} groups")
        records.append({
            "class_name": f.parent.name,
            "edge_id": int(d["edge_id"]),
            "true_label": int(d["true_label"]),
            "predicted_label": int(d["predicted_label"]),
            "phi": phi,
        })
    records.sort(key=lambda r: (r["class_name"], r["edge_id"]))
    assert names is not None
    return names, records


def build(runs_root: Path, out_path: Path) -> dict:
    """Write the compact CSV and return a small summary.

    Args:
        runs_root: Directory holding the six run directories.
        out_path: Destination ``.csv.gz``.

    Returns:
        ``{"rows": int, "columns": int, "groups": list[str], "bytes": int}``.

    Raises:
        ValueError: On any group-order or edge-id-set mismatch across runs.
    """
    header_groups: list[str] | None = None
    reference_keys: set[tuple[str, int]] | None = None
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    n_rows = 0
    for label, seed, dirname in RUNS:
        names, records = load_run_rows(runs_root / dirname)
        if header_groups is None:
            header_groups = names
            writer.writerow(list(META_COLUMNS) + header_groups)
        elif names != header_groups:
            raise ValueError(f"{label}: feature_group_names differ from the header order")
        keys = {(r["class_name"], r["edge_id"]) for r in records}
        if reference_keys is None:
            reference_keys = keys
        elif keys != reference_keys:
            raise ValueError(
                f"{label}: edge-id set differs from seed90 "
                f"({len(keys - reference_keys)} extra, {len(reference_keys - keys)} missing)"
            )
        for r in records:
            writer.writerow(
                [label, seed, r["class_name"], r["edge_id"], r["true_label"],
                 r["predicted_label"]] + [repr(v) for v in r["phi"]]
            )
        n_rows += len(records)
        log.info("%s: %d flows from %s", label, len(records), dirname)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as fh:
        with gzip.GzipFile(fileobj=fh, mode="wb", mtime=0, filename="") as gz:
            gz.write(buf.getvalue().encode("utf-8"))
    assert header_groups is not None
    return {
        "rows": n_rows,
        "columns": len(META_COLUMNS) + len(header_groups),
        "groups": header_groups,
        "bytes": out_path.stat().st_size,
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--runs-root", type=Path, default=REPO_ROOT / "runs")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    summary = build(args.runs_root, args.out)
    log.info(
        "wrote %s: %d rows, %d columns, %d bytes",
        args.out, summary["rows"], summary["columns"], summary["bytes"],
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
