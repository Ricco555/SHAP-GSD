"""Rewrite the two proxy-GT mapping CSVs into their released (article) form.

The mapping is the proxy ground truth frozen at v2.2.22 (unchanged through
v2.2.24). This script changes names only: it never changes an expectation,
tier, topology, confidence grade, citation key or ATT&CK ID. Per file, it

* renames the columns ``shap_gsd_feature_group`` -> ``feature_group``,
  ``expected_rank_or_direction`` -> ``expected_tier``, ``mapper_confidence``
  -> ``confidence`` and ``literature_expected_topology`` ->
  ``literature_topology``;
* writes the released dataset names (``unsw_nb15`` -> ``NF-UNSW-NB15-v3``, ...);
* drops the ``notes`` column (its cells explained confidence grades by
  reference to internal working documents);
* reduces every ``source_citation`` cell to its ATT&CK IDs and citation keys,
  in order of first appearance, with :func:`cite`;
* inserts ``partial_literature_support`` after ``confidence``: ``1`` on every
  row of the classes in :data:`PARTIAL_LITERATURE_SUPPORT`, ``0`` elsewhere.

Input is read from the git tag ``--source-ref`` (default ``v2.2.24``), so the
output is reproducible however often the script runs. Before writing, the
script checks that each row keeps its tier, topology, confidence, citation-key
set and ATT&CK-ID set, that no reference to an internal document survives, and
the flag-column sums.

Dataset names come from ``explore/evaluation/data/dataset_release_names.csv``,
the table eval04 also reads.

Usage:
  python scripts/rename_mapping_terms.py [--source-ref v2.2.24] [--out-dir DIR]
"""
from __future__ import annotations

import argparse
import csv
import io
import re
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path("explore") / "evaluation" / "data"
FEATURE_CSV = "proxy_gt_feature_expectation_mapping.csv"
STRUCTURAL_CSV = "proxy_gt_structural_expectation_mapping.csv"

RELEASE_NAMES_CSV = "dataset_release_names.csv"


def load_release_names() -> dict[str, str]:
    """``{dataset slug: released name}`` from the shared data table."""
    with (REPO_ROOT / DATA_DIR / RELEASE_NAMES_CSV).open(newline="", encoding="utf-8") as fh:
        return {r["dataset_label"]: r["release_name"] for r in csv.DictReader(fh)}


DATASET_RELEASE_NAMES = load_release_names()
COLUMN_RENAMES = {
    "shap_gsd_feature_group": "feature_group",
    "expected_rank_or_direction": "expected_tier",
    "mapper_confidence": "confidence",
    "literature_expected_topology": "literature_topology",
}
OLD_HEADERS = {
    FEATURE_CSV: ["dataset", "class_name", "shap_gsd_feature_group",
                  "expected_rank_or_direction", "source_citation",
                  "mapper_confidence", "notes"],
    STRUCTURAL_CSV: ["dataset", "class_name", "literature_expected_topology",
                     "source_citation", "mapper_confidence", "notes"],
}
FLAG_COLUMN = "partial_literature_support"
#: Classes whose cited sources describe the attack family but not the class as
#: the capture implements it, or give no flow-level signature for the class, so
#: that the expectation rests on the dataset documentation alone. Classified
#: from the notes written before scoring (v2.2.22 freeze). Released names.
PARTIAL_LITERATURE_SUPPORT = {
    FEATURE_CSV: {
        ("NF-UNSW-NB15-v3", "Backdoor"), ("NF-ToN-IoT-v3", "password"),
        ("NF-ToN-IoT-v3", "ransomware"), ("NF-ToN-IoT-v3", "mitm"),
        ("NF-CSE-CIC-IDS2018-v3", "Bot"), ("NF-CSE-CIC-IDS2018-v3", "SQL_Injection"),
    },
    STRUCTURAL_CSV: {
        ("NF-UNSW-NB15-v3", "Backdoor"), ("NF-ToN-IoT-v3", "Backdoor"),
        ("NF-ToN-IoT-v3", "injection"), ("NF-CSE-CIC-IDS2018-v3", "SQL_Injection"),
    },
}
EXPECTED_FLAG_SUMS = {FEATURE_CSV: 33, STRUCTURAL_CSV: 4}
INTERNAL_REFERENCE = re.compile(r"source2|research_plan|eval0|doc\b|sec\.", re.IGNORECASE)

# --- citation reduction: the function specified for the release, verbatim ---
KEY_RE = re.compile(r"\b[A-Z][A-Za-z]+\d{4}[A-Za-z0-9]*\b")
NON_KEYS = {"CICIDS2018"}
# ATT&CK tactic, technique, software, group, mitigation, data-source IDs
ID_RE = re.compile(r"\b((?:TA|DS|[TSGM])\d{4})((?:\.\d{3})?)((?:/\.\d{3})*)")


def ids(t: str) -> list[str]:
    """ATT&CK IDs in ``t``, in order of first appearance (``T1499.002/.003`` expanded)."""
    out = []
    for base, sub, more in ID_RE.findall(t):
        out.append(base + sub)
        for m in re.findall(r"\.\d{3}", more):
            out.append(base + m)
    return list(dict.fromkeys(out))


def keys(t: str) -> list[str]:
    """Citation keys in ``t``, in order of first appearance."""
    return list(dict.fromkeys(
        k for k in KEY_RE.findall(t)
        if k not in NON_KEYS and not re.match(r"^(?:TA|DS|[TSGM])\d{4}$", k)
    ))


def cite(t: str) -> str:
    """Reduce a citation cell to ``ATT&CK <id>, <id>; <Key>; <Key>``."""
    i = ids(t)
    k = keys(t)
    parts = (["ATT&CK " + ", ".join(i)] if i else []) + k
    return "; ".join(parts)
# --- end of the specified function ---


def _independent_ids(t: str) -> set[str]:
    """ATT&CK-style IDs found by a looser pattern, to cross-check :func:`ids`.

    Any one- or two-letter prefix followed by four digits, plus sub-technique
    suffixes, whether written ``T1499.002`` or ``T1499.002/.003``.
    """
    found: set[str] = set()
    for base, rest in re.findall(r"\b([A-Z]{1,2}\d{4})((?:\.\d{3}|/\.\d{3})*)", t):
        subs = re.findall(r"\.\d{3}", rest)
        if not subs:
            found.add(base)
        found.update(base + s for s in subs)
    return found


def read_source(ref: str, name: str) -> list[dict[str, str]]:
    """Read one mapping CSV as it is at git ``ref``, checking its old header."""
    text = subprocess.run(
        ["git", "show", f"{ref}:{(DATA_DIR / name).as_posix()}"],
        cwd=REPO_ROOT, capture_output=True, text=True, check=True,
    ).stdout
    reader = csv.DictReader(io.StringIO(text, newline=""))
    assert reader.fieldnames == OLD_HEADERS[name], (
        f"{name} at {ref}: header {reader.fieldnames} is not the expected old "
        f"header {OLD_HEADERS[name]}"
    )
    return list(reader)


def transform(name: str, rows: list[dict[str, str]]) -> tuple[list[str], list[dict[str, str]]]:
    """Return the released header and rows for one mapping file, checked."""
    header = [COLUMN_RENAMES.get(c, c) for c in OLD_HEADERS[name] if c != "notes"]
    header.insert(header.index("confidence") + 1, FLAG_COLUMN)
    flagged = PARTIAL_LITERATURE_SUPPORT[name]
    out = []
    for r in rows:
        assert r["dataset"] in DATASET_RELEASE_NAMES, f"{name}: unknown dataset {r['dataset']!r}"
        new = {COLUMN_RENAMES.get(c, c): v for c, v in r.items() if c != "notes"}
        new["dataset"] = DATASET_RELEASE_NAMES[r["dataset"]]
        new["source_citation"] = cite(r["source_citation"])
        new[FLAG_COLUMN] = "1" if (new["dataset"], new["class_name"]) in flagged else "0"
        out.append({c: new[c] for c in header})
    check(name, rows, out)
    return header, out


def check(name: str, old: list[dict[str, str]], new: list[dict[str, str]]) -> None:
    """Assert the release rules: names change, content does not."""
    assert len(old) == len(new), f"{name}: row count changed"
    for o, n in zip(old, new):
        where = f"{name} {n['dataset']}/{n['class_name']}"
        assert n["confidence"] == o["mapper_confidence"], where
        if "expected_tier" in n:
            assert n["expected_tier"] == o["expected_rank_or_direction"], where
            assert n["expected_tier"] in {"1", "2", "3"}, f"{where}: tier {n['expected_tier']!r}"
            assert n["feature_group"] == o["shap_gsd_feature_group"], where
        else:
            assert n["literature_topology"] == o["literature_expected_topology"], where
        old_cite, new_cite = o["source_citation"], n["source_citation"]
        assert set(keys(new_cite)) == set(keys(old_cite)), f"{where}: citation keys changed"
        assert set(ids(new_cite)) == set(ids(old_cite)), f"{where}: ATT&CK IDs changed"
        assert set(ids(old_cite)) == _independent_ids(old_cite), (
            f"{where}: an ATT&CK-style ID in {old_cite!r} is missed by ids()"
        )
        assert not INTERNAL_REFERENCE.search(new_cite), f"{where}: {new_cite!r}"
    flagged_classes = {(n["dataset"], n["class_name"]) for n in new if n[FLAG_COLUMN] == "1"}
    assert flagged_classes == PARTIAL_LITERATURE_SUPPORT[name], (
        f"{name}: flagged classes {sorted(flagged_classes)} differ from the list"
    )
    total = sum(int(n[FLAG_COLUMN]) for n in new)
    assert total == EXPECTED_FLAG_SUMS[name], f"{name}: flag sum {total}"


def write(path: Path, header: list[str], rows: list[dict[str, str]]) -> None:
    """Write UTF-8, LF line endings, minimal quoting."""
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=header, quoting=csv.QUOTE_MINIMAL, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    text = path.read_text(encoding="utf-8")
    assert not INTERNAL_REFERENCE.search(text), f"{path.name}: internal reference left"


def main() -> None:
    """Transform both mapping files and write them."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--source-ref", default="v2.2.24",
                    help="git ref holding the frozen mapping with the old names")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / DATA_DIR)
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for name in (FEATURE_CSV, STRUCTURAL_CSV):
        header, rows = transform(name, read_source(a.source_ref, name))
        write(a.out_dir / name, header, rows)
        flagged = sum(int(r[FLAG_COLUMN]) for r in rows)
        print(f"wrote {a.out_dir / name}: {len(rows)} rows, {FLAG_COLUMN} = 1 on {flagged}")


if __name__ == "__main__":
    main()
