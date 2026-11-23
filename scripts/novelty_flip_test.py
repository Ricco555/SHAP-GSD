"""Node-novelty (node-state dimension 1) flip test for one or more checkpoints.

For each checkpoint, three read-only measurements:

1. **Synthetic flip** — the two-forward-pass invariance check: one fixed,
   seeded synthetic 2-block input (``torch.manual_seed(SYNTH_SEED)``), forward
   once with node-state dim 1 set to 0 on every input node and once with it
   set to 1; compare the logits with ``torch.equal`` and report
   ``max |delta logit|``.
2. **Real-flow flip** — the same two passes on every explained test flow
   (``<outputs_dir>/explanations/<class>/<edge_id>.json`` of ``--config``):
   real temporal blocks from ``TemporalNeighborSampler`` (deterministic, seeded
   from the flow's EID), real node states from the ``NodeStateManager`` at the
   flow's timestamp, dim 1 forced to 0 and then to 1 on all input nodes.
   Reported per checkpoint: whether every flow's logits are ``torch.equal``,
   how many are, ``max |delta logit|`` over flows x classes, the median over
   flows of each flow's ``max |delta logit|``, and the number of flows whose
   ``argmax`` differs between the two passes.
   The same real-flow passes are repeated in float64 (a float64 copy of the
   model and inputs). float32 batched GEMM can round a result differently by
   one ulp when only an input entry multiplied by a ~0 weight changes, so the
   float32 figures include that rounding; the ``f64_`` figures isolate the
   model's actual response to dim 1.
3. **Weights** — dim 1 reaches the model only through column 1 of
   ``convs.0.fc_self.weight`` / ``convs.0.fc_neigh.weight``. Reported: that
   column's max |w| per layer and the median (numpy, mid-point averaged) L2
   norm of the other 14 columns.

A ``*_context.json`` sidecar records the dataset-level facts that decide
whether dim 1 can be on at test time at all (novelty mode, the window read
back from the run's saved node states, node first-appearance vs. split
timestamps, nodes absent from training); see ``novelty_context``.

All checkpoints share ``--config``'s graph, node-state snapshots, feature store
and explained-flow set; each checkpoint's architecture comes from its own
artifacts directory (``best_params.json``, ``label_map.json``,
``feature_groups.json``). CPU, ``model.eval()``, ``torch.no_grad()``.
Nothing under the run directories is written.

Usage:
  python scripts/novelty_flip_test.py --config <experiment.yaml> \\
      --checkpoint seed90:90=<run>/artifacts --checkpoint seed91:91=<run>/artifacts \\
      --out-dir <folder>
"""
from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import json
import logging
import sys
from pathlib import Path

import dgl
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data.feature_store import FeatureStore  # noqa: E402
from src.model.node_state import NodeStateManager  # noqa: E402
from src.model.sage_model import EdgeAwareGraphSAGE, build_src_dst_pos  # noqa: E402
from src.model.temporal_sampler import TemporalNeighborSampler  # noqa: E402
from src.utils.config import load_config  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s",
                    datefmt="%H:%M:%S")
logger = logging.getLogger("novelty_flip_test")

NOVELTY_DIM = 1
SYNTH_SEED = 0
SYNTH_SIZES = (200, 60, 20)   # block-0 src nodes, block-0 dst = block-1 src, block-1 dst
SYNTH_EDGES = (600, 120)      # edges in block 0, block 1
SYNTH_SEED_EDGES = 10


def _sha256(path: Path) -> str:
    """Hex sha256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_model(artifacts_dir: Path, node_in_dim: int, device: torch.device) -> tuple[EdgeAwareGraphSAGE, dict]:
    """Build EdgeAwareGraphSAGE from an artifacts dir and load best_model.pt (eval mode)."""
    params = json.loads((artifacts_dir / "best_params.json").read_text())
    d_e = int(json.loads((artifacts_dir / "feature_groups.json").read_text())["d_e"])
    num_classes = len(json.loads((artifacts_dir / "label_map.json").read_text()))
    model = EdgeAwareGraphSAGE(
        node_in_dim=node_in_dim, edge_in_dim=d_e, hidden_size=int(params["hidden_size"]),
        num_classes=num_classes, num_layers=int(params["num_layers"]),
        dropout=float(params["dropout"]), aggregator=params["aggregator"],
    ).to(device)
    state = torch.load(artifacts_dir / "best_model.pt", map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model, {"d_e": d_e, "num_classes": num_classes, "params": params}


def weight_stats(model: EdgeAwareGraphSAGE) -> dict:
    """Column-1 max |w| and median L2 norm of the other columns, per first-layer matrix."""
    sd = model.state_dict()
    out = {}
    for layer in ("fc_neigh", "fc_self"):
        w = sd[f"convs.0.{layer}.weight"].detach().cpu().double()
        others = [c for c in range(w.shape[1]) if c != NOVELTY_DIM]
        out[f"{layer}_col1_max_abs"] = float(w[:, NOVELTY_DIM].abs().max())
        out[f"{layer}_col1_l2"] = float(w[:, NOVELTY_DIM].norm())
        out[f"{layer}_other_cols_median_l2"] = float(np.median(w[:, others].norm(dim=0).numpy()))
    return out


def synthetic_inputs(node_in_dim: int, d_e: int) -> tuple[list, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """One fixed, seeded synthetic 2-block input (CPU)."""
    gen = torch.Generator().manual_seed(SYNTH_SEED)
    n0, n1, n2 = SYNTH_SIZES
    e0, e1 = SYNTH_EDGES
    b0 = dgl.create_block((torch.randint(0, n0, (e0,), generator=gen),
                           torch.randint(0, n1, (e0,), generator=gen)),
                          num_src_nodes=n0, num_dst_nodes=n1)
    b1 = dgl.create_block((torch.randint(0, n1, (e1,), generator=gen),
                           torch.randint(0, n2, (e1,), generator=gen)),
                          num_src_nodes=n1, num_dst_nodes=n2)
    feats = torch.rand((n0, node_in_dim), generator=gen)
    x_e = torch.rand((SYNTH_SEED_EDGES, d_e), generator=gen)
    src_pos = torch.randint(0, n2, (SYNTH_SEED_EDGES,), generator=gen)
    dst_pos = torch.randint(0, n2, (SYNTH_SEED_EDGES,), generator=gen)
    return [b0, b1], feats, x_e, src_pos, dst_pos


def _flip_pair(model: EdgeAwareGraphSAGE, blocks: list, feats: torch.Tensor, x_e: torch.Tensor,
               src_pos: torch.Tensor, dst_pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Logits with dim 1 = 0 and dim 1 = 1 on every input node."""
    f0, f1 = feats.clone(), feats.clone()
    f0[:, NOVELTY_DIM] = 0.0
    f1[:, NOVELTY_DIM] = 1.0
    with torch.no_grad():
        return model(blocks, f0, x_e, src_pos, dst_pos), model(blocks, f1, x_e, src_pos, dst_pos)


def novelty_context(cfg: dict, nsm: NodeStateManager, g_test: dgl.DGLGraph, flows: list[dict]) -> dict:
    """Dataset-level facts that explain how often dim 1 can be on at test time.

    ``window_seconds`` and ``novelty_mode`` are read back from the loaded node
    states (the values the run's graph build saved), not from the config.
    Under ``recent_window`` dim 1 is 1 only for a node whose first appearance
    lies within ``window_seconds`` before the query time; under
    ``unseen_in_training`` only for a node absent from every training edge.
    Reads private ``NodeStateManager`` fields (``_histories``,
    ``_train_node_ids``); read-only.
    """
    g_train = dgl.load_graphs(str(Path(cfg["graph"]["dir"]) / "train.bin"))[0][0]
    ts_train = g_train.edata["timestamp"].numpy()
    ts_test = g_test.edata["timestamp"].numpy()
    first_seen = np.array([h.first_seen_ms for h in nsm._histories.values()], dtype=np.int64)
    train_ids = getattr(nsm, "_train_node_ids", None)
    src, dst = g_test.edges()
    test_nodes = np.unique(np.concatenate([src.numpy(), dst.numpy()]))
    ctx = {
        "novelty_mode": nsm.novelty_mode,
        "window_seconds": float(nsm._W_ms) / 1000.0,
        "n_nodes_with_history": int(len(first_seen)),
        "n_nodes_first_seen_by_train_end": int((first_seen <= ts_train.max()).sum()),
        "n_test_graph_nodes": int(len(test_nodes)),
        "n_test_graph_nodes_not_in_training": (
            None if train_ids is None else int((~np.isin(test_nodes, train_ids)).sum())),
        "last_train_flow_ms": int(ts_train.max()),
        "latest_first_seen_ms": int(first_seen.max()),
        "first_test_flow_ms": int(ts_test.min()),
        "hours_latest_first_seen_to_first_test_flow": float((ts_test.min() - first_seen.max()) / 3_600_000.0),
        "n_explained_flows": len(flows),
        "n_explained_flows_with_dim1_on_any_input_node": int(sum(f["n_dim1_on_actual"] > 0 for f in flows)),
    }
    return ctx


def prepare_flows(cfg: dict) -> tuple[list[dict], dict]:
    """Real blocks, node states and edge features for every explained flow (shared by
    all checkpoints), plus the dataset-level novelty context."""
    g_test = dgl.load_graphs(str(Path(cfg["graph"]["dir"]) / "test.bin"))[0][0]
    nsm = NodeStateManager.load(Path(cfg["graph"]["node_state_dir"]),
                                expected_novelty_mode=cfg["model"].get("novelty_mode", "recent_window"))
    fs_test = FeatureStore(Path(cfg["output"]["feature_store_dir"]) / "test")
    sampler = TemporalNeighborSampler(fanouts=cfg["model"]["fanouts"])
    geid_to_local = {int(e): i for i, e in enumerate(g_test.edata[dgl.EID].numpy())}
    expl_dir = Path(cfg["output"]["outputs_dir"]) / "explanations"

    flows = []
    for cls_dir in sorted(p for p in expl_dir.iterdir() if p.is_dir()):
        for p in sorted(cls_dir.glob("*.json")):
            if not p.stem.lstrip("-").isdigit():
                continue
            d = json.loads(p.read_text())
            geid = int(d["edge_id"])
            local = geid_to_local.get(geid)
            if local is None:
                raise RuntimeError(f"explained edge {geid} ({p}) not in the test graph")
            seed_t = torch.tensor([local], dtype=torch.long)
            ts = float(g_test.edata["timestamp"][local])
            input_nodes, _, blocks = sampler.sample_blocks(g_test, seed_t)
            feats = np.stack([nsm.get_state_at_time(int(n), ts) for n in input_nodes.numpy()])
            src_pos, dst_pos = build_src_dst_pos(g_test, seed_t, blocks[-1].dstdata[dgl.NID])
            flows.append({
                "class_name": cls_dir.name, "edge_id": geid, "true_label": int(d["true_label"]),
                "blocks": blocks, "feats": torch.tensor(feats, dtype=torch.float32),
                "x_e": torch.tensor(fs_test[geid].copy(), dtype=torch.float32).unsqueeze(0),
                "src_pos": src_pos, "dst_pos": dst_pos,
                "n_input_nodes": int(len(input_nodes)),
                "n_dim1_on_actual": int((feats[:, NOVELTY_DIM] != 0).sum()),
            })
    logger.info("Prepared %d explained flows", len(flows))
    return flows, novelty_context(cfg, nsm, g_test, flows)


def main() -> None:
    """Run the flip test for each --checkpoint and write the per-checkpoint and per-flow CSVs."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="experiment YAML giving graph/NSM/feature store/flows")
    ap.add_argument("--checkpoint", action="append", required=True,
                    help="LABEL:MODEL_SEED=ARTIFACTS_DIR (repeatable)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--out-name", default="novelty_flip_by_seed.csv")
    args = ap.parse_args()

    device = torch.device("cpu")
    torch.use_deterministic_algorithms(True)
    cfg = load_config(args.config)
    node_in_dim = int(cfg["model"]["node_state_dim"])
    flows, context = prepare_flows(cfg)
    logger.info("Novelty context: %s", context)

    rows, per_flow = [], []
    for spec in args.checkpoint:
        head, art = spec.split("=", 1)
        label, seed = head.split(":", 1)
        art_dir = Path(art)
        model, meta = load_model(art_dir, node_in_dim, device)
        row = {"run": label, "model_seed": int(seed),
               "checkpoint_sha256": _sha256(art_dir / "best_model.pt")}

        s_blocks, s_feats, s_xe, s_src, s_dst = synthetic_inputs(node_in_dim, meta["d_e"])
        l0, l1 = _flip_pair(model, s_blocks, s_feats, s_xe, s_src, s_dst)
        row["synthetic_torch_equal"] = bool(torch.equal(l0, l1))
        row["synthetic_max_abs_dlogit"] = float((l1 - l0).abs().max())

        model64 = copy.deepcopy(model).double()
        stats: dict[str, tuple[list[float], int, int]] = {"": ([], 0, 0), "f64_": ([], 0, 0)}
        for f in flows:
            rec = {"run": label, "class_name": f["class_name"], "edge_id": f["edge_id"],
                   "true_label": f["true_label"], "n_input_nodes": f["n_input_nodes"],
                   "n_dim1_on_actual": f["n_dim1_on_actual"]}
            for pre, mdl, dt in (("", model, torch.float32), ("f64_", model64, torch.float64)):
                a, b = _flip_pair(mdl, f["blocks"], f["feats"].to(dt), f["x_e"].to(dt),
                                  f["src_pos"], f["dst_pos"])
                eq = bool(torch.equal(a, b))
                m = float((b - a).abs().max())
                p0, p1 = int(a.argmax(1)[0]), int(b.argmax(1)[0])
                mx, ne, nc = stats[pre]
                mx.append(m)
                stats[pre] = (mx, ne + eq, nc + (p0 != p1))
                rec.update({f"{pre}logits_equal": eq, f"{pre}max_abs_dlogit": m,
                            f"{pre}pred_dim1_0": p0, f"{pre}pred_dim1_1": p1})
            per_flow.append(rec)
        row["n_flows"] = len(flows)
        for pre, (mx, ne, nc) in stats.items():
            row.update({
                f"{pre}flows_all_torch_equal": ne == len(flows),
                f"{pre}n_flows_logits_identical": ne,
                f"{pre}max_abs_dlogit": float(max(mx)),
                f"{pre}median_flow_max_abs_dlogit": float(np.median(mx)),
                f"{pre}n_flows_pred_changed": nc,
            })
        n_equal, n_changed = stats[""][1], stats[""][2]
        row.update(weight_stats(model))
        row.update({"torch_version": torch.__version__, "dgl_version": dgl.__version__,
                    "device": str(device)})
        rows.append(row)
        logger.info("%s: synthetic equal=%s  flows identical %d/%d  max|dlogit|=%.3g  pred changed=%d",
                    label, row["synthetic_torch_equal"], n_equal, len(flows),
                    row["max_abs_dlogit"], n_changed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_dir / args.out_name, index=False, float_format="%.6g")
    flow_path = out_dir / args.out_name.replace(".csv", "_per_flow.csv.gz")
    with open(flow_path, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
        gz.write(pd.DataFrame(per_flow).to_csv(index=False, float_format="%.6g").encode())
    ctx_path = out_dir / args.out_name.replace(".csv", "_context.json")
    ctx_path.write_text(json.dumps(context, indent=2) + "\n")
    logger.info("Wrote %s, %s and %s", out_dir / args.out_name, flow_path, ctx_path)


if __name__ == "__main__":
    main()
