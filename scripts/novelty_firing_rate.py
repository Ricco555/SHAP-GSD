"""How often is the endpoint-novelty flag (node-state dimension 1) set?

For each run, two read-only measurements:

1. **Training.** Batches are rebuilt exactly as ``src/model/trainer.py`` builds
   them: ``np.sort(balanced_train_indices)`` in chunks of ``batch_size`` from
   ``best_params.json``, every input node's state queried with
   ``NodeStateManager.get_batch_states(input_nodes, batch_ts)`` at
   ``batch_ts`` = the batch's latest flow timestamp.

   * ``recent_window``: the production ``TemporalNeighborSampler`` is
     replayed. It is deterministic (each batch's draw is seeded from its seed
     edge IDs), so the blocks are the ones the model saw in every epoch. Only
     batches in which some node's first appearance falls inside
     ``[batch_ts - W, batch_ts]`` are sampled; no node can carry the flag in
     any other batch.
   * ``unseen_in_training``: every node of the training graph is a training
     node, so the flag is 0 on every training batch by construction. This is
     checked, not assumed: every endpoint of every training-graph edge must be
     in the node-state manager's training-node set.

   Reported: batches with at least one flagged input node, the longest run of
   consecutive batches with none, and seed flows with a flagged endpoint.
2. **Validation and test.** Every flow of the split, each endpoint's flag at
   the flow's own timestamp, using the node-state manager's first-appearance
   times and training-node set. A random sample of flows is cross-checked
   against ``get_batch_states`` itself.

Nothing under the run directories is written. CPU only.

Usage:
  python scripts/novelty_firing_rate.py \\
      --run NF-UNSW-NB15-v3=runs/nf_unsw_nb15_v3 \\
      --run NF-BoT-IoT-v3=runs/nf_bot_iot_v3_selfix \\
      --out-dir explore/evaluation/data/novelty_firing_rate
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import dgl
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.model.node_state import (  # noqa: E402
    NOVELTY_MODE_RECENT_WINDOW,
    NOVELTY_MODE_UNSEEN_IN_TRAINING,
    NodeStateManager,
)
from src.model.temporal_sampler import TemporalNeighborSampler  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s",
                    datefmt="%H:%M:%S")
logger = logging.getLogger("novelty_firing_rate")

NOVELTY_DIM = 1
PARITY_SAMPLE = 2000
PARITY_SEED = 0


def longest_zero_run(flags: np.ndarray) -> int:
    """Length of the longest run of consecutive False entries.

    Args:
        flags: 1-D boolean array.

    Returns:
        The run length; ``flags.size`` when no entry is True, 0 when all are.
    """
    flags = np.asarray(flags, dtype=bool)
    if not flags.any():
        return int(flags.size)
    idx = np.flatnonzero(flags)
    return int((np.diff(np.concatenate(([-1], idx, [flags.size]))) - 1).max())


def flag_at(
    fs: np.ndarray,
    is_train: np.ndarray,
    t: np.ndarray | float,
    mode: str,
    w_ms: float,
) -> np.ndarray:
    """Dimension-1 value, mirroring ``NodeStateManager._batch_states_vectorized``.

    Args:
        fs:       first-appearance time (ms) per queried node, -1 if none.
        is_train: training-node membership per queried node.
        t:        query time(s) in ms, scalar or one per node.
        mode:     the run's ``novelty_mode``.
        w_ms:     the node-state window in ms.

    Returns:
        Boolean array, True where the flag is set.
    """
    seen = (fs >= 0) & (fs <= t)
    if mode == NOVELTY_MODE_RECENT_WINDOW:
        return seen & (t - w_ms <= fs)
    if mode == NOVELTY_MODE_UNSEEN_IN_TRAINING:
        return seen & ~is_train
    raise ValueError(f"unknown novelty_mode {mode!r}")


def split_node_ids(run: Path, split: str, id_map: dict[str, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Source ids, destination ids and timestamps of one split's flows.

    Args:
        run:    run directory.
        split:  ``train``, ``val`` or ``test``.
        id_map: IP string -> node id (``graphs/node_id_map.json``).

    Returns:
        ``(src_ids, dst_ids, timestamps_ms)``, aligned with the feature store.
    """
    d = run / "feature_store" / split
    t = pq.read_table(d / "edges_meta.parquet", columns=["src_ip", "dst_ip"])
    ts = np.load(d / "timestamps.npy").astype(np.int64)
    out = []
    for col in ("src_ip", "dst_ip"):
        codes, uniq = pd.factorize(t.column(col).to_numpy(zero_copy_only=False))
        lut = np.array([id_map[str(ip)] for ip in uniq], dtype=np.int64)
        out.append(lut[codes])
    assert len(out[0]) == len(ts), f"{split}: edges_meta/timestamps length mismatch"
    return out[0], out[1], ts


def flag_rule_name(mode: str, w_ms: float) -> str:
    """Name the flag rule as the companion evaluation article does, from ``novelty_mode``.

    Args:
        mode: the run's ``novelty_mode`` (``recent_window`` or ``unseen_in_training``).
        w_ms: the run's novelty window in milliseconds (used by ``recent_window``).

    Returns:
        ``first_seen_within_<W>s`` or ``not_seen_in_training_split``.

    Raises:
        ValueError: on an unknown mode or a window that is not a whole number of seconds.
    """
    if mode == NOVELTY_MODE_RECENT_WINDOW:
        if w_ms % 1000:
            raise ValueError(f"window {w_ms} ms is not a whole number of seconds")
        return f"first_seen_within_{int(w_ms // 1000)}s"
    if mode == NOVELTY_MODE_UNSEEN_IN_TRAINING:
        return "not_seen_in_training_split"
    raise ValueError(f"unknown novelty_mode {mode!r}")


def measure(dataset: str, run: Path) -> dict:
    """All measurements for one run.

    Args:
        dataset: dataset label written to the output row.
        run:     run directory (``artifacts/``, ``graphs/``, ``feature_store/``,
                 ``node_state_snapshots/``).

    Returns:
        One output row.
    """
    logger.info(f"=== {dataset}: {run}")
    # No config is read: the run's own novelty mode is what is measured, so the
    # caller makes no claim about it (the loader's documented None).
    nsm = NodeStateManager.load(run / "node_state_snapshots", expected_novelty_mode=None)
    mode, w_ms = nsm.novelty_mode, float(nsm._W_ms)
    nsm._ensure_flat_index()
    fs_all = nsm._flat_index["first_seen_arr"]
    id_map = json.load(open(run / "graphs" / "node_id_map.json"))
    params = json.load(open(run / "artifacts" / "best_params.json"))
    bs, fanouts = int(params["batch_size"]), list(params["fanouts"])

    tr_src, tr_dst, tr_ts = split_node_ids(run, "train", id_map)
    in_train = np.zeros(fs_all.size, dtype=bool)
    in_train[tr_src] = True
    in_train[tr_dst] = True

    # ---------------- training
    g = dgl.load_graphs(str(run / "graphs" / "train.bin"))[0][0]
    g_ts = g.edata["timestamp"].numpy()
    gs, gd = (x.numpy() for x in g.edges())
    assert g.num_edges() == tr_ts.size and np.array_equal(g_ts, tr_ts), "train graph != feature store"
    assert np.array_equal(gs, tr_src) and np.array_equal(gd, tr_dst), "train graph endpoints != edges_meta"
    bal = np.sort(np.load(run / "artifacts" / "balanced_train_indices.npy")).astype(np.int64)
    assert bal.min() >= 0 and bal.max() < g.num_edges(), "balanced indices are not local train EIDs"
    n_batches = int(np.ceil(bal.size / bs))
    starts = np.arange(0, bal.size, bs)
    batch_ts = np.maximum.reduceat(g_ts[bal], starts)
    bid = np.repeat(np.arange(n_batches), np.diff(np.append(starts, bal.size)))

    fired = np.zeros(n_batches, dtype=bool)
    if mode == NOVELTY_MODE_RECENT_WINDOW:
        method = "sampler_replay"
        t_e = batch_ts[bid].astype(np.float64)
        seed_flag = (flag_at(fs_all[gs[bal]], in_train[gs[bal]], t_e, mode, w_ms)
                     | flag_at(fs_all[gd[bal]], in_train[gd[bal]], t_e, mode, w_ms))
        fs_sorted = np.sort(fs_all[fs_all >= 0])
        cand = (np.searchsorted(fs_sorted, batch_ts, "right")
                - np.searchsorted(fs_sorted, batch_ts - w_ms, "left")) > 0
        sampler = TemporalNeighborSampler(fanouts=fanouts)
        seed_batch = np.zeros(n_batches, dtype=bool)
        np.logical_or.at(seed_batch, bid, seed_flag)
        for b in np.flatnonzero(cand):
            loc = torch.from_numpy(bal[b * bs:(b + 1) * bs])
            input_nodes, _, _ = sampler.sample_blocks(g, loc)
            st = nsm.get_batch_states(input_nodes.numpy(), float(batch_ts[b]))
            fired[b] = bool((st[:, NOVELTY_DIM] > 0).any())
        # every seed endpoint is an input node, so the replay can only add batches
        assert not (seed_batch & ~fired).any(), "replay missed a batch with a flagged seed endpoint"
        logger.info(f"  {cand.sum()} candidate batches replayed of {n_batches}")
    else:
        method = "by_construction_verified"
        assert nsm._is_train_node(np.unique(np.concatenate([gs, gd]))).all(), \
            "a training-graph node is outside the training-node set"
        seed_flag = np.zeros(bal.size, dtype=bool)

    row = dict(
        dataset=dataset, run=run.name, novelty_flag_rule=flag_rule_name(mode, w_ms),
        window_seconds=w_ms / 1000.0, batch_size=bs, fan_out=str(fanouts), train_method=method,
        train_flows=int(tr_ts.size), train_seed_flows=int(bal.size), train_batches=n_batches,
        train_batches_with_flag_set=int(fired.sum()),
        train_batches_with_flag_set_pct=100.0 * fired.mean(),
        train_longest_run_of_batches_without_flag=longest_zero_run(fired),
        train_seed_flows_with_flag_set=int(seed_flag.sum()),
        train_seed_flows_with_flag_set_pct=100.0 * seed_flag.mean(),
    )

    # ---------------- validation / test
    rng = np.random.default_rng(PARITY_SEED)
    for split in ("val", "test"):
        s, d, ts = split_node_ids(run, split, id_map)
        tf = ts.astype(np.float64)
        fsrc = flag_at(fs_all[s], in_train[s], tf, mode, w_ms)
        fdst = flag_at(fs_all[d], in_train[d], tf, mode, w_ms)
        # parity of flag_at against get_batch_states at each flow's own
        # timestamp (not the evaluator's batch-max time), flagged flows oversampled
        pick = np.concatenate([
            rng.choice(ts.size, min(PARITY_SAMPLE, ts.size), replace=False),
            rng.choice(np.flatnonzero(fsrc | fdst), min(PARITY_SAMPLE, int((fsrc | fdst).sum())),
                       replace=False),
        ])
        for i in pick:
            ref = nsm.get_batch_states(np.array([s[i], d[i]]), float(ts[i]))[:, NOVELTY_DIM] > 0
            assert ref[0] == fsrc[i] and ref[1] == fdst[i], f"{split} flow {i}: parity failure"
        any_flag = fsrc | fdst
        row.update({
            f"{split}_flows": int(ts.size),
            f"{split}_flows_with_flag_set": int(any_flag.sum()),
            f"{split}_flows_with_flag_set_pct": 100.0 * any_flag.mean(),
            f"{split}_endpoints_with_flag_set_pct": 100.0 * (fsrc.sum() + fdst.sum()) / (2 * ts.size),
            f"{split}_parity_checked_flows": int(pick.size),
        })
    seen = fs_all >= 0
    row.update(addresses_total=int(seen.sum()), addresses_in_training=int(in_train.sum()),
               addresses_never_in_training=int((seen & ~in_train).sum()))
    logger.info(f"  train: {row['train_batches_with_flag_set']}/{n_batches} batches "
                f"({row['train_batches_with_flag_set_pct']:.3f}%), longest run without "
                f"{row['train_longest_run_of_batches_without_flag']}; test flows flagged "
                f"{row['test_flows_with_flag_set']}/{row['test_flows']} "
                f"({row['test_flows_with_flag_set_pct']:.4f}%)")
    return row


def main() -> None:
    """Parse arguments, measure every run, write the CSV."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, help="DATASET=RUN_DIR, repeatable")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--out-name", default="novelty_firing_rate.csv")
    args = ap.parse_args()

    rows = []
    for spec in args.run:
        dataset, _, path = spec.partition("=")
        run = Path(path)
        if not run.is_absolute():
            run = ROOT / run
        rows.append(measure(dataset, run))
    out = Path(args.out_dir)
    if not out.is_absolute():
        out = ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / args.out_name, index=False, float_format="%.6g")
    logger.info(f"wrote {out / args.out_name}")


if __name__ == "__main__":
    main()
