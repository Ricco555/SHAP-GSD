"""
Training loop with temporal balancing and early stopping.

Key invariants:
- Training EIDs are iterated sorted by timestamp, never shuffled
  (shuffle=False) — via _index_batches, which is either the DataLoader path
  or the compute.fast_index_loader contiguous-slice path; both preserve
  this ordering identically.
- TemporalNeighborSampler uses LOCAL edge IDs (DGL graph indices 0..n_edges-1).
- Edge features are fetched from FeatureStore using GLOBAL EIDs from g.edata[dgl.EID].
- NodeStateManager receives global node IDs from blocks[0].srcdata[dgl.NID].
- Early stopping on a configurable metric: "composite" (default), "minority_macro_f1",
  or "macro_f1". Composite = (1-α)×macro_f1 + α×minority_macro_f1 where minority
  classes are those with 0 < n_train < minority_class_threshold that are present
  in the validation split (see select_minority_indices and
  compute_selection_scores for the full convention).
- Class weights from the ORIGINAL unbalanced distribution.

Local vs global EID note:
  Training split: local_eid == global_eid (both 0..n_train-1, since EIDs are
  assigned in chronological order and training is the first split).
  Validation split: local_eid ∈ [0, n_val-1], global_eid ∈ [n_train, n_train+n_val-1].
  Always convert local → global via g.edata[dgl.EID] before accessing FeatureStore.
"""

import json
import logging
import time
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter
from typing import Callable, Iterator

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, TensorDataset

import dgl

from src.data.feature_store import FeatureStore
from src.model.node_state import NodeStateManager
from src.model.sage_model import EdgeAwareGraphSAGE, build_src_dst_pos
from src.model.temporal_sampler import TemporalNeighborSampler

logger = logging.getLogger(__name__)

# Fixed set of per-batch timing buckets. Using an explicit keyset (rather than
# arbitrary attribute names) means a typo'd bucket name raises KeyError loudly
# instead of silently accumulating into a dead attribute.
_TIMING_BUCKETS = ("sampling", "node_state", "gpu_step")


def select_minority_indices(
    train_label_counts: np.ndarray, threshold: int,
) -> tuple[list[int], list[int]]:
    """Global class ids of minority classes for the model-selection score.

    A minority class has ``0 < n_train < threshold``. A class with zero
    training flows is excluded: the model is never trained on it, so its F1
    is 0 under every configuration and epoch, and counting it would only drag
    the minority term toward 0 (e.g. ToN-IoT, whose only val-present minority
    classes are untrained, would score exactly 0.5 × macro_f1 again).

    Args:
        train_label_counts: Original (unbalanced) per-class training counts,
            length K, indexed by global class id.
        threshold: ``model.minority_class_threshold``.

    Returns:
        ``(minority_indices, untrained_indices)`` — the classes used for the
        minority term, and the zero-training-count classes excluded from it.
    """
    counts = [int(n) for n in np.asarray(train_label_counts).tolist()]
    minority = [i for i, n in enumerate(counts) if 0 < n < threshold]
    untrained = [i for i, n in enumerate(counts) if n == 0]
    return minority, untrained


def compute_selection_scores(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int,
    minority_indices: list[int],
    alpha: float,
) -> dict:
    """Validation scores used for model selection (early stopping and tuning).

    Class-index contract: ``per_class_f1`` always has length ``num_classes``
    and is indexed by GLOBAL class id, so ``per_class_f1[i]`` is class ``i``'s
    F1 even when some classes are absent from the validation split. (An
    unpinned ``f1_score(average=None)`` returns only the classes observed in
    ``y_true``/``y_pred``, and indexing that list by global id read the wrong
    classes, or none, on splits missing classes.)

    Conventions, matching ``src/model/evaluator.py``'s test-time metrics:

    - ``macro_f1`` averages over the classes present in ``y_true`` only; a
      class with no validation support is not evaluable and is excluded,
      not scored as 0, and a spurious prediction of an absent class does not
      add a 0 term either.
    - ``minority_macro_f1`` averages ``per_class_f1`` over the minority
      classes that are present in ``y_true``. If none is present (or no
      minority classes were configured), the minority term is undefined and
      falls back to ``macro_f1``, so the composite reduces to ``macro_f1``
      instead of being dragged toward 0 by classes it cannot measure.
    - ``composite_f1 = (1 - alpha) * macro_f1 + alpha * minority_macro_f1``.

    Args:
        y_true: Validation ground-truth class ids.
        y_pred: Validation predicted class ids.
        num_classes: Total number of classes K (the label-map size).
        minority_indices: Global class ids of minority classes, as returned by
            :func:`select_minority_indices` (0 < training count < threshold).
        alpha: Weight of the minority term in the composite.

    Returns:
        Dict with ``macro_f1``, ``minority_macro_f1``, ``composite_f1``,
        ``per_class_f1`` (list of length K), ``labels_present`` and
        ``minority_present`` (global ids used for the minority term).
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    labels_present = sorted(int(v) for v in np.unique(y_true))
    if labels_present:
        macro_f1 = float(f1_score(
            y_true, y_pred, labels=labels_present, average="macro", zero_division=0,
        ))
        per_class = f1_score(
            y_true, y_pred, labels=list(range(num_classes)), average=None,
            zero_division=0,
        ).tolist()
    else:
        macro_f1 = 0.0
        per_class = [0.0] * num_classes
    present = set(labels_present)
    minority_present = [int(i) for i in minority_indices if int(i) in present]
    if minority_present:
        minority_macro_f1 = float(np.mean([per_class[i] for i in minority_present]))
    else:
        minority_macro_f1 = macro_f1
    composite_f1 = (1.0 - alpha) * macro_f1 + alpha * minority_macro_f1
    return {
        "macro_f1": macro_f1,
        "minority_macro_f1": minority_macro_f1,
        "composite_f1": float(composite_f1),
        "per_class_f1": per_class,
        "labels_present": labels_present,
        "minority_present": minority_present,
    }


def _weighted_ce_sums(
    logits: torch.Tensor,
    labels: torch.Tensor,
    weight: torch.Tensor | None,
) -> tuple[float, float]:
    """Return ``(sum_i w[y_i]*l_i, sum_i w[y_i])`` for one batch.

    ``weight`` is the criterion's own class-weight tensor (``None`` means
    unit weights).  Sums are returned as Python floats (float64) so
    accumulating them across batches is independent of the batch split.
    A batch whose labels all have zero weight contributes ``(0.0, 0.0)``
    instead of the ``0/0 = NaN`` that ``reduction="mean"`` produces.
    """
    per_sample = F.cross_entropy(logits, labels, weight=weight, reduction="none")
    num = float(per_sample.double().sum().item())
    if weight is None:
        den = float(labels.numel())
    else:
        den = float(weight[labels].double().sum().item())
    return num, den


def _epoch_weighted_loss(num: float, den: float) -> float:
    """Epoch weighted CE ``num / den``; NaN (with a warning) if ``den == 0``.

    ``den == 0`` means every validation label belongs to a class with zero
    class weight, so the weighted loss is undefined.  NaN is returned
    rather than ``0.0`` (which would read as a perfect model).  Division is
    never executed when ``den == 0``; no epsilon.
    """
    if den > 0.0:
        return num / den
    logger.warning(
        "Validation loss undefined: the validation split has zero total "
        "class weight (every validation label belongs to a class with no "
        "training support); reporting val_loss=NaN."
    )
    return float("nan")


class _BatchTimer:
    """Opt-in per-batch wall-clock timer for the training/eval loop.

    Instrumentation required by ``specs/20_vectorized_optimization.md`` §5 to
    quantify how much each vectorization optimization recovers, split into
    three per-batch buckets (sampling, node_state, gpu_step) plus an ``other``
    remainder.  §5 frames this as a one-time BEFORE/AFTER measurement tool, not
    an always-on cost — so it is gated behind an ``enabled`` flag.

    When ``enabled`` is ``False`` every method is a near-zero-cost no-op: no
    ``perf_counter`` calls, no ``cuda.synchronize`` calls, and no summary log
    line.  This matters because timing the GPU step requires bracketing it with
    two ``cuda.synchronize()`` calls, each of which blocks the CPU on every
    batch — a real per-batch latency tax that routine (non-profiling) runs must
    not pay.  Skipping the syncs cannot change any computed value: sync only
    blocks the host thread, and ``loss.item()`` forces the needed sync anyway.

    When ``enabled`` is ``True`` it reproduces the exact §5 behavior: all three
    timers, both GPU-step syncs, and the per-epoch summary line.
    """

    def __init__(self, enabled: bool, cuda_sync: Callable[[], None]) -> None:
        """
        Args:
            enabled:   if False, all timing/sync/logging is skipped entirely.
            cuda_sync: callable that synchronizes CUDA (no-op on CPU); invoked
                       only around the GPU step and only when ``enabled``.
        """
        self.enabled = enabled
        self._cuda_sync = cuda_sync
        self.buckets: dict[str, float] = {name: 0.0 for name in _TIMING_BUCKETS}
        self.total_batch: float = 0.0

    @contextmanager
    def batch(self) -> Iterator[None]:
        """Time a full batch (accumulates into ``total_batch``)."""
        if not self.enabled:
            yield
            return
        t0 = perf_counter()
        try:
            yield
        finally:
            self.total_batch += perf_counter() - t0

    @contextmanager
    def section(self, name: str) -> Iterator[None]:
        """Time a CPU section, accumulating into bucket ``name``."""
        if not self.enabled:
            yield
            return
        t0 = perf_counter()
        try:
            yield
        finally:
            self.buckets[name] += perf_counter() - t0

    @contextmanager
    def gpu_section(self) -> Iterator[None]:
        """Time the GPU step, bracketed by CUDA syncs (accumulates ``gpu_step``)."""
        if not self.enabled:
            yield
            return
        self._cuda_sync()
        t0 = perf_counter()
        try:
            yield
        finally:
            self._cuda_sync()
            self.buckets["gpu_step"] += perf_counter() - t0

    def log_summary(self, label: str, n_batches: int) -> None:
        """Emit the per-epoch timing summary (no-op when disabled)."""
        if not self.enabled:
            return
        bucketed = sum(self.buckets.values())
        other = self.total_batch - bucketed
        logger.info(
            "  %s timing: sampling=%.1fs  node_state=%.1fs  "
            "gpu_step=%.1fs  other=%.1fs  (total=%.1fs, %d batches)",
            label,
            self.buckets["sampling"],
            self.buckets["node_state"],
            self.buckets["gpu_step"],
            other,
            self.total_batch,
            n_batches,
        )


class Trainer:
    """Full training loop for EdgeAwareGraphSAGE."""

    def __init__(
        self,
        model: EdgeAwareGraphSAGE,
        g_train: dgl.DGLGraph,
        g_val: dgl.DGLGraph,
        fs_train: FeatureStore,
        fs_val: FeatureStore,
        nsm: NodeStateManager,
        cfg: dict,
        device: torch.device,
    ) -> None:
        """
        Args:
            model:        EdgeAwareGraphSAGE instance (already on device).
            g_train:      training split DGL graph.
            g_val:        validation split DGL graph.
            fs_train:     FeatureStore for training split.
            fs_val:       FeatureStore for validation split.
            nsm:          NodeStateManager (pre-built snapshots).
            cfg:          merged config dict (uses cfg['model'] sub-dict).
            device:       torch device.
        """
        self.model    = model
        self.g_train  = g_train
        self.g_val    = g_val
        self.fs_train = fs_train
        self.fs_val   = fs_val
        self.nsm      = nsm
        self.cfg      = cfg
        self.device   = device

        m = cfg["model"]
        self.batch_size  = m["batch_size"]
        self.max_epochs  = m["max_epochs"]
        self.patience    = m["patience"]
        self.fanouts     = m["fanouts"]

        # DataLoader parallelism/pinning knobs — pure performance tuning, no
        # effect on any computed value (only how index batches are fetched).
        c = cfg.get("compute", {})
        self.num_workers = int(c.get("num_workers", 0))
        self.pin_memory  = bool(c.get("pin_memory", False))

        # Opt-in per-batch overhead removals — both default-off, no effect on
        # any computed value, only on how/where an equivalent computation
        # happens. See `_index_batches` and the `cpu_src_dst_pos` branches in
        # `_run_epoch`/`_evaluate` for the exact equivalence argument.
        #   fast_index_loader: iterate EIDs via contiguous tensor slices
        #     instead of DataLoader(TensorDataset(...)), avoiding the default
        #     collate's per-element aten::select/unsqueeze + torch.stack cost.
        #   cpu_src_dst_pos: call build_src_dst_pos on the CPU-resident block
        #     node IDs before blocks.to(device), instead of after, avoiding a
        #     device->host sync from build_src_dst_pos's internal .tolist().
        self.fast_index_loader = bool(c.get("fast_index_loader", False))
        self.cpu_src_dst_pos   = bool(c.get("cpu_src_dst_pos", False))

        # Opt-in per-batch timing instrumentation (spec 20 §5). This is a
        # debug/profiling switch with a safe default-off, NOT a tunable
        # hyperparameter — the same justification spec 19 gave for
        # TemporalNeighborSampler's `deterministic` flag. Default-off so
        # absent-key configs need no edit and routine runs pay zero
        # cuda.synchronize() latency; flip to True in config to profile.
        self.profile_timing = bool(m.get("profile_timing", False))

        self.optimizer = torch.optim.Adam(
            model.parameters(),
            lr=m["learning_rate"],
            weight_decay=m.get("weight_decay", 1e-4),
        )
        self.sampler = TemporalNeighborSampler(fanouts=self.fanouts)

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def train(
        self,
        balanced_train_eids: np.ndarray,
        class_weights: torch.Tensor,
        output_dir: Path,
        seed: int = 42,
        train_label_counts: np.ndarray | None = None,
    ) -> dict:
        """Run the training loop and return training curves.

        Args:
            balanced_train_eids:  global EIDs for training (= local EIDs for
                the training split since it starts at EID 0).  Must be
                sortable by timestamp to satisfy shuffle=False invariant.
            class_weights:        float32 tensor (num_classes,) from original distribution.
            output_dir:           directory for best checkpoint and training_curves.json.
            seed:                 random seed for reproducibility.
            train_label_counts:   int array (num_classes,) of original (unbalanced)
                training sample counts per class.  Required for "composite" and
                "minority_macro_f1" early stopping metrics; ignored for "macro_f1".

        Returns:
            dict with keys: 'train_loss', 'val_loss', 'val_macro_f1',
                            'val_minority_macro_f1', 'val_composite_f1',
                            'val_per_class_f1', 'epoch_times', 'best_epoch'.
        """
        torch.manual_seed(seed)
        np.random.seed(seed)

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        m = self.cfg["model"]
        stopping_metric    = m.get("early_stopping_metric", "macro_f1")
        minority_threshold = m.get("minority_class_threshold", 5000)
        alpha              = float(m.get("composite_minority_weight", 0.5))

        # Total class count K, for global-id-indexed per-class F1.
        num_classes = (
            len(train_label_counts) if train_label_counts is not None
            else int(m["num_classes"])
        )

        # Identify minority class indices once — stable across epochs.
        minority_indices: list[int] = []
        if train_label_counts is not None and stopping_metric != "macro_f1":
            minority_indices, untrained = select_minority_indices(
                train_label_counts, minority_threshold,
            )
            logger.info(
                "Early stopping metric: %s  α=%.2f  "
                "minority classes (0<n<%d): %s",
                stopping_metric, alpha, minority_threshold, minority_indices,
            )
            if untrained:
                logger.warning(
                    "Classes with zero training flows excluded from the "
                    "minority term (untrainable, F1 fixed at 0): %s", untrained,
                )
        else:
            logger.info("Early stopping metric: %s", stopping_metric)

        criterion = nn.CrossEntropyLoss(weight=class_weights.to(self.device))

        # For training split: global_eid == local_eid (both 0-indexed from 0).
        # Sort ascending so TemporalNeighborSampler's non-decreasing assertion holds.
        balanced_sorted = np.sort(balanced_train_eids)

        curves: dict = {
            "train_loss":            [],
            "val_loss":              [],
            "val_macro_f1":          [],
            "val_minority_macro_f1": [],
            "val_composite_f1":      [],
            "val_per_class_f1":      [],
            "epoch_times":           [],
            "best_epoch":            -1,
        }

        best_score = -1.0
        no_improve = 0

        for epoch in range(1, self.max_epochs + 1):
            t0 = time.time()

            train_loss = self._run_epoch(
                g=self.g_train,
                fs=self.fs_train,
                local_eids=balanced_sorted,
                criterion=criterion,
                is_train=True,
            )

            val_loss, y_true_val, y_pred_val = self._evaluate(criterion)

            # Macro, minority and composite metrics (global class-id indexing).
            scores = compute_selection_scores(
                y_true_val, y_pred_val, num_classes, minority_indices, alpha,
            )
            val_macro_f1      = scores["macro_f1"]
            minority_macro_f1 = scores["minority_macro_f1"]
            composite_f1      = scores["composite_f1"]
            val_per_class     = scores["per_class_f1"]
            if epoch == 1 and minority_indices:
                absent = sorted(set(minority_indices) - set(scores["minority_present"]))
                if absent:
                    logger.warning(
                        "Minority classes absent from the validation split "
                        "(excluded from minority_macro_f1): %s; minority term "
                        "uses %s%s",
                        absent, scores["minority_present"],
                        "" if scores["minority_present"]
                        else " -> none present, falls back to macro_f1",
                    )

            if stopping_metric == "composite":
                score = composite_f1
            elif stopping_metric == "minority_macro_f1":
                score = minority_macro_f1
            else:
                score = val_macro_f1

            elapsed = time.time() - t0
            curves["train_loss"].append(float(train_loss))
            curves["val_loss"].append(float(val_loss))
            curves["val_macro_f1"].append(float(val_macro_f1))
            curves["val_minority_macro_f1"].append(float(minority_macro_f1))
            curves["val_composite_f1"].append(float(composite_f1))
            curves["val_per_class_f1"].append(val_per_class)
            curves["epoch_times"].append(float(elapsed))

            logger.info(
                "Epoch %3d/%d  train_loss=%.4f  val_loss=%.4f  "
                "macro_f1=%.4f  minority_f1=%.4f  composite=%.4f  %.1fs",
                epoch, self.max_epochs, train_loss, val_loss,
                val_macro_f1, minority_macro_f1, composite_f1, elapsed,
            )

            if score > best_score + 1e-5:
                best_score = score
                no_improve = 0
                curves["best_epoch"] = epoch
                ckpt = output_dir / "best_model.pt"
                torch.save(self.model.state_dict(), ckpt)
                logger.info(
                    "  → new best %s=%.4f  (macro_f1=%.4f  minority_f1=%.4f), saved %s",
                    stopping_metric, best_score, val_macro_f1, minority_macro_f1, ckpt,
                )
            else:
                no_improve += 1
                if no_improve >= self.patience:
                    logger.info(
                        "Early stopping at epoch %d "
                        "(no improvement for %d epochs)",
                        epoch, self.patience,
                    )
                    break

        curves_path = output_dir / "training_curves.json"
        with open(curves_path, "w") as f:
            json.dump(curves, f, indent=2)
        logger.info(
            "Training done. best_epoch=%d, best_%s=%.4f",
            curves["best_epoch"], stopping_metric, best_score,
        )
        return curves

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _index_batches(self, local_eids: np.ndarray) -> Iterator[torch.Tensor]:
        """Yield per-batch int64 local-EID tensors over ``local_eids``.

        Two interchangeable implementations selected by
        ``compute.fast_index_loader``; both yield exactly the same tensors,
        in the same order, with the same final short batch (``drop_last``
        is always ``False``, and training never shuffles — see the
        ``shuffle=False`` invariant documented at this module's top):

        * ``False`` (default): ``DataLoader(TensorDataset(...), shuffle=False)``
          — the historical path, unchanged.
        * ``True``: contiguous slices of the same tensor, avoiding the
          default collate's per-element ``__getitem__``/``torch.stack``
          overhead, which is pure waste here since the dataset is a single
          1-D index tensor.

        Args:
            local_eids: int64 array of local edge IDs, already sorted
                ascending (training) or already in the graph's natural
                0..n-1 order (validation).

        Yields:
            int64 tensor of shape ``(batch_size,)`` (the last one may be
            shorter).
        """
        eids_t = torch.from_numpy(local_eids)
        if self.fast_index_loader:
            # .clone() deliberately: a bare slice would be a VIEW into
            # eids_t (which shares storage with the caller's numpy array,
            # itself often reused across every epoch — see train()'s
            # balanced_sorted). The DataLoader path always yields a fresh
            # tensor via default_collate's torch.stack, so cloning here
            # preserves that same "no aliasing" contract, not just the same
            # values, at negligible cost relative to the collate overhead
            # this flag removes.
            n = eids_t.shape[0]
            for i in range(0, n, self.batch_size):
                yield eids_t[i:i + self.batch_size].long().clone()
            return

        loader = DataLoader(
            TensorDataset(eids_t),
            batch_size=self.batch_size,
            shuffle=False,   # INVARIANT: must remain False
            drop_last=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
        )
        for (batch_local_t,) in loader:
            yield batch_local_t.long()

    def _cuda_sync(self) -> None:
        """Synchronize CUDA before/after GPU timing; no-op on CPU devices."""
        if self.device.type == "cuda":
            torch.cuda.synchronize()

    def _run_epoch(
        self,
        g: dgl.DGLGraph,
        fs: FeatureStore,
        local_eids: np.ndarray,
        criterion: nn.CrossEntropyLoss,
        is_train: bool,
    ) -> float:
        """Run one epoch over local_eids (DGL local edge indices). Return mean loss."""
        self.model.train(is_train)
        total_loss = 0.0
        n_batches  = 0

        timer = _BatchTimer(self.profile_timing, self._cuda_sync)

        ctx = torch.enable_grad() if is_train else torch.no_grad()
        with ctx:
            for batch_local in self._index_batches(local_eids):
                with timer.batch():
                    with timer.section("sampling"):
                        input_nodes, seed_local, blocks = self.sampler.sample_blocks(
                            g, batch_local
                        )

                    # When enabled, resolve src/dst positions from the
                    # still-CPU-resident block node IDs before the blocks
                    # move to device — build_src_dst_pos's .tolist() forces
                    # a device->host sync when the tensor is CUDA-resident.
                    src_pos = dst_pos = None
                    if self.cpu_src_dst_pos:
                        src_pos, dst_pos = build_src_dst_pos(
                            g, seed_local, blocks[-1].dstdata[dgl.NID]
                        )

                    blocks = [b.to(self.device) for b in blocks]

                    # Node features from NodeStateManager (global node IDs)
                    batch_ts = float(g.edata["timestamp"][batch_local].max().item())
                    with timer.section("node_state"):
                        batch_states = self.nsm.get_batch_states(
                            input_nodes.numpy(), batch_ts
                        )
                    node_feats = torch.from_numpy(batch_states).float().to(self.device)

                    # Edge features via GLOBAL EIDs (seed_local == seed_global for train)
                    global_eids = g.edata[dgl.EID][seed_local].numpy()
                    edge_feats = torch.from_numpy(
                        fs.get_batch(global_eids)
                    ).float().to(self.device)

                    # Positions in last-block output for edge classification
                    if src_pos is None:
                        seed_nodes = blocks[-1].dstdata[dgl.NID]
                        src_pos, dst_pos = build_src_dst_pos(g, seed_local, seed_nodes)
                    src_pos = src_pos.to(self.device)
                    dst_pos = dst_pos.to(self.device)

                    labels = torch.from_numpy(
                        fs.get_labels_batch(global_eids)
                    ).long().to(self.device)

                    with timer.gpu_section():
                        logits = self.model(
                            blocks, node_feats, edge_feats, src_pos, dst_pos
                        )
                        loss = criterion(logits, labels)

                        if is_train:
                            self.optimizer.zero_grad()
                            loss.backward()
                            self.optimizer.step()

                    total_loss += float(loss.item())
                    n_batches  += 1

        timer.log_summary("train" if is_train else "eval", n_batches)

        return total_loss / max(n_batches, 1)

    def _evaluate(
        self,
        criterion: nn.CrossEntropyLoss,
    ) -> tuple[float, np.ndarray, np.ndarray]:
        """Evaluate on val split. Returns (val_loss, y_true, y_pred).

        ``val_loss`` is the epoch-level class-weighted CE
        ``sum(w[y]*l)/sum(w[y])`` over the whole val split (NaN if the total
        weight is 0).

        Selection scores are computed from these by
        :func:`compute_selection_scores`, which pins the global class space.
        """
        self.model.eval()
        loss_num    = 0.0
        loss_den    = 0.0
        n_batches   = 0
        all_preds:  list[int] = []
        all_labels: list[int] = []

        timer = _BatchTimer(self.profile_timing, self._cuda_sync)

        # Use LOCAL edge IDs for the val graph (0..n_val-1)
        local_val_eids = np.arange(self.g_val.num_edges(), dtype=np.int64)

        with torch.no_grad():
            for batch_local in self._index_batches(local_val_eids):
                with timer.batch():
                    with timer.section("sampling"):
                        input_nodes, seed_local, blocks = self.sampler.sample_blocks(
                            self.g_val, batch_local
                        )

                    src_pos = dst_pos = None
                    if self.cpu_src_dst_pos:
                        src_pos, dst_pos = build_src_dst_pos(
                            self.g_val, seed_local, blocks[-1].dstdata[dgl.NID]
                        )

                    blocks = [b.to(self.device) for b in blocks]

                    batch_ts = float(
                        self.g_val.edata["timestamp"][batch_local].max().item()
                    )
                    with timer.section("node_state"):
                        batch_states = self.nsm.get_batch_states(
                            input_nodes.numpy(), batch_ts
                        )
                    node_feats = torch.from_numpy(batch_states).float().to(self.device)

                    global_eids = self.g_val.edata[dgl.EID][seed_local].numpy()
                    edge_feats = torch.from_numpy(
                        self.fs_val.get_batch(global_eids)
                    ).float().to(self.device)

                    if src_pos is None:
                        seed_nodes = blocks[-1].dstdata[dgl.NID]
                        src_pos, dst_pos = build_src_dst_pos(
                            self.g_val, seed_local, seed_nodes
                        )
                    src_pos = src_pos.to(self.device)
                    dst_pos = dst_pos.to(self.device)

                    labels_np = self.fs_val.get_labels_batch(global_eids)
                    labels = torch.from_numpy(labels_np).long().to(self.device)

                    with timer.gpu_section():
                        logits = self.model(
                            blocks, node_feats, edge_feats, src_pos, dst_pos
                        )

                    b_num, b_den = _weighted_ce_sums(logits, labels, criterion.weight)
                    loss_num  += b_num
                    loss_den  += b_den
                    n_batches += 1

                    all_preds.extend(logits.argmax(dim=1).cpu().numpy().tolist())
                    all_labels.extend(labels_np.tolist())

        timer.log_summary("val", n_batches)

        val_loss   = _epoch_weighted_loss(loss_num, loss_den)
        y_true     = np.array(all_labels)
        y_pred     = np.array(all_preds)

        return val_loss, y_true, y_pred
