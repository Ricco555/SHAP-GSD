# Seed-confirmation test metrics, NF-UNSW-NB15-v3

Five test-split evaluations of the adopted NF-UNSW-NB15-v3 configuration. All
five use the same data split, preprocessing, class weights and tuned
hyperparameters. Only the model-initialisation seed differs:
`reproducibility.model_seed` = 90, 91, 92, 93, 94.

| File | `model_seed` | Macro-F1 |
|---|---|---|
| `seed90_metrics.json` | 90 | 0.4727 |
| `seed91_metrics.json` | 91 | 0.4580 |
| `seed92_metrics.json` | 92 | 0.4818 |
| `seed93_metrics.json` | 93 | 0.4640 |
| `seed94_metrics.json` | 94 | 0.4654 |

Seed 90 is the checkpoint of the current production NF-UNSW-NB15-v3 run.

## Source

These are the 5-seed confirmation runs of the adopted configuration, run on
the SRCE Supek HPC cluster (one GPU per job on the cluster's GPU queue) on
2026-08-01. Each run
trained the model with `scripts/04_train.py` and evaluated it on the test
split with `scripts/05_evaluate.py`. The files here are byte-identical copies
of each run's `artifacts/evaluation/metrics.json`.

Seed 90 uses the same trained model as the production run directory
`runs/nf_unsw_nb15_v3/`, which the pipeline creates and git does not track.
Its checkpoint sha256 is `71e8060f3dc3ed7d…`. A later local re-run of
`scripts/05_evaluate.py` added four descriptive keys to the production
`metrics.json`: `macro_f1_convention`, `n_classes_total`,
`n_classes_present_in_test` and `classes_absent_from_test`. Every value the
two files share is identical.

| `model_seed` | PBS job | `best_model.pt` sha256 | `metrics.json` sha256 |
|---|---|---|---|
| 90 | 1008423 | `71e8060f3dc3ed7d2856b812c9d29b193dc6132addf6931ecf4c5dad46b3309b` | `5740fa1e012f0d9645b47f1759820339e8cd88b65c7930380032bde8766977d0` |
| 91 | 1008428 | `ae482970a78440be03c6be5780913a896cba133884ae425d4f1087c8354127c7` | `f0101bdc15e7480a61a9971fd54fac92541b0f20845191e31b9740d3f7031a01` |
| 92 | 1008429 | `4cd22a5b3446a569f37848196845f48b3c50c287cec4f256b9b8194d424e31d0` | `2712e1dab27ff3ece7bf76b945f5b359328c43e16ca6fed9a4694906a13f30bb` |
| 93 | 1008430 | `7cf1a0a6d0c92dfc5fa22d14fa91f388f4d88546debb277348f346f382448c2d` | `4454f4af80cea2b685efdbb645b200045db7a359082efa23bfec8ee0cf8dda52` |
| 94 | 1008431 | `d9a44ed0f249db6dc46b35b257d214f9bfcce94716117d54eac49d612ea29127` | `aa53fa4346d907233d5dd562b98485465e3816400ea35ddd9e4a0b44f2f0a90a` |

## Configuration

The cluster runs used a config named `experiment_nf_unsw_nb15_v3_r3_s2.yaml`
and four per-seed copies of it. None of these files is in this repository.
Apart from comments, the base file matches the tracked
`configs/experiment_nf_unsw_nb15_v3.yaml` except in two keys:

- `data.csv_path`, which points to the cluster's copy of `NF-UNSW-NB15-v3.csv`;
- `run.dir`.

The per-seed copies change only `reproducibility.model_seed` and `run.dir`.
The settings that matter are:

- Chronological split: `data.train_frac: 0.644821`, `data.val_frac: 0.174783`.
- Balancer:
  - no physical oversampling (`min_class_ratio: 0.0`);
  - effective-number class reweighting (`class_weight_method: effective_num`,
    `effective_num_beta: 0.9999`, no clamp);
  - weights computed from the original, unbalanced training distribution.
- Early stopping: `composite` metric, `minority_class_threshold: 5000`,
  `composite_minority_weight: 0.5`, `patience: 20`.
- Hyperparameters: the tuned values, reused unchanged for every seed with no
  re-tuning:
  - `fanouts [25, 15]`, `hidden_size 128`, `num_layers 2`, `aggregator mean`;
  - `dropout 0.1`, `batch_size 1024`, `learning_rate 0.001`;
  - `weight_decay 0.0001`, `max_epochs 50`.
- Seeds 91-94 reused the preprocessing and graph-construction outputs of the
  seed-90 run. These are the feature store, graphs, node-state snapshots,
  transformers, label map, split indices, balanced training indices and class
  weights. Only training and evaluation were repeated.

## Code version

The job manifests do not record a code commit. The most recent full-code
archive on the cluster dated before these runs is for commit `0512048`
(v2.2.10, 2026-07-29). Three training-related commits from 2026-08-01, made before the
runs started, may or may not have been on the cluster when they ran:

- `5f3375d`, opt-in data-loader flags `compute.fast_index_loader` and
  `compute.cpu_src_dst_pos`. Both default to `false` and neither config sets
  them.
- `e2a215b` and `2416e83`, Phase-3 grid sharding. Phase 3 did not run in these
  jobs.

## File format

Each file holds:

- `accuracy`, `macro_f1`, `weighted_f1` and `n_test_edges` (424,040);
- `per_class`: for each of the 10 classes, `precision`, `recall`, `f1` and
  `support`.

Macro-F1 averages over all 10 classes. Every class has test support.

## Feature-group SHAP for seeds 91-94

Seeds 91-94 were re-explained with feature-group SHAP (phi_F) only, on the
same flows as the production run. The temporal-neighbourhood (phi_T) and
node-novelty (phi_N) granularities were not computed. These outputs are not
distributed with this repository; they live in the pipeline's untracked run
directories, `runs/nf_unsw_nb15_v3_s2_seed91/` to `runs/nf_unsw_nb15_v3_s2_seed94/`.

### Checkpoints

The four checkpoints were copied from the cluster run directories of jobs
1008428-1008431, together with each run's `best_params.json`,
`tuning/best_params.json` and `evaluation/metrics.json`. Before use, every
`best_model.pt`, `metrics.json` and `tuning/best_params.json` was checked
against the sha256 its job manifest recorded. The checkpoint and metrics
hashes are in the table above; the tuned-parameter file's is
`88cca6f122ac9e4b1d94810e40166d71d11ab5bcdce7b4914b222c32c9d43cc9`, the same
for all four seeds. Every `metrics.json` was also checked against the copy in
this folder. All matched. Nothing was
retrained.

### Gate: local re-evaluation

Each seed's run directory reuses the production run's preprocessing and
graph-construction outputs. These are the feature store, graphs, node-state
snapshots, transformers, label map, split indices and class weights. Only
`best_model.pt` and its `best_params.json` differ.

Before explaining, each checkpoint was re-evaluated locally with
`scripts/05_evaluate.py` against these inputs and compared with this folder's
`seed9x_metrics.json`. The gate required every per-class recall within 0.005
and macro-F1 within 0.002. All four seeds passed.

| `model_seed` | max \|Δ recall\| (class) | \|Δ macro-F1\| |
|---|---|---|
| 91 | 5.7e-4 (DoS) | 4.7e-5 |
| 92 | 7.8e-5 (Exploits) | 1.9e-5 |
| 93 | 2.6e-6 (Benign) | 2.4e-6 |
| 94 | 1.6e-4 (Exploits) | 6.5e-8 |

The differences are not exactly zero. The local evaluation ran on a different
GPU from the cluster's, and GPU floating-point results are not bit-identical
across devices. The largest difference, for seed 91 DoS, is 1 test flow out of
1,752.

### Explanation settings

The script is `scripts/06f_explain_feature_only.py`. It mirrors the production
Phase 6 run (`scripts/06_explain.py`, default `configs/default.yaml` explainer
settings), except that it computes phi_F only:

- `n_per_class` 200, so 1,846 flows: 200 for each of 9 classes and all 46
  Worms test flows.
- Flow selection uses `explain_stratified` with `reproducibility.coalition_seed`
  123. Flows are drawn by ground-truth test label, never by model output, so
  the sample does not depend on the checkpoint.
- `explainer.feature_nsamples` 2048, KernelSHAP with `l1_reg=False`.
- Class-conditional background: the production run's cached
  `artifacts/background_features.npy`, reused rather than recomputed. It was
  computed from the training split with `reproducibility.background_seed` 456.
- KernelSHAP's coalition draws use numpy's global random state. That state is
  never seeded, exactly as in the production Phase 6 run. phi_F values
  therefore carry KernelSHAP Monte Carlo noise, as the production values do,
  and are not bit-reproducible.

### Output format

There is one JSON file per flow, with the same keys as the production Phase 6
output. These fields are filled exactly as in production:

- `edge_id`, `true_label`, `predicted_label`, `predicted_proba`;
- `feature_group_names`, `feature_group_shap`;
- `n_degenerate_feature_players`, `degenerate_feature_groups`;
- `f_baseline_feature`, `f_logit_feature`, `runtime_feature_s`.

These phi_T / phi_N fields are kept as keys but left empty:

- as `[]`: `neighbor_edge_ids`, `neighbor_timestamps`, `neighbor_shap`,
  `node_ids`, `node_shap`, `subgraph_edge_ids`, `subgraph_shap_weights`;
- as `null`: `src_novelty_shap`, `dst_novelty_shap`,
  `n_degenerate_novelty_players`, `n_dummy_novelty_players`,
  `f_baseline_temporal`, `f_logit_temporal`, `f_baseline_node`,
  `f_logit_node`, `runtime_temporal_s`, `runtime_node_s`.

`runtime_s` covers subgraph sampling, the forward pass and phi_F only.

Each run also writes `outputs/metrics/feature_only_run.json`. It records the
checkpoint and background sha256, the settings, the failed-flow count and the
per-class edge-id comparison against the production run.

### Run checks

All four seeds explained 1,846 of 1,846 flows, with no failed flow. For every
class, the explained edge-id set equals the production run's set exactly
(200 per class, 46 for Worms). Every flow's `true_label` and
`feature_group_names` equal the production values for the same `edge_id`. The
production run directory was unchanged afterwards: it had the same file
listing, sizes and modification times, and the same sha256 for every file
under 2 MiB. Each seed's phi_F pass took about 19 minutes on one local GPU,
about 0.6 s per flow.

## Released per-flow phi_F for all seeds: `phi_f_by_seed_unsw_nb15.csv.gz`

The explanation folders of the individual runs are not distributed. This file
carries the per-flow feature-group SHAP values of every run, so the inter-seed
Stability statistic, the between-seed ranking agreement and the per-seed rank
coherence can be rebuilt from a checkout alone. It is written by
`scripts/seed_phi_f_csv.py`; rebuilding it from the same run
directories gives byte-identical output.

### Format

Gzip-compressed CSV, 11,076 rows (6 runs × 1,846 flows) and 54 columns:

| Column | Content |
|---|---|
| `run` | `seed90`, `seed91` … `seed94`, `seed90_featonly` |
| `model_seed` | training seed of the checkpoint that was explained (90 for both seed-90 runs) |
| `class_name` | ground-truth class of the flow |
| `edge_id` | global edge id of the explained test flow |
| `true_label`, `predicted_label` | class ids, as in `label_map.json` |
| 48 feature-group columns | `feature_group_shap` of that flow, one column per group, in the explanation output's `feature_group_names` order |

Values are written with shortest round-trip (`repr`) precision, so they read
back bit-identically (for example with pandas,
`pd.read_csv(path, float_precision="round_trip")`). Every run covers the
same 1,846 flows: the 200-per-class stratified sample (46 for Worms) that is
drawn by ground-truth label with `coalition_seed` 123 and does not depend on
the model.

### How each run was produced

| `run` | Checkpoint | Explainer | Code |
|---|---|---|---|
| `seed90` | production checkpoint (seed 90) | full Phase 6, `scripts/06_explain.py` (all three granularities; only phi_F is exported) | production run; Phase 6-8 refresh with the degenerate-group guards |
| `seed91` … `seed94` | checkpoints above (seeds 91-94) | `scripts/06f_explain_feature_only.py` | commit `94f5e07` |
| `seed90_featonly` | production checkpoint (seed 90) | `scripts/06f_explain_feature_only.py` | commit `94f5e07` (byte-identical file in later commits) |

All runs use `feature_nsamples` 2048, the cached class-conditional background
from the training split and unseeded KernelSHAP coalition draws, as in
production.

### The seed-90 control

Seed 90, the production checkpoint, is the outlier among the five seeds on
global coherence, and it is the only seed explained with the full Phase 6
script rather than the phi_F-only wrapper. The control re-explains the same
seed-90 checkpoint with the phi_F-only wrapper on the same flows, to rule out
the script as the cause. `scripts/seed90_control_compare.py` scores
both runs through the unchanged global-coherence path (per-class aggregation,
expected-rank encoding, Benjamini-Hochberg correction within the dataset) and
writes `seed90_control_comparison.csv`:

- every scored class's rank correlation against the expected feature profile
  is within 0.005 of production (largest difference 0.0046), and the
  corrected-p verdict at 0.05 is the same for all eight scored classes;
- the class-mean |phi_F| rankings agree at Spearman 0.997-1.000 per class, and
  the median per-flow Pearson correlation is at least 0.9987 in every class.

The two scripts therefore agree up to KernelSHAP sampling noise, and the
inter-seed differences are not an artefact of the explainer script.
