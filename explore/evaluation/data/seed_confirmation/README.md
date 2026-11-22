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
