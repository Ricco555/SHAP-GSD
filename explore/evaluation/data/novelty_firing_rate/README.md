# Endpoint-novelty firing rate, four NetFlow-v3 datasets

Node-state dimension 1 is the endpoint-novelty flag. Its rule depends on the
run's `novelty_mode` setting, and the CSV names the rule as the companion
evaluation article does (column `novelty_flag_rule`):

- `first_seen_within_60s` (`novelty_mode: recent_window`; NF-UNSW-NB15-v3,
  NF-BoT-IoT-v3): set when the endpoint's first appearance lies within the
  60 s before the query time.
- `not_seen_in_training_split` (`novelty_mode: unseen_in_training`;
  NF-ToN-IoT-v3, NF-CSE-CIC-IDS2018-v3): set when the endpoint never appears
  in the training split.

This folder records how often the flag is set while the model trains, and how
often it is set on validation and test flows.

Produced by `scripts/novelty_firing_rate.py` (release v2.2.25), with:

```
python scripts/novelty_firing_rate.py \
    --run NF-UNSW-NB15-v3=runs/nf_unsw_nb15_v3 \
    --run NF-BoT-IoT-v3=runs/nf_bot_iot_v3 \
    --run NF-BoT-IoT-v3=runs/nf_bot_iot_v3_selfix \
    --run NF-ToN-IoT-v3=runs/nf_ton_iot_v3 \
    --run NF-ToN-IoT-v3=runs/nf_ton_iot_v3_selfix \
    --run NF-CSE-CIC-IDS2018-v3=runs/nf_cicids2018_v3 \
    --run NF-CSE-CIC-IDS2018-v3=runs/nf_cicids2018_v3_selfix \
    --out-dir explore/evaluation/data/novelty_firing_rate
```

The `_selfix` runs are the models retrained after the model-selection fix of
v2.2.19/v2.2.20. They share their base run's split, graphs, node states and
balanced training indices, so every row of a dataset has the same validation
and test figures. The training figures differ only where the batch size
differs (NF-CSE-CIC-IDS2018-v3: 1,024 before the fix, 512 after). CPU, torch
2.11.0, DGL 2.5. Nothing is written to the run directories.

Provenance of the training inputs. For the three `_selfix` runs, the balanced
training indices, training graph, training timestamps and node-state metadata
replayed here are byte-identical (sha256) to the cluster copies those models
were trained on. For `nf_unsw_nb15_v3` and `nf_bot_iot_v3` these inputs were
regenerated after the models were trained; for those two rows
the training figures are a replay on the run's current artifacts.

## Method

**Training.** Batches are rebuilt as the trainer builds them: the sorted
balanced training indices in chunks of the run's `batch_size`, every input
node's state queried at the batch's latest flow timestamp.

- `recent_window`: the production temporal neighbour sampler is replayed. It
  is deterministic (each batch's draw is seeded from its seed edge IDs), so the
  sampled blocks are the ones the model saw in every epoch. The flag is read
  from `NodeStateManager.get_batch_states`. Only batches in which some node's
  first appearance falls inside the batch's 60 s window are sampled; no node
  can carry the flag in any other batch.
- `unseen_in_training`: every node of the training graph is a training node,
  so the flag is 0 on every training batch by construction. The script checks
  this: every endpoint of every training-graph edge must be in the node-state
  manager's training-node set.

**Validation and test.** Every flow of the split, with each endpoint's flag at
the flow's own timestamp. This is the query time the SHAP-GSD explainer uses
for each explained flow. Batched test inference (`scripts/05_evaluate.py`)
instead queries every node of a batch at the batch's latest flow timestamp.
Under `recent_window` that can set the flag less often than the figures
here. Under `unseen_in_training` the
endpoint flags are the same at both query times. A random sample of flows,
plus a random sample of flagged flows, is cross-checked against
`NodeStateManager.get_batch_states` at the flow's own timestamp.

The script also asserts that the training graph's edges and timestamps match
the feature store row for row, and that the replay finds every batch in which
a seed endpoint carries the flag.

## Results

| Dataset | Flag rule | Training batches with the flag on any input node | Longest run of batches without it | Test flows with a flagged endpoint |
|---|---|---|---|---|
| NF-UNSW-NB15-v3 | `first_seen_within_60s` | 5 of 1,481 (0.338%) | 1,013 | 0 of 424,040 |
| NF-BoT-IoT-v3 | `first_seen_within_60s` | 85 of 22,141 (0.384%) | 6,792 | 27 of 1,693,171 (0.0016%) |
| NF-ToN-IoT-v3 | `not_seen_in_training_split` | 0 of 33,458 | whole epoch | 259,285 of 2,570,412 (10.09%) |
| NF-CSE-CIC-IDS2018-v3 | `not_seen_in_training_split` | 0 of 42,316 (0 of 21,158 at batch size 1,024) | whole epoch | 292,577 of 1,948,705 (15.01%) |

## File

`novelty_firing_rate.csv`: one row per run. Column names follow the
companion evaluation article's supplementary file
`phin_novelty_flag_firing_rate.csv`, which rounds the percentages and omits
the run, method and parity columns. Releases up to v2.2.24 used older names,
e.g. `novelty_mode`, `train_batches_flag_set` and `nodes_never_in_train`.

- **Run:** `dataset`, `run`, `novelty_flag_rule`, `window_seconds`,
  `batch_size`, `fan_out`.
- **Training:**
  - `train_method`: `sampler_replay` or `by_construction_verified`.
  - `train_flows`: flows in the training split.
  - `train_seed_flows`: seed flows per epoch after oversampling.
  - `train_batches`: batches per epoch.
  - `train_batches_with_flag_set`, `train_batches_with_flag_set_pct`: batches
    with the flag set on at least one input node.
  - `train_longest_run_of_batches_without_flag`: the longest run of
    consecutive batches with no flagged input node.
  - `train_seed_flows_with_flag_set`, `train_seed_flows_with_flag_set_pct`:
    seed flows with a flagged endpoint, at the batch's query time.
- **Validation and test** (`val_` / `test_` prefix):
  - `_flows`: flows in the split.
  - `_flows_with_flag_set`, `_flows_with_flag_set_pct`: flows with at least
    one flagged endpoint.
  - `_endpoints_with_flag_set_pct`: flagged endpoints over all 2 × flows
    endpoints.
  - `_parity_checked_flows`: flows cross-checked against
    `get_batch_states`.
- **Addresses** (graph nodes): `addresses_total`, `addresses_in_training`,
  `addresses_never_in_training`.
