# Node-novelty flip test, NF-UNSW-NB15-v3 seeds 90-94

Node-state dimension 1 is the endpoint-novelty flag. It reaches the model only
through column 1 of `convs.0.fc_self.weight` and `convs.0.fc_neigh.weight`.
This folder records, for the five seed checkpoints described in
`../README.md`, whether flipping that dimension changes the model's logits.

Produced by `scripts/novelty_flip_test.py` at commit `feb2fb6`, with:

```
python scripts/novelty_flip_test.py --config configs/experiment_nf_unsw_nb15_v3.yaml \
    --checkpoint seed90:90=runs/nf_unsw_nb15_v3/artifacts \
    --checkpoint seed91:91=runs/nf_unsw_nb15_v3_s2_seed91/artifacts \
    --checkpoint seed92:92=runs/nf_unsw_nb15_v3_s2_seed92/artifacts \
    --checkpoint seed93:93=runs/nf_unsw_nb15_v3_s2_seed93/artifacts \
    --checkpoint seed94:94=runs/nf_unsw_nb15_v3_s2_seed94/artifacts \
    --out-dir explore/evaluation/data/seed_confirmation/novelty_flip
```

Every checkpoint shares the production run's test graph, node-state snapshots,
feature store and explained-flow set. Each checkpoint's sha256 is in the CSV
and matches `../README.md`. The test runs on CPU with `model.eval()` and
`torch.no_grad()`, under torch 2.11.0 and DGL 2.5. It writes nothing to the run
directories.

## Tests

Each test runs two forward passes, one with dimension 1 set to 0 on every
input node and one with it set to 1. Nothing else in the input changes.

1. **Synthetic flip.** One fixed synthetic two-block input, generated with
   `torch.manual_seed(0)`: 200 → 60 → 20 nodes, 10 seed edges, and uniform
   random node and edge features.
2. **Real-flow flip.** The 1,846 explained test flows, using their real
   temporal blocks (the sampler is deterministic per flow), their real node
   states at the flow's timestamp, and their real edge features. This test
   runs in float32 and again in float64, on a float64 copy of the model and
   inputs.
3. **Weights.** The column-1 maximum |w| of both layers, and the numpy median
   of the L2 norms of the other 14 columns.

## Files

- `novelty_flip_by_seed.csv`: one row per checkpoint.
  - **Synthetic test:**
    - `synthetic_torch_equal`: `torch.equal` on the two synthetic logit
      tensors.
    - `synthetic_max_abs_dlogit`: max |Δlogit| over those tensors.
  - **Real flows, float32:**
    - `flows_all_torch_equal`: whether every flow's logits are
      `torch.equal`.
    - `n_flows_logits_identical`: the number of flows whose logits are.
    - `max_abs_dlogit`: max |Δlogit| over flows × classes.
    - `median_flow_max_abs_dlogit`: the median over flows of each flow's
      max |Δlogit|.
    - `n_flows_pred_changed`: flows whose argmax differs between the two
      passes.
  - **Real flows, float64:** the `f64_` columns, defined as for float32.
  - **Weights:**
    - `fc_*_col1_max_abs`: column-1 maximum |w|.
    - `fc_*_col1_l2`: column-1 L2 norm.
    - `fc_*_other_cols_median_l2`: median L2 norm of the other columns.
- `novelty_flip_by_seed_per_flow.csv.gz`: one row per (checkpoint, flow),
  with:
  - `logits_equal`, `max_abs_dlogit` and the predicted class with dimension 1
    set to 0 and to 1, in both precisions;
  - the number of input nodes;
  - `n_dim1_on_actual`, the number of input nodes whose real state has
    dimension 1 set. It is 0 for every flow, so the flip to 1 is
    counterfactual throughout (see "Why the flag is never on" below).
- `novelty_flip_by_seed_context.json`: dataset-level facts, shared by all five
  checkpoints, that decide whether dimension 1 can be on at test time. The
  novelty mode and window are read back from the run's saved node states, not
  from the config.

## Why the flag is never on

NF-UNSW-NB15-v3 uses `novelty_mode: recent_window`: dimension 1 is 1 only for
a node whose first appearance lies within the window (60 s) before the query
time. From `novelty_flip_by_seed_context.json`:

- The capture has 44 IP-address nodes, and all 44 first appear during the
  training period. None of the 42 nodes in the test graph is absent from
  training.
- The latest first appearance of any node is 7.8 hours before the first test
  flow.

At every test-flow timestamp, each node's first appearance is therefore far
outside the 60 s window, and dimension 1 is 0 on every input node of all
1,846 explained flows. The flag fires only during training, in the first
minute after each node appears.

Under `novelty_mode: unseen_in_training` (NF-ToN-IoT-v3 and
NF-CSE-CIC-IDS2018-v3), dimension 1 instead marks nodes absent from every
training edge. It is 0 throughout training and can be 1 at test time; the
same context file reports how many test-graph nodes that applies to.

## Results

| | seed 90 | seed 91 | seed 92 | seed 93 | seed 94 |
|---|---|---|---|---|---|
| Synthetic: `torch.equal` | True | True | False | True | True |
| Synthetic: max \|Δlogit\| | 0 | 0 | 4.8e-7 | 0 | 0 |
| float32: flows with identical logits | 1,666 | 274 | 946 | 543 | 1,745 |
| float32: max \|Δlogit\| | 9.5e-7 | 1.9e-6 | 2.9e-6 | 3.8e-6 | 9.5e-7 |
| float64: flows with identical logits | 1,846 | 6 | 4 | 99 | 245 |
| float64: max \|Δlogit\| | 0 | 1.3e-6 | 2.1e-6 | 2.9e-7 | 7.7e-13 |
| float64: median per-flow max \|Δlogit\| | 0 | 2.5e-7 | 1.2e-8 | 5.3e-8 | 1.8e-13 |
| Flows whose prediction changes (either precision) | 0 | 0 | 0 | 0 | 0 |
| `fc_neigh` column-1 max \|w\| | 1.30e-24 | 4.9e-6 | 1.7e-5 | 3.8e-6 | 4.7e-12 |
| `fc_self` column-1 max \|w\| | 2.53e-26 | 3.1e-13 | 2.8e-21 | 2.0e-6 | 9.2e-27 |
| Other-column median L2 (`fc_neigh` / `fc_self`) | 0.227 / 0.300 | 0.277 / 0.409 | 0.287 / 0.360 | 0.193 / 0.275 | 0.204 / 0.286 |

Each real-flow count is out of 1,846 flows.

**Seed 90 against the production checkpoint result.** Seed 90 is the
production checkpoint. Its synthetic result (`torch.equal` = True, max
|Δlogit| = 0) and all four weight figures reproduce the production result
exactly.

**Float32 rounding on real flows.** On real flows in float32, seed 90's logits
differ on 180 flows by at most 9.5e-7, about one float32 rounding step. This
comes from the float32 batched matrix multiply, not from the model responding
to dimension 1. The evidence:

- A repeated pass on identical input gives identical logits.
- At the largest difference, a `fc_self` output of about −11.6, the batched
  float32 product moves by one rounding step. The same product computed row by
  row, or in float64, moves by at most 3e-40.
- In float64, all 1,846 seed-90 flows are bit-identical.

Because of this rounding, the float32 real-flow columns of every seed combine
that rounding with any real effect. The `f64_` columns contain only the
model's response.

**Seeds 91-94.** None of these checkpoints is bit-exactly invariant to
dimension 1 on real flows in float64. Their max |Δlogit| ranges from 7.7e-13
(seed 94) to 2.1e-6 (seed 92). Seed 92 also differs on the synthetic input. No
flip changes a predicted class for any seed, in either precision.

The same script applies to the BoT-IoT, ToN-IoT and CICIDS2018 checkpoints by
passing that dataset's config and checkpoint directories.
