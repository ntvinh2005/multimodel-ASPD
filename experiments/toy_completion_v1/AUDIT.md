# Phase 0 audit: existing arithmetic experiments

Date: 28 December 2026. Primary population: `nat_v1`. This is an audit of existing
experiments, not evidence that the requested shared-mechanism hypothesis is true.

## Checkpoints and provenance

Archive: `docs/toy-models-archive`, commit
`c1ca51ed5a3bc3377ebcaabd15405e27762ca6d3`.
Canonical preserved root:
`/blue/thai/share/multimodel-ASPD/repo/evaluations/minhdatle/toy_models`.
The old root outside `repo` is a compatibility symlink.

All **254 checkpoint tensor files** in `ARCHIVE_MANIFEST.json` are present with
matching sizes. The ten `runs/nat_v1/model_01.pt` through `model_10.pt` source
checkpoints and **all eleven nat_v1 ASPD state.pt files** were additionally SHA-256
verified against that manifest. Source tensors and tensors of the two primary
ASPD checkpoints were checked finite. No source-model retraining is warranted.
Machine-readable inventory and exact configurations are in the phase-0 artifact
directory `artifacts/phase0_audit/{audit.json,checkpoint_availability.json,historical_per_model.csv}`
under the completion workspace.

Immediately reusable checkpoints (paths below are relative to the preserved root):

| Role | Exact checkpoint | Configuration |
|---|---|---|
| Existing A | `runs/nat_v1/nat_joint_K32_s0/state.pt` | PRE/MID; C=512/site; K=32/site; S0=1..10; seed 0 |
| Existing D | `runs/nat_v1/nat_h3b_outsite_C1024_K32_s0/state.pt` | PRE/ATTN_WRITE/MLP_IN/MLP_WRITE; C=1024/site; K=32/site; S0=1..10; seed 0 |
| Four-site smaller K | `runs/nat_v1/nat_h3a_outsite_C1024_K16_s0/state.pt` | same sites and C as D; K=16/site |
| Four-site late-model experiment | `runs/nat_v1/nat_h3_d4_outsite_C1024_K16_s0/state.pt` | S0={1,5,7,9}; six late models; C=1024, K=16/site |
| Historical answer-loss arm | `runs/nat_v1/cont_nat_ans8k/state.pt` | two sites, K=8; component continuation with added answer loss; **not the unchanged original objective** |

The initial-set checkpoints `nat_c2_s0`, `nat_c4_s0`, `nat_d2_s0`, `nat_d4_s0`,
`nat_d7_s0`, and `nat_joint_s0` are also preserved and verified. The metadata audit
records their full saved args rather than inferring defaults.

The historical runs were not committed when executed. The archive commit is their
publication snapshot, not an invented training Git revision. For the latest H3
runs, archived `runs/_code/nat_h3_outsite_1222/pipeline.py`,
`runs/_code/h3_outsite_1221_hop_v1/pipeline.py`, and `code/pipeline.py` have identical
SHA-256 `c5db5e77d5a9c8dfa42bc0811cea6936e93a2c7cdbca1940624a6e504ac477de`.
Future jobs must pin the new analysis commit and preserve code/config/input hashes.

## Completed, failed, and missing

- Existing source training, the original and revised decompositions, initial-set
  studies, attention-message tests, component continuation arms, and H3 natural
  population evaluations have completed artifacts. This does not imply scientific
  acceptance.
- In D, M9 is the only model below 95% retention: clean accuracy 1.0000, replaced
  accuracy 0.8649. Every other model retains at least 0.9578. The mean retention is
  0.97547. M9 is the wide d256/two-layer/eight-head/GELU model.
- A passes historical R1/R2 but fails R3; D fails R1/R2/R3. D's `MLP_WRITE` dictionary
  has effective size 41.7/1024, 55.5% dead features, and nearly all firings in the
  top 10%. Good average matrix reconstruction is not a functional guarantee.
- D's Q1a=0.5079, Q1b=0.5188 (10 scored features, 20 negative feature-model pairs),
  Q1c=0.20. These fail the unchanged thresholds. Twenty negative pairs represent
  only two negative source models, not twenty independent negative networks.
- `nat_v1` mostly has dictionary seed 0. There is no completed three-seed Q1d or
  component-level causal circuit replication. Population-1 schedule seeds do not
  substitute for this replication.
- Native attention-message evidence supports one-step carry in all ten models and
  propagation in eight. The two one-head models require explicit contextual and
  uncertainty qualification; lack of a detected component effect alone is not a
  valid negative label.

## Intervention audit

The archived component equation is `e=g(v^T x)` and `delta_y=e u`, with unit-normalized
write vector `u`. `Comps.yhat` sums those contributions **and a learned matrix-output
bias**. Full replacement must retain that bias. Native component ablation must
subtract only the selected rank-one contributions, not that bias or a decoder
column. The archived `evaluate.py` follows this distinction and targets native
physical matrix outputs with the current input at that hook.

The current Q1 implementation removes one feature's components across every matrix
and layer assigned to the corresponding site, at token positions where its frozen
clean gate is active. Its endpoint is the drop in the model's clean winning margin,
averaged over all answer digits and selected inputs. Controls are a different learned
component chosen by firing-rate similarity and a random write vector with matched
contribution norm. The 99% lower-bound comparisons and numerical-floor condition
determine `used`. Q1b uses contribution-induced margin drop divided by that model's
global mean clean margin, then computes within-feature AUROC across model labels.

That implementation is not proof of correct model attribution. Remaining hypotheses
include cancellation across answer digits/contexts, normalization across models,
distributed/split features, representation-specific functions under one index,
insufficient faithfulness, and shared detection dominated by a subset of models.
These require diagnostics rather than assuming an implementation error explains all
failures. High contribution norm is not a mechanism label.

Frozen clean gates are used for native component ablations, full replacement, and
the post-hoc edge equation. Native downstream activations are recomputed. The
attention-message study additionally recomputes the encoder on patched source
activations to test gate responsiveness; that is a different question. A frozen-gate
replacement is not a closed-loop deployment test of a model plus recomputed gates.

Several older helpers (`replace_by_group.py`, `night_h1.py`, `posthoc_run.py`, and
parts of `head_message.py`) hard-code PRE/MID or two site indices. They cannot be
applied unchanged to D. The new adapter derives routing and dimensions from the
loaded world's site configuration; it leaves the historical files untouched.

## Causal edges and held-out evidence

The researcher confirmed use of the archived
`E(b->a)=(d e_a/d e_b)e_b ≈ e_a(s)-e_a(s | e_b=0)` formulation. Its exact equation
number is pending clarification; the explicitly tagged Eq. 27 in another notation
document is a training loss and must not be substituted. The first-order score and
finite effect are distinct for nonlinear downstream computations.

The archived post-hoc tracer freezes gates but only perturbs the anchor's own token.
It excludes earlier-token routes through attention. The completion adapter retains
the same derivative-times-contribution formula and resolves it over the entire
relevant sequence, retaining token endpoints and finite ablation checks.

The historical evaluator **reselects feature labels on each requested split**,
including confirmation. Its feature coverage and Q1 summaries must therefore remain
exploratory; they are not fresh confirmation of a candidate list selected elsewhere.
The new analysis must seal candidate identities/functions on discovery/validation
without model-membership labels, then test fresh held-out inputs. Preserve the old
numbers and report this limitation explicitly.

## First executable work

Before considering any training: reproduce D's full replacement on the original
confirmation seed; localize M9 on validation inputs using single-matrix replacement
and single-native-matrix restoration amid full replacement; measure activation and
matrix FVU by layer, utilization, and error in output-relevant contrast directions.
No B/C sweep, new source training, or encoder/gate change is queued.

CPU correctness fixtures passed 6/6, covering explicit rank-one equivalence,
four-site physical routing, bias treatment, token-local native subtraction,
full-sequence edge finite differences and FVU pooling. A production-path CPU smoke
loaded D and completed M9 matrix diagnostics on eight validation inputs. These are
technical checks, not scientific acceptance.
