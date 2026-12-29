# Existing arithmetic experiments: completion-stage findings

[Final consolidated ten-model study](../toy_cross_model_v1/REPORT.md) · The seed-2 comparison connects the local conditional carry function in M4 and M10. This earlier checkpoint and its Q1 results retain their original scope.

**The desired shared-mechanism claim is not established.** The seed-0 natural
decomposition now passes the unchanged functional-retention criterion for every
model. Model-specific native-read group effects are promising, including a
three-seed controlled-population ranking result. Original single-feature Q1
remains failed, and the recovered component paths remain candidates.

## Method and provenance

The starting archive is commit `c1ca51ed5a3bc3377ebcaabd15405e27762ca6d3`.
All 254 archived tensor files are present with expected sizes. All ten natural
source models and all eleven natural ASPD checkpoints were checksummed; the
primary states were checked for finite tensors. The historical training Git
revision was not recorded and is not replaced by the later archive commit.
Exact paths, configurations, hashes and old failures are in [AUDIT.md](AUDIT.md)
and [results/phase0](results/phase0).

The primary configuration is the existing four-site D: PRE, ATTN_WRITE, MLP_IN,
MLP_WRITE; C=1024 and target K=32 per site; all ten models in the initial set;
the original shared encoder, frozen threshold gates, unit write vectors, rank-one
read operators and learned reconstruction biases. No source model was trained.
No architecture, model-specific gate, task or acceptance threshold was changed.

For model m and physical matrix j, the component contribution is
`delta_y[j,c] = g[c] * (V[j,c]^T x[j]) * unit(U[j,c])`. Full replacement includes
the matrix's learned bias. Individual/group native-output subtraction excludes
that bias and uses the correct model, matrix, layer and token input. Gates come
from the clean shared encoder and stay fixed; downstream native activations are
recomputed. This is the archived conditional intervention, not a claim about a
closed-loop replacement that recomputes the shared encoder after every edit.

The researcher confirmed the archived edge `E(b->a)=(partial e_a/partial e_b)e_b`.
Our implementation resolves it over the whole 18-token context and sums signed
source-token contributions for a downstream query coefficient. Per-input Top10
parents precede aggregation. Parallel q/k/v or gate/up matrices cannot be each
other's predecessors. First-order E and exact finite ablation effects are stored
separately. CPU finite-difference/routing tests and production V-to-O comparisons
support correctness; they do not establish a shared computational function.

## Functional faithfulness: localized repair succeeds

The archived confirmation was reproduced to its published four-decimal precision.
M9's failure localizes to the final MLP `down_proj`. On 4,096 validation inputs,
full replacement scored 86.617%; restoring only that native matrix amid all other
replacements scored 99.996%. Replacing that matrix alone scored 95.691%.
Low overall matrix error therefore concealed a functionally consequential error:
its query FVU was 0.08093 and 55.86% of error energy lay in the measured LM-head
contrast/gain subspace. This projection is a diagnostic, not an exact nonlinear
logit-error decomposition.

A targeted same-objective refit changed only `U.9|1|down_proj`,
`V.9|1|down_proj` and `b.9|1|down_proj`. It stopped at the first predeclared
validation check after 500 updates. All other factors, encoder/decoder tensors,
normalization and source weights were compared exactly with the original state.
The refit used 6,144 discovery inputs, 110,592 cached anchor rows and 4,096,000
repeated optimizer-anchor exposures. It used no answer loss or confirmation input.

Fresh confirmation, 4,096 inputs, seed 2026122801:

| Model | Native accuracy | Replaced accuracy | Retention |
|---|---:|---:|---:|
| M1 | 1.000000 | 0.956991 | 0.956991 |
| M2 | 1.000000 | 0.987671 | 0.987671 |
| M3 | 1.000000 | 0.999919 | 0.999919 |
| M4 | 1.000000 | 0.983439 | 0.983439 |
| M5 | 1.000000 | 0.997559 | 0.997559 |
| M6 | 0.999797 | 0.992269 | 0.992471 |
| M7 | 0.914754 | 0.900716 | 0.984654 |
| M8 | 0.907145 | 0.900431 | 0.992599 |
| M9 | 1.000000 | 0.970052 | 0.970052 |
| M10 | 1.000000 | 0.994100 | 0.994100 |

Mean retention is **98.5945%**; worst retention is **95.6991%**. M1's replaced
accuracy has input-bootstrap 95% CI [95.4385%, 95.9473%]; M9's is
[96.7812%, 97.2127%]. M7/M8 pass retention relative to their imperfect native
models; their absolute accuracy remains approximately 90%.

The new checkpoint is preserved at
`/blue/thai/share/multimodel-ASPD/repo/.codex_runtime/toy-models-completion-20261228/artifacts/phase1_refit_v1/refit/state.pt`,
SHA256 `91fb01bb8b74a633803f558e82f1df4bb414ad7ce5a6f42d0ea84284e043174a`.
The source D state and optimizer receipts remain intact. Activation/internal FVU
by physical matrix and layer, utilization, exact inputs and intervals are in
[results/phase1_refit](results/phase1_refit).

**Dictionary R1/R2 failures remain.** The component-only refit cannot fix the
concentrated MLP_WRITE encoder utilization: the archived sample had 568/1024 dead
features, effective size 41.7 and essentially all firing mass in the top 10%.
Passing retention is not passing every decomposition criterion. The A/D comparison
remains confounded by total C/K; B/C were not launched because the localized
same-capacity repair resolved the functional gate without requiring that comparison.

## Attribution: original Q1 still fails

The old evaluator relabelled features separately on each evaluation split. The
new confirmation assigns labels on 4,096 discovery inputs, seals them, then uses
2,048 fresh confirmation inputs. It preserves the original all-matrices-per-site
component subtraction, six-answer native winning-margin endpoint, firing-matched
learned control, norm-matched random control, 99% lower bounds and numerical floor.
There are 132 tested frozen features per model and 1,320 feature-model rows.

| Criterion | Measured | Required | Status |
|---|---:|---:|---|
| Q1a token positive controls | 400/770 = 51.95%; all 13 token cells covered | >=95% | FAIL |
| Q1b within-feature model AUROC | 0.5375; 10 features, 20 historical negative pairs | >=0.90 | FAIL |
| Q1c historical negative false positives | 2/20 = 10% | <=5% | FAIL |
| Q1d natural-population functional replication | one dictionary seed | >=80% across >=3 seeds | NOT ESTABLISHED |

A descriptive model-cluster bootstrap gives Q1b CI [0.375, 0.725], resampling the
eight presumed positives and two presumed negatives jointly across features
(5,000 draws, seed 20261229). This does not resolve uncertain labels or establish
population-wide precision. Removing margin normalization gives AUROC **0.55625**;
using the binary `used` score gives **0.58125**. Normalization alone does not fix
attribution. These are sensitivity diagnostics, not substituted acceptance tests.

Keep the supplied ten-positive one-step / eight-positive, two-negative propagation
table as a historical reference. M7/M8's native propagation contrasts are small
but nonzero (0.197 [0.178, 0.220] and 0.104 [0.099, 0.109]). Complete absence is
therefore unresolved. The historical `nine_below` predicate labels also lack an
independent absence reference. Qualified Q1b/c have insufficient verified negatives
and cannot pass. Twenty correlated pairs are only two presumed negative networks.
The [reference table](results/native_reference/reference_membership.csv) exposes
prior, qualified and ASPD-membership fields separately.

## What the new causal diagnostics establish

Discovery selected 19 one-step and 21 propagation-associated gate candidates using
arithmetic variables, without reading model membership. This selects associations
with incoming carry state; it does not identify the algorithm that computes it.

Model-specific coefficients were split exactly into gate-only, native-read-only
and interaction terms. Under **unchanged recipient gates**, propagation group
read-clamping contrasts on validation range from 32.70–61.73 in the eight strong
reference models, versus 0.166 and 0.030 in M7/M8. This is evidence that native
parameter/input information matters, beyond shared gate activation. Broad group
necessity does not exceed norm controls in every model, including M5/M6.

The first magnitude screen produced 60 one-hop graphs and 390 fresh confirmation
rows. It failed as a reliable function selector: all three M3 representatives
had the opposite read-clamping sign to the full group. A validation-only finite
effect screen over all eligible original beta representatives then produced 44
candidate paths and 277 separately held-out rows, including carry chains 0–4.
All rejected candidates and both rounds remain preserved.

Examples from the second confirmation (one-based layers, propagation contexts):

| Model | Selected native parameter path | Native-read contrast, 95% CI | Restoration minus random, 95% CI |
|---|---|---:|---:|
| M1 | L2 v_proj c969 -> L2 o_proj c408 | 13.523 [12.314, 14.839] | 0.347 [0.267, 0.427] |
| M4 | L2 v_proj c731 -> L2 o_proj c925 | 4.868 [4.407, 5.302] | 0.715 [0.560, 0.864] |
| M9 | L2 v_proj c878 -> L2 o_proj c867 | 5.997 [5.438, 6.539] | 0.379 [0.330, 0.427] |
| M10 | L3 v_proj c912 -> L3 o_proj c906 | 6.639 [6.020, 7.280] | 0.448 [0.394, 0.505] |

These support carry-sensitive attention-write pathways under the conditional
intervention. They do not recover the full propagation computation or establish
equivalent circuits. There is no qualifying propagation node for M6 in the bounded
screen, despite its strong group response. Conversely, M8 has a root with native-read
contrast only 0.006 [0.005, 0.008] yet substantial ablation/restoration effects.
Statistical detectability, generic damage and conditional gate effects are not
adequate binary membership criteria. These findings support unresolved labels,
not a claim of absence or a post-hoc lowered effect-size threshold.

All path graphs remain **candidate**. They cover selected one-hop parents, with
finite mediation tests for the highest-frequency parent, not complete recursive
circuits. Intervals are input-level and unadjusted for multiple component tests.
The bounded controls use random write directions and irrelevant learned/norm
controls; uniform-random learned-component groups and exhaustive distributed-subset
controls remain unrun. Full Phase-4 validation is not claimed.
Known stored confirmation inputs were excluded between rounds; the historical
attention-message script did not save every original input, so exhaustive exclusion
of its examples cannot be certified.

## Three-seed controlled replay

Three existing `pop_v1/sched_staged_s{0,1,2}` checkpoints were replayed without
training. Function-selected group scores use the same discovery and paired fresh
confirmation inputs across seeds, with separate sealed dictionaries. No raw-ID
matching is used. Native-read group ranking AUROC is 1.0 in each seed for both
one-step (nine positives, one behavioral negative) and propagation (seven positives,
three behavioral negatives). Cross-seed per-model effect correlations are
0.873–0.910 for one-step and 0.893–0.949 for propagation.

However, propagation's behavioral negatives have positive 99% read-effect lower
bounds in 3/3, 2/3 and 2/3 cases by seed. A positive-sign rule therefore cannot
identify absence reliably. Group ranking is not within-feature Q1, and these
checkpoints fail historical 95% retention (worst approximately 82.8%, 76.2%, 72.4%).
This is limited replicated score evidence, not successful faithful circuit recovery
or natural-population Q1d. `pop_v2` has source models but no decomposition to reuse;
`hop_v1` was not advanced. See [controlled replay results](results/controlled_replay).

## Supported claim, remaining work and resources

Supported: **a localized same-loss repair restores seed-0 functional retention;
model-specific native-read group effects track computational strength and produce
replicated controlled-population rankings; selected conditional parameter paths
carry arithmetic-sensitive effects.** Reliable original-Q1 model membership,
complete shared circuits and natural-population three-seed replication remain
unestablished. This is neither proof of the desired hypothesis nor evidence that
Multimodel ASPD can never recover a mechanism.

The remaining scientific bottleneck is a function-specific membership/circuit
hypothesis that handles partial models, distributed/cancelling components and
external shared-gate cues while surviving existing controls. Additional natural
dictionary seeds have not been launched before that hypothesis is established,
consistent with Phase 5's ordering. No new parameter-level ground-truth benchmark,
encoder architecture or model-specific gate was introduced.

Seven completed jobs used one B200 each: `57279504` (2m05s), `57280655` (1m17s),
`57284047` (1m13s), `57287265` (1m40s), `57287924` (1m39s), `57288607` (2m10s),
`57289516` (2m39s): **12m43s total allocation time**. Attempt `57287890` was
cancelled after 39s when an unrelated finance allocation was detected; that overlap
violated the global cap and is preserved in the receipt. Subsequent submission and
job-start guards block on another GPU allocation. No other job was modified.

All official GPU jobs pin merged main revisions, fresh output directories and
checkpoint/candidate hashes. Historical failures, checkpoints, logs and cancelled
outputs remain preserved. CPU correctness: 23 tests passed; frontend: 79 tests,
TypeScript and production build passed. The arithmetic frontend is available in
the built dashboard at `?toy-completion`; no existing live service was identified
or claimed updated. See [REPRODUCE.md](REPRODUCE.md) for exact commands and paths.
