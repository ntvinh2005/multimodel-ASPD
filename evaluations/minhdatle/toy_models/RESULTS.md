# Toy-model experiment: results so far

Everything here is about toy transformers on synthetic tasks (five-digit addition; a 12-hop
lookup). None of it is validation of the method on real models. Last updated 15 December 2026.

## Latest (night of 14 to 15 December); the sections are near the end of this file

- Dat objected to the planted differences (my design choice). The team's questions are the
  initial set (Vinh) and convergence or divergence (Dat), on naturally trained models.
- **Natural population** (`runs/nat_v1`, ten existing checkpoints trained on the true sum).
  K = 8 is too small for it; **K = 32 passes R1, R2 and all of Vinh's gates.**
- **Initial set:** what decides the cost of adding a model late is whether the set holds a
  model of its kind, not the count. One-layer models after a two-layer-only set: activation
  FVU 0.25 to 0.32 against 0.04 to 0.05; a mixed set of the same size halves it.
- **Replaced accuracy:** the loss was one under-trained matrix (the last MLP's output).
  8,000 more component steps: 0.91 to 0.97 on population 1. With a small answer term (a
  departure, arm only): 0.98, and 0.76 to 0.98 on the natural population.
- **Mechanism on natural models:** the attention-message test recovers the natural table
  ten of ten. The shared carry features are driven by the models with two or more layers.
- Not fixed: per-feature scores of which model uses a feature (0.58 to 0.90).

## Summary (to 14 December)

- **Stage 0 passed.** All ten models behave as planted; the causal fingerprints are exact.
- **Run 1 used design 1** (one gate per model through linear adapters) **and failed the main
  test (Q1)** as pre-declared. The failure is kept as it is.
- **The diagnosis pointed at the instrument.** After Dat's review on 13 December the design was
  changed to **design 2**: one on/off pattern for all models, from Vinh's v3.1 encoder at toy
  size (`toy_model_formulation.pdf`, Section 2 lists each change with its evidence).
- **Batch 2** (six variants of design 1) was cancelled after 30 minutes when design 1 was
  dropped. It produced no results.
- **Population 2** (ten models of mixed width, depth, heads, MLP width and activation) is
  trained and **all ten pass Stage 0**. Eleven one-change probes show the task is learned exactly
  by every two-layer model and reaches its limit only with one layer.
- **Design 2 was trained for the first time** in the schedule test (nine runs, population 1,
  jobs 55557383 and 55557384). **Every run fails stage rules R1, R2 and R3, and Q1.** The
  query-token collapse of design 1 is gone, but the dictionary uses a quarter of its features
  at PRE and the replaced models keep 77% to 100% of their accuracy against a limit of 95%.
- **Staged against all at once:** at equal steps, training together gives the lower internal
  error (0.064 against 0.088); staged with twice the steps gives the lowest (0.042). Accuracy
  does not separate the schedules.
- **Task-difficulty survey** (four tasks, six model sizes): a 12-hop lookup on a ring of 16
  symbols is unsolved by one- and two-layer models and solved by three layers. Multiplication
  (3 by 3, 4 by 4) is learned by two layers. 15-digit addition is learned by two layers.
- **Lookup population** (three one-layer, three two-layer, four three-layer models, two
  spares): trained. **Its qualification rule is not met:** one of the four three-layer models
  and both spares fail to learn the whole task (three of six three-layer seeds learn it).
  Nine models qualify. Dat kept the tenth, scored by what it measurably does.
- **First decomposition on the lookup population (job 55615328): fails R1, R3 and Q1.**
  The dictionary passes its health rule but is spent on token identity (523 of 1,024
  features name one pair token; none tracks hops 2 to 12). Activation error before the MLP
  is 0.33 to 0.42 in the worst layer (limit 0.10), and every model with its matrices replaced
  answers at guessing level (0.07; guessing is 0.0625). The planted-table test has nothing
  to score.
- **A dictionary four times larger does not change this** (jobs 55634787 and 55634788,
  C = 2,048 with K = 8 and K = 32). Both fail R1, R3 and Q1. With K = 32 the component error
  falls to about its limit (0.08 to 0.17), yet replaced models still answer at 0.07 to 0.15.
  One feature for a later hop appears in each run. My explanation "the dictionary is too
  small" was wrong.
- **These pass marks are mine and are far stricter than Vinh's.** His pilots require mean
  activation and internal FVU of at most 0.85; his 100M-token run on three real models
  reports 0.42 and 0.45. By his marks all three lookup runs pass the error and health checks.
  I found no test of a model with all matrices replaced in his documents.

## Stage 0: the ten models (job 55539092, one B200, 33 min)

Confirmation inputs, 400,000 for accuracy and 20,000 input pairs per cell for the causal test.
"Chain length" is the number of digit pairs summing to 9 directly below the answer digit.

| Model | Group | Own labels, worst class | True sum by chain length 0 / 1 / 2 / 3 / 4 (worst carry class) | Answer changes when the deciding pair flips, lookahead 0 / 1 / 2 / 3 / 4 | R0 |
|---|---|---|---|---|---|
| 1 | REF | 1.0000 | 1.000 / 1.000 / 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 / 1.000 / 1.000 | pass |
| 2 | REF | 1.0000 | 1.000 / 1.000 / 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 / 1.000 / 1.000 | pass |
| 3 | REF | 1.0000 | 1.000 / 1.000 / 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 / 1.000 / 1.000 | pass |
| 4 | REF | 1.0000 | 1.000 / 1.000 / 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 / 1.000 / 1.000 | pass |
| 5 | SHALLOW | 1.0000 | 1.000 / 1.000 / 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 / 1.000 / 1.000 | pass |
| 6 | SHALLOW | 0.9998 | 1.000 / 1.000 / 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 0.998 / 1.000 / 1.000 | pass |
| 7 | SHALLOW | 0.9708 | 1.000 / 0.999 / 0.999 / 0.991 / 0.971 | 1.000 / 0.996 / 0.995 / 0.911 / 0.929 | pass |
| 8 | NOCASC | 1.0000 | 1.000 / 0.000 / 0.000 / 0.000 / 0.000 | 1.000 / 0.000 / 0.000 / 0.000 / 0.000 | pass |
| 9 | NOCASC | 1.0000 | 1.000 / 0.000 / 0.000 / 0.000 / 0.000 | 1.000 / 0.000 / 0.000 / 0.000 / 0.000 | pass |
| 10 | NOCARRY | 1.0000 | 0.000 / 0.000 / 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 / 0.000 / 0.000 | pass |

**Not as planned:** the one-layer group was meant to be naturally imperfect. With four heads
and a 512-wide MLP, two of the three seeds learned the whole task and the third is only
slightly off on the longest chains. Six narrower one-layer candidates were trained to find a
replacement (validation accuracy by chain length 0 / 1 / 2 / 3 / 4, 40,000 steps):

| Candidate | Heads | MLP width | Accuracy |
|---|---|---|---|
| 11 | 1 | 512 | 1.000 / 0.739 / 0.717 / 0.729 / 0.791 |
| 12 | 2 | 512 | 1.000 / 1.000 / 0.975 / 0.924 / 0.945 (read at step 36,000; final values in `runs/pop_v1/variants/train_12.json`) |
| 13 | 4 | 64 | 1.000 / 1.000 / 1.000 / 0.981 / 0.981 |
| 14 | 2 | 128 | 1.000 / 1.000 / 0.967 / 0.890 / 0.887 |
| 15 | 1 | 64 | 1.000 / 0.679 / 0.708 / 0.739 / 0.909 |
| 16 | 1 | 128 | 1.000 / 0.687 / 0.692 / 0.715 / 0.924 |

One head gives the wrong carry rule arising on its own (exact on one-step carries, about 70%
on chains of length 1 to 3). Two heads with a 128-wide MLP give a graded failure. The
population has not been changed.

## Population 2: ten models of mixed architecture (job 55552162, one B200, 82 min)

Trained on 13 December after Dat asked for more architectural diversity. All Llama-style; they
differ in width, depth, heads, MLP width and activation. The planted truth is the label rule
only. Same qualification test as above. Folder `runs/pop_v2/`. No decomposition has been run
on these models.

| Model | Labels | Width | Layers | Heads | MLP | Act. | Own labels, worst class | Answer changes when the deciding pair flips, lookahead 0 / 1 / 2 / 3 / 4 | R0 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | true sum | 128 | 2 | 4 | 512 | SiLU | 1.0000 | 1 / 1 / 1 / 1 / 1 | pass |
| 2 | true sum | 128 | 2 | 4 | 512 | SiLU | 1.0000 | 1 / 1 / 1 / 1 / 1 | pass |
| 3 | true sum | 64 | 2 | 4 | 256 | SiLU | 1.0000 | 1 / 1 / 1 / 1 / 1 | pass |
| 4 | true sum | 256 | 2 | 8 | 512 | GELU | 1.0000 | 1 / 1 / 1 / 1 / 1 | pass |
| 5 | true sum | 128 | 3 | 4 | 512 | SiLU | 1.0000 | 1 / 1 / 1 / 1 / 1 | pass |
| 6 | true sum | 128 | 1 | 4 | 512 | SiLU | 1.0000 | 1 / 1 / 1 / 1 / 1 | pass |
| 7 | wrong rule | 128 | 2 | 4 | 512 | SiLU | 1.0000 | 1 / 0 / 0 / 0 / 0 | pass |
| 8 | wrong rule | 96 | 3 | 2 | 384 | GELU | 1.0000 | 1 / 0 / 0 / 0 / 0 | pass |
| 9 | no carry | 128 | 2 | 4 | 512 | SiLU | 1.0000 | 0 / 0 / 0 / 0 / 0 | pass |
| 10 | no carry | 64 | 1 | 4 | 256 | SiLU | 1.0000 | 0 / 0 / 0 / 0 / 0 | pass |

All ten pass. The spare seeds for model 6 were not needed.

### How hard the task is, by architecture

Models outside the population (`runs/pop_v2/candidates/`), all on the true sum: two spare seeds
of the one-layer model, and one change at a time from the reference (width 128, two layers,
4 heads, MLP 512, SiLU). "Worst class" is the lowest accuracy over the (chain length, carry)
classes.

| Model | Change from the reference | Worst class | True sum by chain length 0 / 1 / 2 / 3 / 4 | Lookahead 0 / 1 / 2 / 3 / 4 | R0 |
|---|---|---|---|---|---|
| 21 | width 32, MLP 128 | 1.0000 | 1 / 1 / 1 / 1 / 1 | 1 / 1 / 1 / 1 / 1 | pass |
| 22 | width 256, MLP 1024 | 1.0000 | 1 / 1 / 1 / 1 / 1 | 1 / 1 / 1 / 1 / 1 | pass |
| 23 | four layers | 1.0000 | 1 / 1 / 1 / 1 / 1 | 1 / 1 / 1 / 1 / 1 | pass |
| 24 | 1 head | 1.0000 | 1 / 1 / 1 / 1 / 1 | 1 / 1 / 1 / 1 / 1 | pass |
| 25 | 2 heads | 1.0000 | 1 / 1 / 1 / 1 / 1 | 1 / 1 / 1 / 1 / 1 | pass |
| 26 | 8 heads | 1.0000 | 1 / 1 / 1 / 1 / 1 | 1 / 1 / 1 / 1 / 1 | pass |
| 27 | MLP 128 | 1.0000 | 1 / 1 / 1 / 1 / 1 | 1 / 1 / 1 / 1 / 1 | pass |
| 28 | GELU | 1.0000 | 1 / 1 / 1 / 1 / 1 | 1 / 1 / 1 / 1 / 1 | pass |
| 29 | one layer, 8 heads | 1.0000 | 1 / 1 / 1 / 1 / 1 | 1 / 1 / 1 / 1 / 1 | pass |
| 31 | one layer, width 256, MLP 1024 | 1.0000 | 1 / 1 / 1 / 1 / 1 | 1 / 1 / 1 / 1 / 1 | pass |
| 11 | one layer (spare seed) | 1.0000 | 1 / 1 / 1 / 1 / 1 | 1 / 1 / 1 / 1 / 1 | pass |
| 12 | one layer (spare seed) | 0.8952 | 1.000 / 0.999 / 0.984 / 0.908 / 0.895 | 0.999 / 0.995 / 0.890 / 0.796 / 0.819 | fail |
| 30 | one layer, width 64, MLP 256 | 0.4811 | 1.000 / 0.999 / 0.996 / 0.859 / 0.481 | 1.000 / 0.993 / 0.978 / 0.624 / 0.348 | fail |

Reading, with the one-layer variants of population 1 (table above):
- Every two-layer model learns the task exactly, down to width 32 (34,000 parameters) and one head.
- One layer is where the task has a limit. With width 128 and 4 heads, 4 of 6 seeds learn it
  exactly and 2 stay imperfect on long carry chains (worst class 0.90 and 0.97). With 2 heads:
  93-98% on chains of length 2 to 4. With 1 head: 68-74% on chains of length 1 to 3. With
  width 64: 48% on the hardest class.
- So size and depth do not create known differences between two-layer models. The differences
  that are known in advance come from the label rules.

## Run 1, design 1 (job 55540975, one B200, 59 min)

Design 1: one linear adapter pair per model into a 256-wide shared space; a shared gate readout
applied to each model's own state (512 features, 8 active); late models added by training only
their adapters; 64 private features per model; rank-one components. Code: `code/v1/`.

Two configurations, seed 0: **primary** (initial set {1, 2, 5, 8}; models 3, 4, 6, 7, 9, 10
added afterwards) and **joint** (all ten together). Numbers are on 4,096 confirmation inputs
(73,728 anchors); the removal test used 2,048 of them.

### Pipeline rules (as declared for design 1)

| Rule | Result |
|---|---|
| R1 shared space: own reconstruction error at most 0.05 | Pass. At most 0.003 for every model in both runs |
| R1 cross-model error within 0.02 of the ridge floor | Pass for initial models (within 0.013). The late no-carry model misses by 0.04 |
| R2 gate health | Pass. Effective size 98 (PRE) and 207 (MID) of 512 in primary, 86 and 338 in joint; top-1% share 0.08 to 0.19, top-10% share 0.35 to 0.76 |
| R2 dictionary error at query tokens at most 0.10 | MID passes (0.003 to 0.095). **PRE fails for the normal models: 0.34 to 0.63** although their error over all anchors is 0.01 |
| R3 component error at query tokens, median at most 0.15 | Pass: 0.001 to 0.079 |

Two cautions the rules do not show:

- The ridge floors are high. How much of one model's state cannot be predicted linearly from
  another single model (pairs, PRE / MID):

  | Pair | PRE | MID |
  |---|---|---|
  | Two normal seeds | 0.005 to 0.082 | 0.083 to 0.207 |
  | Two two-layer models that do the task (normal, wrong-rule) | 0.005 to 0.249 | 0.040 to 0.338 |
  | A one-layer model in the pair | 0.000 to 0.531 | 0.152 to 0.571 |
  | The no-carry model as the target | 0.513 to 0.848 | 0.419 to 0.733 |

- With every matrix replaced by its component reconstruction at once, own-label accuracy falls
  from 1.00 to between 0.84 and 1.00. Small error per matrix does not add up to a faithful model.

### Q1: is the planted sharing table recovered? No.

| Criterion (pre-declared) | Needed | Primary | Joint |
|---|---|---|---|
| (a) token/position features present in all ten models | at least 95% | 1.6% of 125 | 14% of 106 |
| (b) removal score separates "must use" from "must not" (AUROC) | at least 0.9 | 0.58 | 0.66 |
| (c) negative controls counted as used | at most 5% | 31% (12 of 39) | 2 of 7 |
| (d) stable across three dictionary seeds | at least 80% | not run | not run |

Of 157 labelled features in the joint run, 89 track their variable (AUROC at least 0.9) in
exactly one model and 15 in all ten. Only 5 features were labelled as carry or propagation,
so the planted difference could not have been scored with any power even if (a) had passed.

### Late models: the frozen dictionary did not transfer

Dictionary error (fraction of variance unexplained, PRE / MID):

| Model | Group | In the initial set (primary) | Added late (primary) | Joint run |
|---|---|---|---|---|
| 1, 2 | REF | 0.007 / 0.007 to 0.011 | | 0.013 to 0.014 / 0.012 to 0.018 |
| 3 | REF | | 0.143 / 0.149 | 0.014 / 0.011 |
| 4 | REF | | 0.208 / 0.209 | 0.025 / 0.010 |
| 5 | SHALLOW | 0.000 / 0.022 | | 0.000 / 0.043 |
| 6 | SHALLOW | | 0.089 / 0.726 | 0.000 / 0.048 |
| 7 | SHALLOW | | 0.167 / 0.582 | 0.000 / 0.046 |
| 8 | NOCASC | 0.007 / 0.004 | | 0.018 / 0.008 |
| 9 | NOCASC | | 0.182 / 0.317 | 0.015 / 0.008 |
| 10 | NOCARRY | | 1.077 / 0.688 | 0.134 / 0.028 |

Every late model reconstructed itself through its own adapters almost exactly (error at most
0.003), and ridge coverage from the initial set was 0.95 to 0.99 for the two late normal
models. Yet the frozen dictionary explained them far worse than the initial models. This
contradicts the synthetic check, where translation left no cost. `code/v1/regret.py` was
never run.

## Diagnosis of run 1 (post hoc)

1. **The positive control was mis-specified.** These models use rotary positions, so position
   is not linearly present in the residual: the best feature for "position = t" reaches
   AUROC 0.64. Token identity at the attention input is the valid part, and there the
   instrument worked: the feature that is best in model 1 tracks the token in every one of
   the ten models with AUROC 0.89 to 1.00 (384 inputs, joint run).
2. **Nothing tied the models' states in directions no decoder read.** Two one-layer models
   decode each other with error 0.001, yet their shared-space states differ by 125% of their
   size. For two normal seeds the mismatch is 8% (PRE) and 39% to 42% (MID). The gate read
   those states directly.
3. **Gates of two models agreed above chance but far from fully.** Mean Jaccard of the firing
   sets on the same anchors (joint run): two normal seeds 0.31 (PRE) and 0.25 (MID), against
   0.10 and 0.02 for shuffled inputs; normal with wrong-rule 0.25 / 0.18; normal with
   one-layer 0.11 / 0.05; normal with no-carry 0.14 / 0.11.
4. **No task variable had one shared feature.** For each variable cell, take the feature
   whose worst AUROC over the models that must use the variable is highest (re-evaluation of
   run 1, 4,096 inputs):

   | Cells | Primary: cells with such a feature at 0.9 or more | Joint |
   |---|---|---|
   | Token identity at PRE (13 tokens) | 2 | 7 |
   | Base add, one-step carry, propagation, nine below, answer digit (203 cells) | 0 | 0 |

5. **Dictionary collapse check** (`code/v1/collapse_check.py`, 384 inputs; definitions as in
   Vinh's `dictionary_concentration.py`):

   | | PRE, joint / primary | MID, joint / primary | Vinh's limit, scaled to 512 |
   |---|---|---|---|
   | Dead features | 267 / 365 | 6 / 56 | none set |
   | Effective size | 86 / 98 | 340 / 209 | at least 64 |
   | Top-10% share of firings | 0.76 / 0.71 | 0.35 / 0.51 | at most 0.80 |
   | Top-1% share | 0.19 / 0.15 | 0.08 / 0.12 | at most 0.50 |

   - MID: no collapse.
   - PRE: inside the limits, but more than half the dictionary is dead.
   - PRE at the query tokens, joint run: in normal models 1 to 3, 8 or 9 of about 15 active
     features are on at 90% or more of the query tokens; 2,304 distinct states map to 180 to
     640 patterns; the error on the second layer's input is 0.36 to 0.56. In those models the
     variation among query tokens is 0.2% to 0.6% of what the loss measured. Models whose query
     tokens hold more of it (model 4: 5%; wrong-rule models: 7% and 24%; no-carry: 34%) have
     error 0.008 to 0.065 there.
   - Cause, measured on the saved models (384 inputs; no dictionary trained): share of the
     loss's variance that lies among the query tokens, at the second layer's attention input.

     | Model | Design 1 (one scalar, layers stacked) | Error split by layer only | Vinh's target (unit length per anchor) |
     |---|---|---|---|
     | 1 REF | 0.006 | 0.006 | 0.104 |
     | 2 REF | 0.002 | 0.002 | 0.026 |
     | 3 REF | 0.006 | 0.007 | 0.104 |
     | 4 REF | 0.054 | 0.054 | 0.116 |
     | 8 NOCASC | 0.239 | 0.242 | 0.316 |
     | 9 NOCASC | 0.065 | 0.065 | 0.329 |
     | 10 NOCARRY | 0.338 | 0.339 | 0.320 |

     The stacking of layers was not the cause. Dropping Vinh's per-anchor target was. Design 2
     now uses his target. Whether a dictionary trained on it resolves the query tokens is
     untested.
   - Active features per anchor (target 8): 6.3 to 10.2 per model in the joint run. At PRE
     about 2 on operand digits and 14 to 23 on query tokens.
   - Late models in the primary run: 14.5 to 30.4 active per anchor at MID against 6.3 to
     11.7 for the initial models. The frozen threshold did not hold for them.
6. **Private features earned nothing:** 0% to 2% of the explained variance for initial models
   (6% for the no-carry model at PRE in the joint run).

## Batch 2, design 1 variants (job 55544496): cancelled

Six runs: an alignment term between models' states (three runs), the adapter paper's rule for
adding a model (two runs), and one gate from the mean state (one run). Cancelled after 30
minutes on Dat's instruction. No run reached the end; folders `runs/pop_v1/joint_align1`,
`joint_align01`, `primary_align1`, `primary_paper`, `primary_align1_paper`, `joint_consensus`
hold training logs only. Dead features at PRE at the last logged step were 330 to 424 of 512
in the per-model runs and 174 in the one-gate run; these are mid-training values of unfinished
runs and support nothing.

The same job re-evaluated run 1 with two post-hoc measures (item 4 above). The original
evaluation files of run 1 are in `runs/pop_v1/{primary_s0,joint_s0}/run1_original/`.

## Design 2, first trained runs: schedule test (jobs 55557383 and 55557384)

Nine runs on population 1, all ten models in the initial set, no late model, C = 512, K = 8,
Vinh's unit-length target, seeds 0, 1, 2. Two B200 GPUs, five and four runs sharing a GPU
(no MPS), 3 h 48 min and 2 h 38 min. Scored on fresh confirmation inputs.

| Arm | What it trains |
|---|---|
| staged | dictionary 8,000 steps, then components 8,000 steps on the frozen pattern |
| together | dictionary and components in the same 8,000 steps (Vinh's v3.1 schedule) |
| staged_half | dictionary 4,000 steps, then components 4,000 steps (same step count as together) |

For one seed, staged and together have the same encoder and decoders bit for bit, so only the
components differ between them.

### Staged against all at once

Mean over three seeds, lowest and highest seed in brackets.

| Measure | staged | together | staged_half |
|---|---|---|---|
| Internal error (median over matrices at answer positions, mean over models) | 0.042 (0.037 to 0.046) | 0.064 (0.058 to 0.073) | 0.088 (0.083 to 0.092) |
| Accuracy with every matrix replaced, as a share of clean accuracy, mean over models | 0.907 (0.902 to 0.912) | 0.892 (0.875 to 0.913) | 0.837 (0.795 to 0.868) |
| Same, worst model | 0.771 (0.724 to 0.828) | 0.797 (0.766 to 0.830) | 0.667 (0.610 to 0.711) |
| Activation error (FVU) | 0.037 | 0.037 | 0.053 |
| Effective dictionary size of 512, PRE / MID | 69 / 154 | 69 / 154 | 48 / 128 |

Rule fixed before the runs: a difference is practical if the gap between arm means exceeds the
widest seed-to-seed range inside either arm.

| Pair | Internal error | Accuracy |
|---|---|---|
| staged against together | gap 0.022, seed range 0.014: practical difference, staged lower in all three seeds | gap 0.015, seed range 0.038: within seed noise |
| together against staged_half (equal steps) | gap 0.024, seed range 0.014: practical difference, together lower in all three seeds | gap 0.055, seed range 0.073: within seed noise |
| staged against staged_half | gap 0.046, seed range 0.009: practical difference | gap 0.070, seed range 0.073: within seed noise |

Reading: at an equal number of steps, training everything together gives the lower internal
error. Giving the staged schedule twice the steps gives the lowest. Accuracy does not separate
any two arms. The wall-clock times of these runs (staged 156 to 225 min, together 141 to
200 min, staged_half 105 to 130 min) come from runs sharing a GPU and do not measure the
schedules' cost.

The frozen threshold and the pool-wide BatchTopK gate agree on 99.5% to 99.8% of on/off
decisions (staged and together), and every score is the same to the third decimal under either
gate.

### The stage rules: all nine runs fail R1, R2 and R3

Numbers below are the three staged runs unless stated.

| Rule | Limit | Measured | Verdict |
|---|---|---|---|
| R1 dictionary | every layer's activation FVU at most 0.10, and at most 0.20 at answer positions, for every model | 5 of 10 models pass in each seed. Layer-1 input at answer positions: 0.31 to 0.74 for models 1 to 3. Model 10: 0.15 to 0.22 at the layer-1 input. One-layer model 7: 0.12 at MID | fail |
| R2 health | effective size at least 64, top 1% of features at most 50% of activity, top 10% at most 80%, 4 to 16 active per anchor | PRE: top 10% carry 80.2% to 85.3%; 384 to 388 of 512 features never fire; effective size 66 to 71. MID passes: 496 to 510 alive, effective size 148 to 158, top 10% carry 59% to 61% | fail at PRE |
| R3 components | internal error at most 0.15 and replaced accuracy at least 95% of clean, for every model | Internal error passes for 10 of 10 models (8 to 10 in together). Accuracy passes for 2 or 3 of 10 (1 or 2 in together) | fail |

Replaced accuracy as a share of clean accuracy, staged, mean of three seeds: model 1 0.771,
model 2 0.823, model 3 0.916, model 4 0.847, model 5 0.969, model 6 0.958, model 7 0.930,
model 8 0.932, model 9 0.920, model 10 1.000.

The query-token collapse of design 1 did not return: 8.0 features are active per anchor on
every token kind (PRE: 8.2 on operand digits, 6.9 on `+` and `=`, 8.0 on query tokens), 4 or 5
features are on at 90% of answer positions at PRE and none at MID, and no anchor has nothing
active. The reconstruction at answer positions is still the weak point for models 1 to 3 (R1
row above).

Q1 (staged): a token feature exists at PRE for 12 or 13 of 13 tokens, and 68% to 79% of the
planted token pairs are used (limit 95%): fail. The carry test has 5 to 8 features and 7 to 13
negative pairs against the 20 it needs, so it cannot be scored; its within-feature AUROC is
0.71 to 0.81 against a limit of 0.90. Negative pairs are used at a rate of 14% to 25% (limit
5%): fail.

Under the formulation's rule the pipeline stops here. No threshold, size or step count was
changed after seeing these numbers.

## Task-difficulty survey (job 55565177, one B200, 3 h 04 min)

Dat asked for a task that is really difficult for the toy models. Twenty models were trained,
one seed each, on four tasks. Every task uses the answer format of the addition task: the
model sees `?` at each answer position and never its own earlier answers, so every answer is
computed in one pass. Scores are on 20,000 held-out inputs. Code: `code/tasks.py`,
`code/train_task.py`, `code/task_table.py`; models and logs in `runs/tasks_v2/`.

| Task | Input | Answers |
|---|---|---|
| hop12 | 16 symbols in one ring in random order, written as 16 "symbol, next symbol" tokens in random order, then a start symbol | the symbol 1, 2, ..., 12 steps along the ring |
| mul3 | two 3-digit numbers | the 6 product digits |
| mul4 | two 4-digit numbers | the 8 product digits |
| add15 | two 15-digit numbers | the 16 sum digits |

Share of inputs with every answer right, after 60,000 steps (add15: 20,000 steps). Batch 1,024.
"Wide" is width 256, 8 heads, MLP width 1,024; the others are width 128, 4 heads, MLP width 512.

| Task | 1 layer | 2 layers | 3 layers | 4 layers | 4 layers, wide | 6 layers, wide |
|---|---|---|---|---|---|---|
| hop12 | 0.000 | 0.000 | 0.998 | 0.990 | 1.000 | 1.000 |
| mul3 | 0.031 | 0.972 | 0.975 | 0.988 | 0.948 | 0.956 |
| mul4 | 0.000 | 0.867 | 0.924 | 0.933 | 0.971 | 0.971 |
| add15 | 0.845 | 1.000 | not run | not run | not run | not run |

Per answer:

| Run | Accuracy per answer |
|---|---|
| hop12, 1 layer, hops 1 to 12 | 1.000, 0.777, then 0.079 to 0.087 |
| hop12, 2 layers, hops 1 to 12 | 1.000, 0.999, 0.861, 0.659, 0.482, 0.318, 0.241, 0.222, 0.220, 0.240, 0.293, 0.393 |
| hop12, 3 layers and more | at least 0.998 on every hop |
| mul3, 1 layer, digits 6 to 1 | 0.992, 0.960, 0.194, 0.149, 0.810, 1.000 |
| mul4, 1 layer, digits 8 to 1 | 0.993, 0.973, 0.105, 0.102, 0.099, 0.113, 0.998, 1.000 |
| mul4, 2 layers, digits 8 to 1 | 0.998, 0.991, 0.972, 0.923, 0.974, 1.000, 1.000, 1.000 |
| add15, 1 layer, by carry-chain length 0 / 1 / 2 / 3-4 / 5-8 / 9+ | 1.000, 0.996, 0.997, 0.894, 0.695, 0.530 |

What this supports:

- **hop12 has a wall set by depth.** One layer reaches the first hop and most of the second;
  two layers reach two hops and fade over the next four; three layers reach all twelve. On a
  ring of 16, twelve steps forward is four steps back, which is the likely reason the two-layer
  model's accuracy rises again from hop 9 to hop 12 (not tested).
- **Multiplication is out of reach for one layer only.** Two layers reach 97% (3 by 3) and 87%
  (4 by 4) with every digit right. The 4-by-4 models were still gaining 0.01 to 0.02 in the
  last third of training.
- **15-digit addition is not harder than 5-digit addition for two layers.**
- **No task here defeats a model of three or more layers.** A larger ring is the obvious way
  to raise the wall; that is untested.
- One seed per cell. The differences between 0.95 and 0.99 in the multiplication rows are not
  established.

The first version of the survey (job 55564068, cancelled at step 2,000) used a 6-hop lookup
with 10 symbols and any permutation. It was flawed: a loop of the permutation can close within
six hops, so uncomputed answers sat at 30% to 40% instead of guessing level, and a one-layer
model reached two hops. Its logs are in `runs/tasks_v1_cancelled_at_step2000/`.

MPS (job 55563755): six training processes on one B200 took 14.2 s per 400 steps taking turns
and 7.7 s through MPS; one process alone took 4.6 s. `slurm/tasks.sbatch` starts MPS.

## Lookup population (population 3): trained; rule R0-L not met (job 55607488, one B200, 51 min)

Dat approved building it and then training it as proposed on 13 December. Ten models of width
128: three one-layer, three two-layer, four three-layer, all trained on the true answers for
60,000 steps; two spare three-layer seeds. Code: `code/lookup.py`, `code/stage0_lookup.py`,
`slurm/lookup_population.sbatch`; folder `runs/hop_v1/`. Models 1, 4 and 7 are the survey's.

Stage 0 on 200,000 confirmation inputs and 20,000 input pairs per hop. "Follows" is the share
of pairs, differing by an exchange of two ring symbols that changes hop k and no earlier hop,
in which the model's answer at hop k is right on both inputs. Planted entry per hop: 1 at a
follow rate of 0.90 or more, 0 at 0.02 or less, `-` (not scored) in between. All fixed before
training.

| Model | Layers | Role | All 12 right | Accuracy, hops 1 to 12 | Follows, hops 1 to 12 | Planted row | R0-L |
|---|---|---|---|---|---|---|---|
| 1 | 1 | measured | 0.0000 | 1.00 0.78 0.09 0.08 0.08 0.08 0.08 0.08 0.08 0.08 0.08 0.08 | 1.00 0.70 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 | 1 - 0 0 0 0 0 0 0 0 0 0 | pass |
| 2 | 1 | measured | 0.0000 | 1.00 0.56 0.11 0.08 0.08 0.08 0.08 0.08 0.08 0.08 0.08 0.08 | 1.00 0.46 0.04 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 | 1 - - 0 0 0 0 0 0 0 0 0 | pass |
| 3 | 1 | measured | 0.0000 | 1.00 0.90 0.09 0.09 0.09 0.08 0.09 0.08 0.08 0.09 0.08 0.08 | 1.00 0.84 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 | 1 - 0 0 0 0 0 0 0 0 0 0 | pass |
| 4 | 2 | measured | 0.0003 | 1.00 1.00 0.86 0.66 0.48 0.32 0.24 0.22 0.22 0.24 0.29 0.39 | 1.00 1.00 0.80 0.55 0.33 0.18 0.10 0.09 0.09 0.11 0.16 0.25 | 1 1 - - - - - - - - - - | pass |
| 5 | 2 | measured | 0.0000 | 1.00 1.00 1.00 0.66 0.41 0.25 0.17 0.15 0.14 0.16 0.19 0.24 | 1.00 1.00 1.00 0.57 0.29 0.14 0.07 0.05 0.04 0.06 0.08 0.13 | 1 1 1 - - - - - - - - - | pass |
| 6 | 2 | measured | 0.0000 | 1.00 1.00 1.00 0.82 0.21 0.12 0.11 0.11 0.11 0.11 0.11 0.11 | 1.00 1.00 1.00 0.72 0.10 0.03 0.03 0.03 0.03 0.03 0.03 0.03 | 1 1 1 - - - - - - - - - | pass |
| 7 | 3 | solver | 0.9986 | 1.00 1.00 1.00 1.00 1.00 1.00 1.00 1.00 1.00 1.00 1.00 1.00 | 1.00 1.00 1.00 1.00 1.00 1.00 1.00 1.00 1.00 1.00 1.00 1.00 | 1 1 1 1 1 1 1 1 1 1 1 1 | pass |
| 8 | 3 | solver | 0.9977 | 1.00 1.00 1.00 1.00 1.00 1.00 1.00 1.00 1.00 1.00 1.00 1.00 | 1.00 1.00 1.00 1.00 1.00 1.00 1.00 1.00 1.00 1.00 1.00 1.00 | 1 1 1 1 1 1 1 1 1 1 1 1 | pass |
| 9 | 3 | solver | 0.0008 | 1.00 1.00 0.99 0.87 0.61 0.39 0.26 0.21 0.19 0.20 0.25 0.30 | 1.00 1.00 0.99 0.80 0.49 0.26 0.13 0.07 0.06 0.07 0.12 0.16 | 1 1 1 - - - - - - - - - | **fail** |
| 10 | 3 | solver | 0.9793 | 1.00 1.00 1.00 1.00 0.99 0.99 0.99 1.00 1.00 1.00 1.00 1.00 | 1.00 1.00 1.00 1.00 0.99 0.99 0.99 0.99 1.00 1.00 1.00 1.00 | 1 1 1 1 1 1 1 1 1 1 1 1 | pass |
| 11 (spare) | 3 | solver | 0.0002 | 1.00 1.00 1.00 0.99 0.77 0.40 0.23 0.18 0.16 0.16 0.18 0.24 | 1.00 1.00 1.00 0.98 0.64 0.24 0.10 0.06 0.04 0.04 0.06 0.09 | 1 1 1 1 - - - - - - - - | **fail** |
| 12 (spare) | 3 | solver | 0.0012 | 1.00 1.00 1.00 0.94 0.54 0.35 0.26 0.22 0.23 0.30 0.40 0.51 | 1.00 1.00 1.00 0.897 0.39 0.21 0.13 0.09 0.10 0.16 0.26 0.39 | 1 1 1 - - - - - - - - - | **fail** |

**The rule is not met.** A three-layer model had to get every hop. Models 7, 8 and 10 do.
Model 9 does not, and neither spare does, so the fixed replacement rule has nothing to put in
its place. Three of the six three-layer seeds learn the whole task; the other three stay near
the two-layer level for all 60,000 steps (share of inputs fully right: 0.00 at every logged
step; accuracy at hop 6 rises from about 0.2 to 0.4 and stops).

What the table supports:

- One layer: hop 1 always, hop 2 in part (56% to 90% by seed), hops 3 to 12 at guessing level
  (about 8%; the answer follows the exchange in about 1% of pairs).
- Two layers: hops 1 and 2 always, hop 3 for two of three seeds, later hops in part. No hop of
  a two-layer model gets a planted 0.
- Three layers: all twelve hops for three of six seeds.
- Planted hop entries over the ten models: 50 ones, 29 zeros, 41 not scored. Every zero is in
  a one-layer model.

Depth alone does not decide what a three-layer model computes: models 7 and 9 have the same
shape and differ in behaviour. Model 9's later hops are graded, so it gives no planted zero.

A check of the test on models 1, 4 and 7 with a small CPU sample before training
(`runs/hop_v1/checks/`) gave the same planted rows for those three models.

The decomposition code now reads the lookup task (`code/taskdef.py`). On the addition task the
adapted code reproduces the earlier output exactly (CPU, trained run `sched_staged_s0`, 512
inputs: summary and evaluation file identical). On the lookup task it has run end to end only
at toy sizes on CPU.

Dat's decision after this result: keep model 9 and score it by its measured row; run the
decomposition on the ten models as they are. That is job 55615328 (`S0` all ten, staged,
seed 0, C = 512, K = 8), output in `runs/hop_v1/joint_staged_s0/`.

## Lookup population, first decomposition: fails R1, R3 and Q1 (job 55615328, one B200, 1 h 34 min)

One run: all ten models in `S0`, staged schedule, seed 0, C = 512 features per site, K = 8,
512 inputs per step, 8,000 dictionary steps then 8,000 component steps (the defaults that ran
on addition). Dictionary phase 55 min, component phase 33 min, two evaluations about 5 min
each. No errors. Numbers below are from the confirmation split; the validation split agrees
within 0.003 on every number in the per-model table.

| Rule | Result | What decided it |
|---|---|---|
| R1 dictionary (activation FVU at most 0.10 per layer, 0.20 at answer positions) | **fail** | 0 of 10 models pass; before the MLP the worst layer is 0.33 to 0.42 and answer positions are 0.53 to 0.78 |
| R2 dictionary health | pass | effective size 175 (PRE) and 164 (MID) of 512; busiest 10% of features carry 55% and 56%; 0 and 13 dead; 8.0 active per anchor |
| R3 components (internal FVU at most 0.15; replaced accuracy at least 95% of clean) | **fail** | internal error 0.22 to 0.45; replaced accuracy 0.07 for every model |
| Q1a positive control | **fail** | 13 of 16 start symbols have a tested PRE feature (16 needed); 59% of token features count as used (95% needed) |
| Q1b planted table recovered | not scorable | 3 hop features, all for hop 1, which every model does: 0 negative pairs (20 needed) |
| Q1c negatives unused | not scorable | 0 negative pairs (20 needed) |

Per model. Clean accuracy is the mean over the twelve answer positions, so a one-layer model
that gets hop 1 and part of hop 2 scores about 0.22. Guessing is 1/16 = 0.0625.

| Model | Layers | Clean accuracy | Replaced accuracy | Activation FVU, worst layer, PRE | same, MID | Worst at answer positions, PRE | same, MID | Internal FVU (median, answer positions) |
|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 0.218 | 0.069 | 0.001 | 0.359 | n/a | 0.531 | 0.453 |
| 2 | 1 | 0.200 | 0.068 | 0.001 | 0.389 | n/a | 0.561 | 0.419 |
| 3 | 1 | 0.230 | 0.073 | 0.001 | 0.398 | n/a | 0.550 | 0.432 |
| 4 | 2 | 0.495 | 0.077 | 0.294 | 0.422 | 0.729 | 0.750 | 0.420 |
| 5 | 2 | 0.446 | 0.077 | 0.203 | 0.331 | 0.548 | 0.683 | 0.337 |
| 6 | 2 | 0.404 | 0.074 | 0.171 | 0.334 | 0.546 | 0.720 | 0.225 |
| 7 | 3 | 1.000 | 0.070 | 0.159 | 0.410 | 0.404 | 0.725 | 0.324 |
| 8 | 3 | 1.000 | 0.079 | 0.205 | 0.413 | 0.457 | 0.708 | 0.274 |
| 9 | 3 | 0.522 | 0.082 | 0.272 | 0.404 | 0.592 | 0.781 | 0.379 |
| 10 | 3 | 0.998 | 0.069 | 0.194 | 0.372 | 0.391 | 0.669 | 0.243 |

("n/a": going into layer 1 every answer position holds the same token, so there is no
variance to explain.) The frozen gate and the pool gate give the same numbers to three
decimals (they agree on 99.9% of entries at PRE and 99.8% at MID).

What the 1,024 features (512 per site) are, by the label rule (AUROC at least 0.9 for one cell):

| Label family | Features, PRE | Features, MID | Cells that have a feature |
|---|---|---|---|
| one pair token (key and value) | 284 | 239 | 240 of 240 |
| key | 15 | 12 | 16 of 16 |
| value | 4 | 13 | 16 of 16 |
| start symbol | 14 | 4 | 15 of 16 |
| query token, separator | 5 | 7 | 2 of 2 |
| hop 1 answer | 0 | 3 | 3 of 16 |
| hops 2 to 12, final answer, distance, jumps | 0 | 0 | 0 of 256 |
| no label | 190 | 234 | |

Use test on the token features at PRE (pair, key, value, start; every model should use
them): one-layer models 223 of 951 feature-model pairs count as used (23%), two-layer 617 of
951 (65%), three-layer 1,024 of 1,268 (81%). The three hop-1 features are used in 23 of 30
pairs.

Training curves: the dictionary's activation error stops falling at step 5,000 (MID 0.328
there, 0.326 at the end; PRE 0.077 and 0.075). The components' internal error over all
anchors stops at step 6,000 (PRE 0.044, MID 0.154).

What this supports:

- The run fails at the first stage rule. By the formulation the pipeline stops there; the
  later numbers are descriptive only.
- The question the population was built for (are hop-k features used by the models that do
  hop k and not by the others) was not tested: the dictionary has no feature for any hop
  after the first, so there is no negative to score.
- More steps at this size would not change it: both curves are flat for the last third of
  training.

My reading, not a measurement: the dictionary is too small for this task. The task has 240
different pair tokens and the dictionary gives each one its own feature at both sites, which
takes half of it. What the models compute beyond token identity is left unexplained, and with
a quarter to three quarters of the variance missing at the answer positions the replaced
models cannot answer. Addition has 13 tokens, so it never paid this cost. A larger dictionary
(C, K or both) would be a new named arm, not a repair of this run.

Dat approved that arm on 14 December ("okay start doing that then use 2 gpus").

## Lookup population, larger dictionary: still fails R1, R3 and Q1 (jobs 55634787 and 55634788, one B200 each)

Two runs on the same ten models, staged, seed 0, C = 2,048 features per site: K = 8
(`runs/hop_v1/joint_staged_C2048_K8_s0/`, 2 h 12 min) and K = 32
(`runs/hop_v1/joint_staged_C2048_K32_s0/`, 2 h 31 min). Everything else as in job 55615328.
Code snapshot `runs/_code/lookup_bigdict_1214_0053`. Training took 1 h 52 min in both
(dictionary 58 min, components 54 min); the rest is evaluation. Both passed a memory
pre-flight added to `slurm/pipeline.sbatch`. Confirmation split; the validation split agrees
within 0.005.

| | C = 512, K = 8 (job 55615328) | C = 2,048, K = 8 | C = 2,048, K = 32 | Limit |
|---|---|---|---|---|
| R1 dictionary | fail | fail | fail | |
| Activation FVU before the MLP, worst layer, range over models | 0.33 to 0.42 | 0.28 to 0.40 | 0.19 to 0.34 | 0.10 |
| Same at answer positions | 0.53 to 0.78 | 0.41 to 0.73 | 0.18 to 0.60 | 0.20 |
| Activation FVU before attention, worst layer | 0.001 to 0.29 | 0.001 to 0.28 | 0.002 to 0.20 | 0.10 |
| R2 health | pass | pass | pass | |
| Effective size, PRE and MID | 175, 164 of 512 | 383, 338 of 2,048 | 525, 493 of 2,048 | at least C/8 |
| Share of the busiest 10% of features | 55%, 56% | 68%, 76% | 63%, 71% | 80% |
| Dead features | 0, 13 | 86, 176 | 12, 6 | |
| R3 components | fail | fail | fail | |
| Internal FVU, median at answer positions, range over models | 0.22 to 0.45 | 0.19 to 0.41 | 0.08 to 0.17 | 0.15 |
| Accuracy with all matrices replaced | 0.07 to 0.08 | 0.07 to 0.12 | 0.07 to 0.15 | 95% of clean (0.20 to 1.00) |
| Q1a: start symbols with a tested PRE feature; token features used | 13 of 16; 59% | 15 of 16; 58% | 15 of 16; 41% | 16; 95% |
| Q1b, Q1c: negative pairs | 0 | 0 | 3 | 20 |

Per model, accuracy with all matrices replaced (clean accuracy in the first column):

| Model | Layers | Clean | C = 512, K = 8 | C = 2,048, K = 8 | C = 2,048, K = 32 |
|---|---|---|---|---|---|
| 1 | 1 | 0.218 | 0.069 | 0.068 | 0.068 |
| 2 | 1 | 0.200 | 0.068 | 0.070 | 0.076 |
| 3 | 1 | 0.230 | 0.073 | 0.081 | 0.082 |
| 4 | 2 | 0.495 | 0.077 | 0.119 | 0.143 |
| 5 | 2 | 0.446 | 0.077 | 0.091 | 0.097 |
| 6 | 2 | 0.404 | 0.074 | 0.102 | 0.123 |
| 7 | 3 | 1.000 | 0.070 | 0.098 | 0.137 |
| 8 | 3 | 1.000 | 0.079 | 0.098 | 0.145 |
| 9 | 3 | 0.522 | 0.082 | 0.112 | 0.128 |
| 10 | 3 | 0.998 | 0.069 | 0.108 | 0.130 |

What the features are (per run, both sites together):

| Label family | C = 512, K = 8 (1,024 features) | C = 2,048, K = 8 (4,096) | C = 2,048, K = 32 (4,096) |
|---|---|---|---|
| one pair token | 523 | 694 | 1,201 |
| key, value, start symbol | 62 | 61 | 92 |
| query token, separator | 12 | 9 | 47 |
| hop 1 answer | 3 (3 of 16 cells) | 16 (9 of 16) | 36 (12 of 16) |
| a later hop | 0 | 1 (hop 2 = 9) | 1 (hop 12 = 1) |
| distance, jumps, final answer | 0 | 0 | 0 |
| no label | 424 | 3,315 | 2,719 |

The two later-hop features, one each, are too few to score and are reported as observations:

- K = 8 run, the hop-2 feature: counted as used by models 4 to 10 (all seven that do hop 2)
  and by none of models 1 to 3 (which get hop 2 on 56% to 90% of inputs; not scored).
- K = 32 run, the hop-12 feature: counted as used by models 7, 8 and 10 (the three that do
  hop 12) and by none of the other seven (planted 0 for models 1 to 3; not scored for 4, 5,
  6 and 9). Within-feature AUROC 1.0 on 3 negative pairs; the rule needs 5 features and 20.

What this supports:

- Dictionary size was not the cause. Four times the features at the same K moves the
  activation error before the MLP from 0.33 to 0.42 down to 0.28 to 0.40.
- More active features per anchor lowers both errors. With K = 32 the internal error passes
  its limit for nine of ten models, and replaced accuracy is still 0.07 to 0.15.
- So a small error in each matrix on its own does not give a working model when every
  matrix is replaced at once. Which matrices are responsible: see the next section.
- The planted-table question remains untested on this task: the dictionary names tokens and
  the hop-1 answer and almost nothing after that.

### Which replaced matrices break a model (CPU check, K = 32 run)

`code/replace_by_group.py` on 256 confirmation inputs, run `joint_staged_C2048_K32_s0`, one
model per depth; output in `runs/hop_v1/checks/replace_by_group_C2048_K32.json`. Each cell is
accuracy over the twelve hops, then accuracy at hop 1.

| Matrices replaced by their components | Model 1 (1 layer) | Model 4 (2 layers) | Model 7 (3 layers) |
|---|---|---|---|
| none (real weights) | 0.218, 1.000 | 0.495, 1.000 | 1.000, 1.000 |
| all | 0.070, 0.059 | 0.141, 0.867 | 0.127, 0.500 |
| attention only (q, k, v, o) | 0.095, 0.242 | 0.201, 0.953 | 0.247, 0.930 |
| MLP only (gate, up, down) | 0.069, 0.051 | 0.137, 0.828 | 0.166, 0.488 |
| only q, every layer | 0.218, 1.000 | 0.486, 1.000 | 0.955, 1.000 |
| only k, every layer | 0.219, 1.000 | 0.474, 1.000 | 0.817, 1.000 |
| only v, every layer | 0.215, 1.000 | 0.453, 1.000 | 0.855, 1.000 |
| only o, every layer | 0.098, 0.242 | 0.203, 0.957 | 0.288, 0.934 |
| only gate, every layer | 0.073, 0.094 | 0.178, 0.894 | 0.293, 0.812 |
| only up, every layer | 0.135, 0.644 | 0.264, 0.965 | 0.550, 0.699 |
| only down, every layer | 0.090, 0.258 | 0.162, 0.859 | 0.425, 0.965 |
| only layer 1 | 0.070, 0.059 | 0.142, 0.781 | 0.596, 0.992 |
| only layer 2 | | 0.180, 0.844 | 0.221, 0.762 |
| only layer 3 | | | 0.247, 0.734 |

Relative squared error of each replaced output at the answer positions (error energy over
output energy): q, k and v 0.000 to 0.033; o 0.02 to 0.17; gate 0.03 to 0.09; up 0.05 to
0.16; down 0.015 to 0.22.

What this supports:

- The query, key and value matrices are reproduced almost exactly and replacing them alone
  costs little.
- The damage comes from the attention output matrix and the three MLP matrices. Any one of
  them alone is enough to break the later hops.
- A small error is enough: in model 1, replacing only the MLP gate matrix, whose output is
  off by 3% of its energy at the answer positions, takes hop 1 from 100% to 9%.

My reading, not a measurement: what these models compute sits in a small part of those
outputs, and the squared-error loss is met by the large part (which token is where). So a low
reconstruction error does not imply a working model here, and the replaced-model test is a
much harder bar than either error.

### The pass marks against Vinh's

Checked on 14 December in the owner's repository (read only, newest commit `6aa82fd`).

| | This experiment's rule | Vinh's pilot gate (Experiment D, 10M) | Vinh's measured values |
|---|---|---|---|
| Activation FVU | at most 0.10 per layer | mean at most 0.85 | 0.42 mean at 100M tokens, three models; 0.56 and 0.59 in the pilot |
| Internal FVU | median at answer positions at most 0.15 | mean at most 0.85 | 0.45 mean (max 0.69) at 100M; 0.52 and 0.62 in the pilot |
| Effective size | at least C/8 | at least 1,024 of 8,192 (C/8) | 2,335 and 1,828 |
| Busiest 1% and 10% | 50%, 80% | 50%, 80% | 18% to 23%, 56% to 62% |
| Model with all matrices replaced | at least 95% of clean accuracy | no such test found | |

Sources: `docs/multimodel/results/aspd_v31_layer_masking_b.md` (100M milestone) and
`docs/multimodel/results/aspd_experiment_d_gemma_meditron/pilot_10m/README.md`. The search for
a replaced-model test was a text search of the v3.1 specification and the result documents,
not a reading of every report.

By Vinh's gates all three lookup runs pass (mean activation FVU over models 0.07 and 0.33,
0.07 and 0.28, 0.05 and 0.20 at PRE and MID; mean internal FVU over all matrices 0.11, 0.11,
0.05). The thresholds 0.10, 0.15, 0.20 and 95% were set by me in the formulation, before any
run; they are not his. Changing them is Dat's decision and would be a change to the rules,
to be stated as such.

What Vinh did fix, and when (his reports): the gate collapse of 6 to 8 November (effective
size about 46 of 8,192, the busiest 1% of features taking 99.7% of firings) by standardising
the scores over features at each anchor before the gate, dropping the nested (Matryoshka)
loss and using the unit-length target. Design 2 has all three, and R2 passes here. His 25
October audit of the earlier two-model version found internal FVU near 0.50 and named two
causes: the component loss cannot train the encoder (the pattern is detached), and the nested
loss concentrated capacity. The reconstruction error has stayed near 0.45 since.

## Lookup population, answer-position arm: fails R1, R2, R3 and Q1; fails Vinh's health gates (job 55648208, one B200, 1 h 28 min)

Dat approved this on 14 December ("okay do find it then go ahead for both"), together with
building the parent-set analysis on the addition runs.

What changes, fixed before the run: the decomposition sees only the twelve answer positions
of each input (`--anchors answer` in `pipeline.py`). Encoder inputs, reconstruction targets
and matrix inputs and outputs are taken there; nothing is learned at the pair, start or '='
positions. Two runs share one GPU through MPS: C = 512 with K = 8
(`runs/hop_v1/ans_staged_C512_K8_s0/`) and C = 2,048 with K = 32
(`runs/hop_v1/ans_staged_C2048_K32_s0/`). All ten models in `S0`, staged, seed 0, 512 inputs
per step (6,144 anchors instead of 15,360), 8,000 + 8,000 steps. Code snapshot
`runs/_code/lookup_answer_1214_0442`.

A first submission (job 55647427) was cancelled by me after 17 minutes and its partial
output moved to `runs/hop_v1/_aborted_55647427/`. Two things showed in its training log at
step 500 to 2,500. (1) A fault in my new code: the AuxK term divided by the variance of a
remainder that is (near) zero on the one constant layer, and read 83 to 951 where it reads
1 to 2 in every other run. Fixed: AuxK leaves out a layer whose target is constant
(`varies` in `pipeline.py`); with every position as anchor the trained state is unchanged
(CPU, 430 steps, AuxK active). (2) In the C = 512, K = 8 run, 503 of 512 features at PRE and
482 at MID had stopped firing by step 500, and stayed so to step 2,500. A small CPU run
(700 steps) shows the same early collapse with and without the fix (87 of 96 dead at both
sites), so the fault in (1) does not start it. It did stop the recovery: in the resubmitted
job the same run starts the same way (493 and 480 dead at step 500) and AuxK then brings
features back (275 and 159 dead at step 4,000, activation error at MID from 0.76 to 0.55).
I told Dat at 04:50 that I expected this run to fail the health rule; that was said before
the resubmitted run had got far enough to show the recovery.

How it is scored, also fixed before the run:

- R1 to R3 and the health numbers are computed over the answer anchors. In the R3 test the
  matrix outputs are replaced at the answer positions only; elsewhere the model runs as is.
- The first layer's attention input is the same vector at every answer position (one token,
  rotary positions). There the error is divided by the target's energy instead of its
  variance, so the constant is still learned.
- Q1(a), positive control: no token varies at these anchors, and every model does hop 1. The
  control is the hop-1 family at either site: all 16 hop-1 cells have a tested feature and
  at least 95% of hop-1 feature-model pairs count as used. Q1(b) and Q1(c) are unchanged.
- Every number is reported against both sets of pass marks (this experiment's and Vinh's).

Checks before submitting (CPU): with `--anchors all` the changed code gives the same trained
state as the previous snapshot on a small addition run, and the same evaluation summary and
file on the trained run `sched_staged_s0` (512 inputs, 360 rows). With `--anchors answer` a
40-step run and its evaluation go through end to end. `slurm/pipeline.sbatch` now starts MPS
when it is given more than one run.

### Results (confirmation split, 4,096 inputs, 49,152 anchors)

Job COMPLETED, pre-flight ok on both runs. Compared with the all-position run of the same
size (C = 2,048, K = 32, job 55634788), whose numbers are restated at the answer positions.

| Quantity | All positions, C 2,048, K 32 | Answer only, C 512, K 8 | Answer only, C 2,048, K 32 | This experiment's mark | Vinh's gate |
|---|---|---|---|---|---|
| Activation FVU, mean over models, PRE / MID | 0.05 / 0.20 | 0.17 / 0.54 | 0.10 / 0.22 | none on the mean | at most 0.85 |
| Activation FVU before the MLP at answer positions, worst layer, range over models | 0.18 to 0.60 | 0.46 to 0.75 | 0.09 to 0.54 | at most 0.20 | none |
| Internal FVU, mean over all matrices | 0.05 | 0.19 | 0.04 | none on the mean | at most 0.85 |
| Internal FVU at answer positions, median per model, range | 0.08 to 0.17 | 0.13 to 0.37 | 0.02 to 0.10 | at most 0.15 | none |
| Accuracy with all matrices replaced, range over models (clean 0.20 to 1.00, guessing 0.06) | 0.07 to 0.15 | 0.07 to 0.12 | 0.09 to 0.33 | at least 95% of clean | none found |
| Effective size, PRE / MID | 525 / 493 | 14 / 20 | 82 / 182 | at least C/8 (256, or 64 for C 512) | the same |
| Share of firings in the top 10% of features, PRE / MID | 63% / 71% | 99% / 97% | 99.5% / 88% | at most 80% | the same |
| Share in the top 1%, PRE / MID | 26% / 18% | 62% / 58% | 60% / 41% | at most 50% | the same |
| Features that never fire on this split, PRE / MID | 12 / 6 | 393 / 311 | 1,013 / 234 | reported | reported |
| Hop-1 cells with a feature (of 16) | 12 | 8 | 15 | 16 | none |
| Features for hops 2 to 12 | 1 | 0 | 3 | at least 5 to score Q1(b) | none |

In the R3 row the two arms are not the same test: the answer-only runs replace matrix
outputs at the twelve answer positions and leave the other eighteen as they are.

Verdict by this experiment's rules: R1 fails, R2 fails, R3 fails (in the larger run the
internal part is within the mark for all ten models; the replaced accuracy is not), Q1(a)
fails (8 and 15 of 16 hop-1 cells; 41% and 59% of hop-1 feature-model pairs count as used,
mark 95%), Q1(b) and Q1(c) cannot be scored (0 and 3 pairs where the mechanism is absent,
at least 20 needed). Verdict by Vinh's gates: both error gates pass; the health gates fail
in both runs. The all-position lookup runs pass his gates; the addition runs miss one of
them narrowly (see Corrections), so these are the first runs that fail his health gates by
a wide margin.

Replaced accuracy per model in the larger run (clean in brackets): 0.09 (0.22), 0.11 (0.20),
0.09 (0.23), 0.21 (0.49), 0.22 (0.45), 0.21 (0.40), 0.33 (1.00), 0.28 (1.00), 0.21 (0.52),
0.28 (1.00).

Labels in the larger run: hop1 28, query 30, hop2 2, hop12 1, no label 4,035. In the smaller
run: hop1 10, query 12, no label 1,002. The three later-hop features, all at MID:

| Feature | Models where the hop is present | Counted as used | Models where it is absent | Counted as used |
|---|---|---|---|---|
| hop2 = 3 (MID 783) | 4 to 10 | 5, 6, 7, 8, 9, 10 (not 4) | none clear (1 to 3 partial) | none of 1 to 3 |
| hop2 = 14 (MID 1966) | 4 to 10 | 4, 5, 7, 8, 9, 10 (not 6) | none clear (1 to 3 partial) | none of 1 to 3 |
| hop12 = 1 (MID 1834) | 7, 8, 10 | 7, 8 (not 10) | 1, 2, 3 | none |

What the health numbers show: at PRE in the larger run, 18 of the 32 active features are on
at 90% or more of the anchors (8 at MID). The all-position run has 20 such features at its
answer positions at PRE, where those positions are 12 of 30 anchors. With only answer
positions as anchors they fill more than half of the budget, and the concentration marks
count them.

What this supports: restricting the decomposition to the answer positions does not produce
features for the later hops (3 of 176 cells), and it costs the dictionary its health by
both standards. It raises the replaced accuracy in the larger run (0.09 to 0.33 against
0.07 to 0.15), under an easier test, and nowhere near the mark.

Two columns printed by this arm are not valid and are not used by any rule: the `write`
share at PRE and the `anc` number in `pipeline.log` both divide by the variance of the
constant first layer (values of 1e5 to 1e9 and of -5e7). Left as they are in the run's
files; to be fixed in code before any further answer-only run.

## Why the later hops have no feature: the states the dictionary sees do not carry them (CPU check, 3 min)

`code/probe_hops.py`, output `runs/hop_v1/checks/probe_hops.json`. Not a decomposition and
not a rule: a check on the ten frozen lookup models. For each model, each site the
decomposition sees (PRE l: attention input of layer l; MID l: MLP input of layer l) and each
hop k, a multinomial logistic probe reads the hop-k answer (16 classes) from the model's own
state at the hop-k answer position. Fitted on 2,048 confirmation inputs, scored on 2,048
others. Guessing is 0.06. The model's own accuracy is what its last layer's output carries.

| Models | Quantity | Hop 1 | Hop 2 | Hop 3 | Hop 4 | Hops 5 to 12 (mean) |
|---|---|---|---|---|---|---|
| 7, 8, 10 (three layers) | model's own accuracy | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| | probe at the best site (MLP input of layer 3) | 1.00 | 0.98 to 1.00 | 0.45 to 0.73 | 0.21 to 0.27 | 0.15 to 0.18 |
| | probe at the MLP input of layer 2 | 1.00 | 0.10 to 0.24 | 0.08 to 0.09 | 0.07 to 0.08 | 0.07 to 0.08 |
| 4, 5, 6 (two layers) | model's own accuracy | 1.00 | 1.00 | 0.86 to 1.00 | 0.65 to 0.83 | 0.12 to 0.30 |
| | probe at the best site (MLP input of layer 2) | 1.00 | 0.51 to 0.88 | 0.09 to 0.15 | 0.08 | 0.08 to 0.09 |
| 1, 2, 3 (one layer) | model's own accuracy | 1.00 | 0.56 to 0.91 | 0.09 to 0.11 | 0.08 | 0.08 |
| | probe at the best site (MLP input of layer 1) | 0.10 to 0.19 | 0.07 to 0.08 | 0.06 to 0.07 | 0.07 | 0.07 |

Every attention input of layer 1 and every site of layer 1 in the deeper models is at
guessing for every hop. Model 9 (three layers, later hops not learned): probe at the MLP
input of layer 3 reads hop 1 at 1.00, hop 2 at 0.91, hop 3 at 0.31, later hops at 0.10.

What this supports: in every model the answer of a hop becomes linearly readable only after
the last MLP, apart from hop 1 (and hop 2 in the deeper models) at the last MLP input. The
last layer's output is not a site of the decomposition: the sites are the inputs of the
matrices, as in Vinh's design. The dictionary is trained to rebuild those inputs, so it has
no direction to assign to "hop k = s" for k of 3 or more, at any size or sparsity. This
matches what the five lookup runs found: many hop-1 features, a few hop-2 features (all at
MID), one hop-12 feature, nothing for hops 3 to 11.

What follows for the lookup population: the planted table (which model does which hop)
cannot be scored through hop-labelled features at these sites, whatever the dictionary.
The missing features are a property of the task and the sites, not a failure of the
decomposition. The failures of R1 and R3 (reconstruction error, replaced accuracy) are
separate and stand.

What it does not show: that the models hold nothing about later hops before the last MLP.
The last MLP computes the answer from its input, so the information is there in a form a
linear probe does not read.

## Attention-message test on addition, after Vinh's month-retrieval study (CPU)

Approved by Dat on 14 December ("ok do that then"). `code/head_message.py`, output
`runs/pop_v1/sched_staged_s0/checks/head_message.json`. It follows the "Month retrieval
extension" of Vinh's Experiment B (29 November, branch `experiment-d/main500m-from-25m`,
read only): find the attention head that carries a field from its source tokens to the
token that answers, swap that one message between matched inputs, and see what follows it.

Fixed before the full run (a run on 8 and 16 triples was made first to see that the code
goes through; its numbers are not used):

- **Matched triples**, equal except for one operand digit j: recipient R; donor Dc whose
  digit j has the other carry state (sum of 10 or more against 8 or less), so the true
  carry into digit k flips; donor Ds whose digit j has another value and the same carry
  state. Arm `carry`: j = k - 1, k = 2..6. Arm `cascade`: j = k - 2, digit k - 1 sums to 9,
  k = 3..6. 128 triples per digit for selection (discovery split), 256 per digit for
  measurement (confirmation split).
- **Intervention**, as in Vinh's study: at one head and the answer token of digit k, remove
  the part of the head's output that comes from the two tokens of digit j, and insert the
  donor's mean value at the recipient's attention mass. The head's attention weights stay
  as in the clean run; everything after is recomputed.
- **Endpoint**: the logit of the answer digit under the flipped carry minus the logit of
  the recipient's digit, patched minus clean. Primary contrast: shift with Dc minus shift
  with Ds, 95% interval over 2,000 resamples of triples. Also: the share of the clean
  difference that the one message moves ("transfer"), and how often the model's answer
  becomes the donor's.
- **Selection**: the head with the largest contrast on discovery triples, one per model and
  arm; the second-best is carried along as the control head. Departure from Vinh: he
  screens by message norm and by gradient because his models have thousands of heads; with
  eight heads the intervention itself is the screen. A reference arm swaps the same span in
  every head of every layer.
- **Expected from Stage 0** (measured before any of this): the one-step carry is used by
  models 1 to 9 and not by model 10; the cascade by models 1 to 7 and not by 8, 9, 10.
- **Dictionary**: the shared on/off pattern at the answer token is recomputed by the trained
  encoder from the patched states, every model patched at its own selected head. A feature
  "switches" on a triple when it differs between R and Dc and takes Dc's value after the
  patch. Reported for every feature that differs on at least 20 triples, and for the
  features that are on exactly when the carry arrives (or exactly when it does not) in at
  least 95% of the inputs. Control: the same patch with the Ds donor should leave them as
  they are. The attention inputs (PRE) of the patched layer and below cannot change by
  construction, so PRE features can respond only in the all-heads arm.
- No pass mark beyond the intervals and the controls. Descriptive, on toy models.

### Results (confirmation split; 1,280 triples in the carry arm, 1,024 in the cascade arm)

Trace checks on all ten models: the head outputs rebuilt from attention weights and values
equal the recorded input of the output projection exactly, and the logits of the traced path
agree with the default path to 6e-7 of the largest logit. The whole run was repeated once
and gave the same numbers. Logits of these models run into the thousands, so the shifts are
large in absolute terms; "transfer" is the share of the clean difference between R and Dc
that the one message moves.

**Carry arm** (the digit pair directly below). Contrast: shift with the changed-carry donor
minus shift with the same-carry donor, in logits, with its 95% interval.

| Model | Head | Attention on the pair below | Contrast | Second-best head | Transfer, this head (all heads) | Answer becomes the donor's |
|---|---|---|---|---|---|---|
| 1 REF | L2 H2 | 0.99 | 36.3 [36.3, 36.4] | 0.2 | 1.00 (1.00) | 1,280 of 1,280 |
| 2 REF | L2 H0 | 0.99 | 36.5 [36.4, 36.5] | 0.1 | 1.00 (1.00) | 1,280 of 1,280 |
| 3 REF | L2 H3 | 1.00 | 38.4 [38.0, 38.7] | 0.4 | 1.06 (1.00) | 1,280 of 1,280 |
| 4 REF | L2 H2 | 0.96 | 35.9 [35.8, 36.0] | 12.7 | 0.97 (0.88) | 1,280 of 1,280 |
| 5 SHALLOW | L1 H1 | 1.00 | 93.5 [93.0, 94.0] | 0.0 | 1.00 (1.00) | 1,280 of 1,280 |
| 6 SHALLOW | L1 H2 | 0.99 | 83.3 [82.8, 83.9] | 0.2 | 1.00 (1.00) | 1,280 of 1,280 |
| 7 SHALLOW | L1 H3 | 0.97 | 53.9 [53.3, 54.4] | 2.1 | 0.95 (1.00) | 1,279 of 1,280 |
| 8 NOCASC | L2 H2 | 0.65 | 17.6 [16.9, 18.4] | 11.5 | 0.48 (0.99) | 811 of 1,280 (all heads: 1,280) |
| 9 NOCASC | L2 H1 | 0.70 | 21.0 [20.1, 22.0] | 15.2 | 0.57 (0.99) | 700 of 1,280 (all heads: 1,280) |
| 10 NOCARRY | L1 H3 | 0.04 | 0.03 [-0.00, 0.07] | -0.0 | not defined | its answer never differs between R and Dc |

**Cascade arm** (the pair two below; the pair in between sums to 9).

| Model | Head | Attention on the pair two below | Contrast | Second-best head | Transfer, this head (all heads) | Answer becomes the donor's |
|---|---|---|---|---|---|---|
| 1 REF | L2 H2 | 0.99 | 36.4 [36.4, 36.5] | 0.0 | 1.00 (1.00) | 1,024 of 1,024 |
| 2 REF | L2 H0 | 0.99 | 36.6 [36.5, 36.6] | 0.0 | 1.00 (1.00) | 1,024 of 1,024 |
| 3 REF | L2 H3 | 1.00 | 38.3 [38.0, 38.8] | 0.0 | 1.06 (1.00) | 1,024 of 1,024 |
| 4 REF | L2 H2 | 0.80 | 33.4 [33.3, 33.6] | 26.2 | 0.91 (0.89) | 1,024 of 1,024 |
| 5 SHALLOW | L1 H2 | 1.00 | 79.1 [78.2, 79.9] | 1.3 | 0.98 (1.00) | 1,024 of 1,024 |
| 6 SHALLOW | L1 H0 | 1.00 | 71.7 [70.8, 72.6] | 2.1 | 0.96 (1.00) | 1,022 of 1,024 |
| 7 SHALLOW | L1 H2 | 0.35 | 43.3 [42.7, 43.9] | 0.1 | 1.00 (1.00) | 1,018 of 1,021 |
| 8 NOCASC | L2 H2 | 0.00 | 0.02 [0.02, 0.02] | 0.0 | not defined | its answer never differs |
| 9 NOCASC | L2 H0 | 0.00 | 0.04 [0.04, 0.05] | 0.0 | not defined | its answer never differs |
| 10 NOCARRY | L2 H3 | 0.14 | 0.00 [-0.00, 0.00] | -0.0 | not defined | its answer never differs |

Shift with the same-carry donor (the control), selected head: 0.00 in every two-layer model;
-0.06 to 0.90 logits in the one-layer models, against 43 to 93. Removing the message moves
the model's own margin by 4 to 44 logits more than a random change of the same size in
models 1 to 9 (carry arm) and 1 to 7 (cascade arm); by 0.01 or less in the others.

For models 8 and 9 the cascade contrast has an interval that excludes zero. It is 0.02 and
0.04 logits, a thousandth of the 33 to 79 of the models that do the cascade, their attention
on the source is 0.002 to 0.003 and their answer never changes. Read as absent.

What the head tables show:

- **The test finds the planted table in both arms, 10 of 10 models.** One-step carry: a
  message from the pair below in models 1 to 9, nothing in model 10. Cascade: a message from
  the pair two below in models 1 to 7, nothing in 8, 9, 10. This is what Stage 0 measured
  from behaviour alone.
- **Two-layer sum models (REF): one head does both.** The same layer-2 head carries the
  carry in both arms. Its attention is on the pair directly below (0.96 to 1.00) when that
  pair does not sum to 9, and on the pair two below (0.80 to 1.00) when it does. All of that
  attention is on the second operand's token. Model 4 splits the message over two heads.
- **One-layer sum models (SHALLOW): one head per distance.** The head that carries the pair
  below is not the head that carries the pair two below (model 5: H1 and H2; model 6: H2 and
  H0; model 7: H3 and H2). These heads read both operand tokens (about 0.75 on the second
  operand, the rest on the first).
- **One-step models (NOCASC):** two layer-2 heads share the one-step message; none looks
  past a nine.

**Dictionary.** One feature, MID 36 (labelled G1@q2 by its best cell), is on exactly when
the carry arrives at the answer position, at every digit and in both arms (agreement 1.00
on R and on Dc). PRE 490 and PRE 232 do the same at the attention input (on with the carry,
and on without it).

| MID 36 after the patch | Carry arm | Cascade arm |
|---|---|---|
| Donor has the carry, recipient not: feature turns on (one head per model) | 100% of 661 | 100% of 497 |
| Recipient has the carry, donor not: feature turns off (one head per model) | 28% of 619 | 43% of 527 |
| Same, all heads | 85% | 98% |
| Changed by the same-carry donor | 0.08% | 0.0% |
| Turns on when one model alone is patched: models 1, 2, 3 | 100% each | 100% each |
| model 4 | 70% | 33% |
| models 5, 6, 7 | 81%, 70%, 30% | 0%, 0.4%, 0% |
| models 8, 9, 10 | 0%, 0.3%, 0% | 0% |
| Turns off when one model alone is patched | never | never |

Over all features that differ between R and Dc at MID (about 5.4 per triple in the carry
arm, 6.0 in the cascade arm): 63% and 83% take the donor's value with one head per model,
98% and 99% with all heads; features equal in R and Dc stay as they are in 99.4% and 99.9%.
The two PRE features cannot respond to a patch in the layer they feed (by construction);
with all heads they switch in 99% to 100%. In the cascade arm MID 113 (labelled P1@q2; it
is on when the nine below receives no carry) and MID 31 switch in 100% and 99%.

In the MLP that receives the message, the read of MID 36's components (v-transpose x at the
gate and up matrices) moves 0.77 to 1.03 of the way to the donor's value in models 1 to 8
of the carry arm (model 9: 0.92 and 0.22), and 0.00 to 0.03 with the same-carry donor. In
the cascade arm it is 0.81 to 1.00 in models 1 to 4 and mixed in the one-layer models
(-0.33 to 1.02). For model 10 the ratio has no meaning (nothing differs).

What the dictionary part shows:

- The dictionary has a carry feature that follows the attention message, and only when the
  message changes the carry: the control donor leaves it alone.
- The shared feature turns on if one model's state says the carry arrives, and turns off
  only when the signal is gone from all of them. The models it is read from are the
  two-layer sum models: any one of models 1 to 3 alone turns it on, a one-layer model alone
  does so only in the carry arm, and models 8 to 10 never do.
- So the feature being on does not by itself say that every model computes the carry. In
  the cascade arm it is on for inputs where models 8, 9 and 10 compute no carry at all.
  Which models use it is what the use test and the head test answer, not the pattern.

Limits: toy models; one decomposition run (C = 512, K = 8, seed 0); no pass mark set
beforehand; cascades through two or more nines not tested; the first step (layer 1 forming
the pair's state at the second operand's token, where the features labelled G@e sit) is
not tested; the dictionary result with one head per model mixes ten patches of unequal
completeness (models 8 and 9 are half patched in the carry arm).

## Parent sets on the addition run: first look (CPU, 10 min)

Approved by Dat on 14 December. Run `runs/pop_v1/sched_staged_s0` (population 1, addition,
all ten models in `S0`, C = 512, K = 8; the run that fails R1 to R3 by this experiment's marks.
By Vinh's gates it passes both error gates (mean activation FVU 0.04, internal 0.04 against
0.85), effective size and the top-1% share, and misses the top-10% share at PRE: 81.7%
against 80%). The analysis is Dat's post-hoc package (branch
`analysis/posthoc-parent-sets`, used as it is, nothing in it changed) with a new backend for
toy runs: `code/posthoc_run.py`, config `posthoc/pop_v1_parents_v1.yaml`, output in
`runs/pop_v1/sched_staged_s0/posthoc_v1/`, reader `code/posthoc_summary.py`
(`toy_summary.json`). Gate: the encoder's natural pool-wide BatchTopK. Settings follow the
approved real-run config; `tau_rep` = 0.17 by the same rule (half of sqrt((1 - FVU)/K)).
No pass mark was set for this analysis, so everything here is descriptive.

Size: 73,728 anchors for importance, 36,864 separate anchors for edges; 344 gates pass the
screen (a representative in at least two models, at least 50 firings); 114,880 edge records
from 110,971 backward passes; 309,600 comparisons (one per anchor, gate and model pair).
First-order check on 50 records: the edge score has the sign of the exact ablation in 46,
median ratio 0.995 (quartiles 0.63 and 1.28).

Agreement of the parent sets of two models for the same gate at the same anchor (Jaccard of
parent gate sets, higher is closer; total variation of parent distributions, lower is closer):

| Pair of models | Jaccard | Total variation |
|---|---|---|
| Same group (same recipe, different seed) | 0.55 | 0.38 |
| Different group, same depth | 0.38 | 0.45 |
| Different group, different depth | 0.27 | 0.51 |

For gates labelled with a planted mechanism, pairs of different groups and the same depth:

| Family (gates) | Both models have the mechanism | One has it, one does not |
|---|---|---|
| carry1 (6) | Jaccard 0.62, TV 0.45 (880 records) | Jaccard 0.58, TV 0.50 (640 records) |
| nine_below (2) | no such pair in this population | Jaccard 0.06, TV 0.61 (340 records) |

For comparison, nine_below pairs of the same group agree at Jaccard 0.41, TV 0.39.

What this supports:

- The parent-set analysis runs on the toy runs end to end, on CPU.
- Parent sets are closer between models of the same recipe than between recipes, and
  furthest apart between one-layer and two-layer models. Two seeds of the same recipe still
  share only about half of their parent gates.
- Where one model lacks a planted mechanism the parent sets are further apart, in the
  expected direction: clearly for nine_below (two gates), slightly for carry1 (six gates).

What it does not support: a recovered circuit. Edges are taken at the same token position
only (the formulation's convention), so a parent at another position, such as an operand
digit reached through attention, cannot appear. The strongest parents of the carry gates are
mostly the gate itself in an earlier matrix, other carry gates, and token features of the
same position (`toy_summary.json`, part 3).

## Addition run: which replaced matrices cost accuracy (CPU check, 2 min)

Run on 14 December after Dat asked what is still faulty. `code/replace_by_group.py` (the
check written for the lookup runs, unchanged) on `runs/pop_v1/sched_staged_s0`, models 1, 2,
4, 5, 8, 1,024 confirmation inputs; output `checks/replace_by_group.json` in the run folder.
Accuracy at the answer positions, mean over the six answer digits.

| Replaced | Model 1 | Model 2 | Model 4 | Model 5 (one layer) | Model 8 |
|---|---|---|---|---|---|
| Nothing | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Every matrix | 0.831 | 0.862 | 0.851 | 0.969 | 0.943 |
| Attention only (q, k, v, o) | 0.995 | 0.993 | 1.000 | 0.950 | 1.000 |
| MLP only | 0.843 | 0.872 | 0.850 | 0.987 | 0.941 |
| Only the MLP output matrix (down) | 0.834 | 0.873 | 0.859 | 0.996 | 0.945 |
| Only layer 1 | 0.999 | 0.996 | 1.000 | 0.969 | 1.000 |
| Only layer 2 | 0.843 | 0.860 | 0.854 | | 0.941 |
| Any other single matrix kind | 0.996 to 1.000 | 0.997 to 1.000 | 0.996 to 1.000 | 0.950 (o), else 0.995 to 1.000 | 1.000 |

In the two-layer models the whole loss comes from one matrix: the MLP output matrix of the
last layer, the matrix that writes the answer. Its relative squared error at the answer
positions is 0.0003 to 0.0006 (FVU 0.03 in model 1), smaller than that of matrices whose
replacement costs nothing. In the one-layer model the loss is at the attention output matrix.
My first reading was that the winning margin (about 18 logits) is tiny against logits of the
order of 10,000. Tested the same night and wrong: see H1 below. The 10,000 is a shift common
to all tokens; the error sits in the few directions the unembedding reads.

## Night of 14 to 15 December: hypotheses, written before the results

Dat, 14 December evening: planting differences was not asked for; test every open hypothesis
and fault overnight, cheaply; one GPU at most without asking. What is seen so far: the matrix
table above, and a 256-input trial of `code/night_h1.py` to see that it runs.

**The team's questions, on naturally trained models** (population `runs/nat_v1`, ten existing
checkpoints, every one trained on the true sum, nothing altered: 1 to 4 reference two-layer
seeds; 5, 6 one layer with four heads; 7, 8 one layer with one head, which learn the carry
chains only in part; 9 wide, eight heads, GELU; 10 three layers):

| | Question | Prediction to test | Measure |
|---|---|---|---|
| V1 | Vinh, 7 Dec: how many models should train the shared encoder at first | A model added late is reproduced worse the smaller the initial set (2, 4, 7) | For each late model: activation FVU, internal FVU and replaced accuracy, against the run where all ten are in the initial set |
| V2 | Vinh, 8 Dec: the initial models need compatibility and diversity | At equal size, an initial set of same-architecture models serves a different model (6, 8, 10) worse than a mixed set does | Same measures, compatible sets {1,2}, {1,2,3,4} against mixed sets {1,5}, {1,5,7,9} |
| D1 | Dat, 6 Dec: do convergence and divergence patterns show up | Models of one group use features more alike than models of different groups; the one-head models differ from the rest on the cascade | Per-model use of each feature in the all-ten run; the attention-message test on these models |

**Faults of the addition run, each with the check that can refute it:**

| | Hypothesis | Check | Refuted if |
|---|---|---|---|
| H1a | Replaced accuracy is lost because the winning margin is tiny against the logit scale | Margin against the spread of the logits over the vocabulary | The margin is several times the spread |
| H1b | The last write is under-trained | Refit that one matrix's components on the frozen pattern, same loss, 1,500 more steps | Held-out accuracy does not move |
| H1c | The loss is diluted by positions that do not matter | Same refit, answer positions only | Held-out accuracy does not move |
| H1d | The loss does not see the directions the unembedding reads | Share of the error inside the unembedding's subspace; refit with a loss on the model's own answer | Error share equals variance share, and the refit does not help |
| H1e | Eight active rank-one terms cannot carry the last write | Refit with the answer loss (if even that fails); K = 32 run | The K = 8 refit reaches clean accuracy |
| H2a | The per-model write share separates users from non-users better than removing one feature | Saved evaluation of `sched_staged_s0` | Write is no better than removal |
| H5 | The error at answer positions going into layer 2 is a capacity limit | K = 32 run on the natural population | K = 32 does not lower it |
| H7 | The answer digit is not readable at any site (as in the lookup task) | Linear probe at every site and layer | The probe reads it where the dictionary looks |

No pass marks are attached to V1, V2, D1: they are measurements. A departure from Vinh's
loss (H1c, H1d) is tested only as a refit of one matrix on CPU, not as a change to the pipeline.

## Night of 14 to 15 December: CPU results on the existing addition run

All on `runs/pop_v1/sched_staged_s0` (C = 512, K = 8, seed 0), confirmation inputs, CPU.
Outputs in that run's `checks/` folder. The population holds three models with altered
labels (8, 9, 10); they are used here only as the cases the earlier scores were built on.

### H1: why replaced models lose accuracy (`code/night_h1.py`, `h1.json`)

Two-layer models, only the last layer's MLP output matrix replaced, 2,048 inputs.

| | Model 1 | Model 2 | Model 4 | Model 8 |
|---|---|---|---|---|
| Mean absolute logit | 12,228 | 8,303 | 12,500 | 11,805 |
| Spread of the logits over the vocabulary (standard deviation) | 5.07 | 5.08 | 5.01 | 4.98 |
| Winning margin, median | 17.9 | 17.9 | 17.9 | 17.8 |
| Accuracy, last write replaced | 0.867 | 0.863 | 0.861 | 0.948 |
| Accuracy, every matrix replaced | 0.839 | 0.859 | 0.850 | 0.946 |
| Logit error as a share of the logit spread | 0.34 | 0.44 | 0.44 | 0.17 |
| FVU of the last write, all anchors / answer positions | 0.012 / 0.032 | 0.005 / 0.031 | 0.003 / 0.177 | 0.007 / 0.053 |
| Share of the error inside the 13 directions the unembedding reads | 0.47 | 0.51 | 0.45 | 0.41 |
| Share of the output's variance inside those directions | 0.05 | 0.07 | 0.21 | 0.11 |
| FVU inside / outside those directions | 0.28 / 0.018 | 0.24 / 0.016 | 0.38 / 0.12 | 0.19 / 0.035 |
| Accuracy without / with a carry coming in | 0.96 / 0.70 | 0.96 / 0.68 | 0.97 / 0.66 | 0.99 / 0.87 |

Refits of that one matrix's components on the frozen pattern (same K = 8 pattern, 1,500 Adam
steps from the trained values, fitted on 6,144 discovery inputs, scored on the 2,048 held-out
inputs):

| Refit | Model 1: last write / every matrix | Model 4: last write / every matrix |
|---|---|---|
| None (as trained) | 0.867 / 0.839 | 0.861 / 0.850 |
| Same loss, 1,500 more steps | 0.932 / 0.920 | 0.922 / 0.909 |
| Same loss, answer positions only | 0.942 / 0.935 | 0.943 / 0.930 |
| Cross-entropy to the model's own answer | 0.9998 / 0.985 | 0.9999 / 0.9995 |
| Same loss, 6,000 more steps (12,288 inputs; `h1_long.json`) | 0.987 / 0.966 | 0.981 / 0.979 |
| Same loss + 0.01 x answer loss, 1,500 steps (`h1_mix.json`) | 0.998 / 0.965 | 0.999 / 0.996 |
| Same loss + 0.1 x answer loss, 1,500 steps | 0.9995 / 0.974 | 0.9998 / 0.999 |
| Same loss + 1 x answer loss, 1,500 steps | 0.9998 / 0.979 | 0.9999 / 0.999 |

The last three keep the write faithful as well: its FVU over all anchors is 0.009, 0.010 and
0.014 in model 1 (0.012 as trained, 0.008 with the same loss for 1,500 steps) and 0.002 to
0.005 in model 4 (0.003 as trained). "Every matrix" replaces the thirteen other matrices
with their trained components, untouched.

Verdicts.
- **H1a refuted as I stated it.** The logits are near 10,000 only through a shift common to
  all tokens. Their spread is 5 and the margin 18, which is 3.5 times the spread. My reading
  "a margin of 18 on logits of 10,000" in the matrix section above was wrong.
- **H1d supported.** The directions that decide the answer hold 5% to 21% of the last
  write's variance and take 41% to 51% of the error; the FVU inside them is 0.19 to 0.38
  against 0.02 to 0.12 outside. The loss is satisfied while the part that sets the answer is
  a quarter wrong. The errors sit on inputs with a carry coming in.
- **H1b supported.** More steps on the same loss recover about half of the loss after 1,500
  steps (0.87 to 0.93) and most of it after 6,000 (0.98 to 0.99; every matrix replaced 0.97
  to 0.98, from 0.84 to 0.85). The component phase of the run stopped too early for this
  matrix. This fix stays inside Vinh's design.
- **A small answer term does it in a quarter of the steps.** Adding 0.01 times the
  cross-entropy to the model's own answer to this matrix's loss gives 0.998 to 0.999 after
  1,500 steps with the write as faithful as before. That is a departure from the v3.1
  loss; it is tested here on one matrix of two models and nowhere adopted.
- **H1c: small.** Restricting the loss to the answer positions adds one to two points.
- **H1e refuted for this matrix.** With the same pattern and the same eight active features,
  components exist that keep the model's answer in 99.98% of cases. Capacity is not the
  limit; what the loss asks for is. (That refit no longer reproduces the output itself:
  FVU 2.5 and 14.5 at the answer positions. It shows the information is in the pattern, it
  is not a usable decomposition.)

### H2a: read, write and removal as per-model scores (`h2_scores.json`)

Within one feature, how often a model that has the mechanism scores above one that does not
(planted families, three staged seeds; 7 to 13 negative pairs per seed):

| Seed | Read | Write | Removal (the score Q1 uses) |
|---|---|---|---|
| 0 | 0.74 | 0.69 | 0.66 |
| 1 | 0.82 | 0.80 | 0.78 |
| 2 | 0.83 | 0.90 | 0.80 |

**H2a not supported.** No per-feature score separates the models reliably; write is ahead
in two seeds of three on a handful of pairs. The model without any carry still reads the
carry features at 0.94.

### H5: the error at answer positions going into layer 2 (`h5_variance_share.json`)

| Model | Share of the layer-2 attention input's variance that lies at the answer positions | FVU there | FVU over all anchors |
|---|---|---|---|
| 1 | 0.10 | 0.52 | 0.086 |
| 2 | 0.03 | 0.31 | 0.034 |
| 3 | 0.10 | 0.41 | 0.066 |
| 4 | 0.12 | 0.09 | 0.026 |
| 8, 9, 10 | 0.32 | 0.004 to 0.115 | 0.009 to 0.149 |

The answer positions are a third of the anchors and, in models 1 to 3, 3% to 10% of the
variance, so a large error there costs the loss little. Model 4 has the same share and a
small error, so the share alone does not explain it. The K = 32 run on the natural
population tests the capacity side.

### H6: the attention-input dictionary is mostly unused (`h6_rank.json`)

The first layer's attention input takes 13 distinct values (one per token) and 11 to 12
directions hold 99% of its variance. The second layer's attention input needs 8 to 25
directions for 99%, the MLP inputs 10 to 22. About 125 of 512 attention-input features
fire. **Reading: at this site the dictionary is far larger than the states it describes;
the unused features are spare capacity, and a top-10% share of 80% to 85% follows from a
few token features firing on every anchor.** A smaller dictionary at this site has not
been trained.

### H7: what is readable where the dictionary looks (`code/probe_addition.py`, natural population)

Linear probe at the answer positions of digits 2 to 5, held-out accuracy. Chance (the
commonest class): pair sum 0.37, carry 0.59, answer digit 0.26.

| Models | Carry, at the last MLP input | Pair sum mod 10, same place | Answer digit, best site | Answer digit after the last MLP (not a site) |
|---|---|---|---|---|
| 1 to 4, two layers | 1.00 | 0.81 to 1.00 | 0.58 to 0.64 | 1.00 |
| 5, 6, one layer, four heads | 0.94 to 0.99 | 0.37 to 0.75 | 0.34 to 0.36 | 1.00 |
| 7, 8, one layer, one head | 0.64 | 0.37 | 0.26 | 0.90 |
| 9, wide | 1.00 | 1.00 | 0.87 | 1.00 |
| 10, three layers | 1.00 | 1.00 | 0.91 (attention input of layer 3) | 1.00 |

**H7 supported.** As in the lookup task, the answer digit is written by the last MLP and is
not linearly readable at any site of the one- and two-layer models. Its two ingredients
(pair sum and carry) are readable at the last MLP input in the two-layer models; in the
one-head models nothing is. So the dictionary can hold "carry" and "pair sum" features for
most models and cannot hold "answer" features, and the last write has to turn the first
into the second, which is where the accuracy is lost (H1).

### Convergence and divergence read from this run (`code/night_sharing.py`, `sharing.json`)

Rank correlation between two models' write profiles (how much each feature contributes to
reproducing the model's states), over the features that fire.

| Site | Pairs of one group | Pairs of different groups |
|---|---|---|
| Attention input (119 features fire) | 0.95 (lowest 0.91) | 0.78 |
| MLP input (303 features fire) | 0.88 (lowest 0.79) | 0.57 |

At the MLP input, clustering on these correlations gives: models 1, 2, 3 together (0.94);
8, 9 together (0.95) and then model 4 with them (0.89); 5, 6, 7 together (0.83); the two
two-layer clusters join at 0.78; the no-carry model joins at 0.61; the one-layer models
join last, at 0.46. So depth is the largest divide, and the fourth reference seed sits with
the one-step models, not with its own recipe (it is also the reference model whose second
head carried part of the message in the attention test). 52% of the reproduction weight at
the MLP input is on features spread over eight or more models, 0.4% on features of a
single model; at the attention input 86% and 0.7%. The one-layer group has 25 features of
its own (25% of its reproduction weight), the no-carry model 39 (13%).

The same tree comes out of all three dictionary seeds (`sched_staged_s1`, `_s2`:
`sharing.json` in the run folders): {1, 2, 3}; {8, 9} then 4; {5, 6, 7}; the two two-layer
clusters join at 0.78 to 0.80; model 10 at 0.60 to 0.63; the one-layer models last at 0.46
to 0.54. Same-group correlation 0.87 to 0.88, different-group 0.57 to 0.61 in every seed.
So the grouping is a property of the models, not of one dictionary. It follows how a model
is built inside more than the rule it was trained on: model 4 was trained like 1 to 3 and
groups with 8 and 9.

## The natural population (`runs/nat_v1`)

Ten existing checkpoints, all trained on the true sum; nothing was trained or altered for
this. Stage 0 values are copied from the reports of the source populations (same
checkpoints) and measured fresh for models 7 and 8 (`stage0_report.json`).

| Model | Group | Architecture | Source | Follows a carry from the pair below / through one 9 / through two 9s |
|---|---|---|---|---|
| 1 to 4 | REF | d128, 2 layers, 4 heads | population 1, models 1 to 4 | 1.00 / 1.00 / 1.00 |
| 5 | L1 | d128, 1 layer, 4 heads | population 1, model 5 | 1.00 / 1.00 / 1.00 |
| 6 | L1 | d128, 1 layer, 4 heads | population 1, model 7 | 1.00 / 1.00 / 0.99 |
| 7 | L1_H1 | d128, 1 layer, 1 head | variants, model 11 | 1.00 / 0.12 / 0.00 |
| 8 | L1_H1 | d128, 1 layer, 1 head, MLP 128 | variants, model 16 | 1.00 / 0.05 / 0.00 |
| 9 | WIDE | d256, 2 layers, 8 heads, GELU | population 2, model 4 | 1.00 / 1.00 / 1.00 |
| 10 | L3 | d128, 3 layers, 4 heads | population 2, model 5 | 1.00 / 1.00 / 1.00 |

The one-head models learned the one-step carry and not the cascade on their own (true-sum
accuracy 0.14 to 0.30 on the worst class with a chain of nines). That is the difference I
had planted through labels in population 1; here it is natural.

## Natural population: decomposition, initial sets, mechanism (job 55689039, one B200, 3 h 20 min)

Seven runs sharing one GPU through MPS, staged schedule, C = 512, seed 0, default steps
(8,000 dictionary, 3,000 late decoders, 8,000 components). Folders `runs/nat_v1/nat_*`.
Tables: `code/night_initial_sets.py` (`checks/initial_sets.json`), `code/night_sharing.py`
(`checks/sharing_*.json`), `code/head_message.py` (`nat_joint_K32_s0/head_message.json`).
One seed per arm: differences of a few hundredths between arms are not established.

| Run | Initial set | K |
|---|---|---|
| `nat_joint_s0` | all ten | 8 |
| `nat_joint_K32_s0` | all ten | 32 |
| `nat_c2_s0`, `nat_c4_s0` | same architecture only: {1, 2}, {1, 2, 3, 4} | 8 |
| `nat_d2_s0`, `nat_d4_s0`, `nat_d7_s0` | mixed: {1, 5}, {1, 5, 7, 9}, {1, 2, 5, 6, 7, 9, 10} | 8 |

### K = 8 against K = 32, all ten models in the initial set

| | K = 8 | K = 32 | This experiment's mark | Vinh's gate |
|---|---|---|---|---|
| Activation FVU, mean over models, PRE / MID | 0.032 / 0.036 | 0.003 / 0.012 | 0.10 per layer | 0.85 |
| Activation FVU at answer positions, worst layer, per model | 0.02 to 0.54 | 0.006 to 0.083 | 0.20 | none |
| Internal FVU, mean over matrices | 0.017 | 0.004 | median at answer positions 0.15 | 0.85 |
| Effective size, PRE / MID | 42 / 130 | 104 / 152 | 64 | 64 |
| Top 10% of features' share of firings, PRE / MID | 97% / 63% | 73% / 61% | 80% | 80% |
| Features that never fire, PRE / MID | 448 / 29 | 3 / 0 | | |
| Accuracy with every matrix replaced, share of clean, per model | 0.49 to 0.97 (mean 0.76) | 0.79 to 0.996 (mean 0.95) | 0.95 for every model | none |
| R1 / R2 / R3 | fail / fail / fail | **pass / pass** / fail | | |
| Vinh's gates | error pass, health fail | **all pass** | | |

Per model, replaced accuracy as a share of clean (models 1 to 10): K = 8: 0.60, 0.60, 0.83,
0.73, 0.97, 0.95, 0.90, 0.91, 0.49, 0.65. K = 32: 0.89, 0.92, 0.996, 0.99, 0.995, 0.99, 0.98,
0.99, 0.79, 0.99. **H5 supported:** the error at the answer positions going into the last
layer (0.38 to 0.54 in the two-layer, wide and three-layer models with K = 8) falls to 0.02
to 0.08 with K = 32. `nat_joint_K32_s0` is the first run of this experiment that passes R1
and R2, and it passes all of Vinh's gates. With K = 8 the attention-input dictionary of this
population collapses onto 64 features.

### V1 and V2: the initial set (K = 8)

Activation FVU (mean of PRE and MID). A star marks a model added late in that run.

| Model | all ten | {1,2} | {1,2,3,4} | {1,5} | {1,5,7,9} | seven mixed |
|---|---|---|---|---|---|---|
| 1 REF | 0.039 | 0.006 | 0.017 | 0.019 | 0.033 | 0.032 |
| 2 REF | 0.018 | 0.004 | 0.008 | 0.034* | 0.033* | 0.013 |
| 3 REF | 0.030 | 0.024* | 0.013 | 0.053* | 0.053* | 0.035* |
| 4 REF | 0.027 | 0.071* | 0.011 | 0.056* | 0.028* | 0.030* |
| 5 L1 | 0.044 | 0.265* | 0.249* | 0.015 | 0.024 | 0.040 |
| 6 L1 | 0.048 | 0.317* | 0.296* | 0.158* | 0.142* | 0.042 |
| 7 L1_H1 | 0.029 | 0.141* | 0.125* | 0.094* | 0.014 | 0.027 |
| 8 L1_H1 | 0.013 | 0.069* | 0.031* | 0.036* | 0.018* | 0.022* |
| 9 WIDE | 0.019 | 0.035* | 0.011* | 0.036* | 0.017 | 0.019 |
| 10 L3 | 0.070 | 0.077* | 0.061* | 0.089* | 0.080* | 0.053 |

Mean change for the late models against the all-ten run:

| Initial set | Activation FVU | Same at answer positions (worst layer) | Internal FVU (median) | Replaced accuracy |
|---|---|---|---|---|
| {1,2}, same architecture | +0.090 | +0.250 | +0.016 | -0.045 |
| {1,2,3,4}, same architecture | +0.091 | +0.088 | -0.005 | +0.025 |
| {1,5}, mixed | +0.038 | +0.193 | +0.023 | -0.093 |
| {1,5,7,9}, mixed | +0.025 | +0.065 | +0.009 | -0.023 |
| seven mixed | +0.006 | +0.030 | +0.016 | -0.044 |

Models late in both sets of one size, not of the reference architecture: with two models,
+0.092 after the same-architecture set against +0.047 after the mixed one (models 6 to 10);
with four, +0.085 against +0.036 (models 6, 8, 10).

- **V1 (how many).** The count alone does little. Going from two to four models of one
  architecture leaves the late one-layer models as badly reproduced as before (model 5:
  0.265 then 0.249; model 6: 0.317 then 0.296; 0.04 to 0.05 when they are in the set). With
  mixed sets the mean cost falls with size: +0.038, +0.025, +0.006.
- **V2 (compatibility and diversity).** Supported for the states. A set of two-layer
  reference models serves other seeds of that architecture, the wide model and the
  three-layer model at little cost (0.01 to 0.08 against 0.02 to 0.07 in the all-ten run)
  and serves one-layer models badly (0.25 to 0.32). A mixed set of the same size halves
  the cost for a one-layer model it does not contain (model 6: 0.14 to 0.16). What decides
  the cost is whether the set holds a model of the late model's kind.
- In this design a late model cannot disturb the shared pattern: only its own decoders and
  components are trained. The conflict Vinh describes (alignment against reconstruction)
  has no place to occur; its counterpart here is the late model's own error.
- The components of a late model are reproduced almost as well as those of an initial
  model (internal FVU changes by -0.005 to +0.023). Replaced accuracy moves by a few points
  in both directions and is dominated by the K = 8 weakness above, so it says little here.

### D1: convergence and divergence in the natural population

Rank correlation of write profiles at the MLP input (as in the section on population 1):

| Run | Pairs of one group | Pairs of different groups | Tree |
|---|---|---|---|
| K = 32 (472 features fire) | 0.94 | 0.89 | two-layer, wide and three-layer models join first (0.93 to 0.97); the two one-head models pair (0.93) and join them (0.92); the two one-layer four-head models pair (0.94) and join last (0.84) |
| K = 8 (275 features fire) | 0.84 | 0.66 | {1, 10, 2, 3} and {4, 9} join at 0.83; {5, 6} then 7 (0.78); the one-layer cluster joins last (0.53); model 8 sits with the two-layer cluster (0.76) |

The one-layer four-head models have features of their own in both runs (8 features with
30% of their reproduction weight at K = 32; 15 with 23% at K = 8). Depth is the divide that
both runs agree on. Where the one-head models sit differs between the two runs. Model 4
pairs with the wide model at K = 8 (0.91), as it paired with models 8 and 9 in population 1;
at K = 32 it joins models 1 and 3 first and the wide model joins that cluster next (0.95).

### The mechanism on natural models (attention-message test, `nat_joint_K32_s0`)

Same method and sizes as on population 1 (1,280 triples in the carry arm, 1,024 in the
cascade arm; trace checks pass on all ten models).

| Model | Carry arm: head, attention on the pair below, contrast, answers flipped by the one head | Cascade arm: head, attention, contrast, answers flipped |
|---|---|---|
| 1 REF | L2 H2, 0.99, 36.3, 1280/1280 | L2 H2, 0.99, 36.4, 1024/1024 |
| 2 REF | L2 H0, 1.00, 36.5, 1280/1280 | L2 H0, 0.99, 36.6, 1024/1024 |
| 3 REF | L2 H3, 1.00, 38.0, 1280/1280 | L2 H3, 1.00, 38.0, 1024/1024 |
| 4 REF | L2 H2, 0.96, 35.9 (second head 12.5), 1280/1280 | L2 H2, 0.80, 33.4 (second head 26.0), 1024/1024 |
| 5 L1 | L1 H1, 1.00, 93.5, 1280/1280 | L1 H2, 1.00, 79.5, 1024/1024 |
| 6 L1 | L1 H3, 0.98, 54.0, 1277/1280 | L1 H2, 0.35, 43.4, 1019/1019 |
| 7 L1_H1 | its one head, 0.30, 25.2, 1270/1280 | 0.005, **0.20**, own answer differs in 108 of 1,024 |
| 8 L1_H1 | its one head, 0.29, 24.0, 1255/1280 | 0.005, **0.10**, own answer differs in 39 of 1,024 |
| 9 WIDE | L2 H7, 0.99, 29.9 (transfer 0.81; all heads 0.92), 1174/1280 | L2 H7, 0.97, 26.9 (second head 12.3), 841/1024 |
| 10 L3 | L1 H0, 0.95, 23.3 (second head 21.1; all heads 0.985), 960/1280 | L3 H3, 0.99, 36.4, 1024/1024 |

Every model has the one-step carry and passes it through attention. Eight have the cascade;
the two one-head models do not (contrast 0.1 to 0.2 logits, no attention on the far pair),
which is what Stage 0 measured for them. So the natural table is recovered ten of ten in
both arms. The models differ in where the message runs: one layer-2 head (1 to 3), two
heads sharing (4, 9), one head per distance (5, 6), and in the three-layer model a layer-1
route for the one-step carry and a layer-3 head for the cascade.

The dictionary (K = 32) has six MID features (carry arm) and seven (cascade arm) that differ
on at least 20 triples and are on exactly when the carry arrives (in 95% or more of the
inputs). With every model patched at its own head each of them turns on in 100% of the
triples where the donor has it on, and turns off in 5% to 88% (carry arm) and 19% to 84%
(cascade arm); with every head patched, 77% to 99% and 67% to 99%; with the same-carry
donor they change in 0% to 2%. One model patched alone turns such a feature on, mean over
the features, carry arm / cascade arm:

| Model | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Share turned on | 0.50 / 0.76 | 0.42 / 0.60 | 0.74 / 0.91 | 0.40 / 0.33 | 0.13 / 0.02 | 0.01 / 0.03 | 0.02 / 0.00 | 0.02 / 0.00 | 0.29 / 0.34 | 0.31 / 0.59 |

No single model turns any of them off. So the finding of population 1 holds without planted
models: **the shared carry features are driven by the models with two or more layers and
come on if one of them says "carry"; the one-layer models, which also compute the carry, do
not drive them. The on/off pattern does not say which models compute a thing; the
head-level test does.**

Feature labels in these runs: K = 8: 35 token, 6 pair-sum, 2 one-step carry, 3 nine-below,
1 propagation, 1 answer, 976 unlabelled of 1,024. K = 32: 99 token, 19 pair-sum, 9 one-step
carry, 4 propagation, 3 answer, 890 unlabelled. The per-feature removal score has 8 negative
pairs (features for the cascade in the two one-head models), too few for its rule; its
within-feature AUROC is 0.63 and 0.58.

## End-to-end test of the two accuracy fixes (job 55697528, one B200, 1 h 19 min)

`code/continue_comps.py` continues only the component phase of a finished run; the on/off
pattern is untouched. Started when job 55689039 ended, so one GPU at a time. Accuracy with
every matrix replaced, as a share of clean accuracy.

| Run | Models 1 to 10 | Mean | Worst |
|---|---|---|---|
| Population 1, `sched_staged_s0` as trained | 0.83 0.86 0.91 0.85 0.97 0.95 0.91 0.94 0.91 1.00 | 0.912 | 0.828 |
| + 8,000 steps, same loss (`cont_s0_same8k`) | 0.97 0.97 0.99 0.97 0.97 0.95 0.92 0.99 0.99 1.00 | 0.970 | 0.921 |
| + 16,000 steps, same loss (`cont_s0_same16k`) | 0.98 0.97 0.99 0.98 0.97 0.95 0.92 1.00 1.00 1.00 | 0.975 | 0.924 |
| + 8,000 steps, same loss + 0.01 x answer term (`cont_s0_ans8k`) | 0.98 0.99 0.99 1.00 0.97 0.95 0.92 1.00 1.00 1.00 | 0.981 | 0.922 |
| Natural population, `nat_joint_s0` (K = 8) as trained | 0.60 0.60 0.83 0.73 0.97 0.95 0.90 0.91 0.49 0.65 | 0.763 | 0.487 |
| + 8,000 steps with the answer term (`cont_nat_ans8k`) | 1.00 1.00 0.98 1.00 0.97 0.96 0.95 0.97 0.99 1.00 | 0.981 | 0.947 |

- **H1b holds end to end.** The same loss for 8,000 more component steps lifts the two-layer
  models from 0.83 to 0.94 up to 0.97 to 0.99. Doubling that adds half a point. This stays
  inside Vinh's design: the component phase was too short.
- **The answer term does a little more** in the two-layer models (0.98 to 1.00) and lifts the
  natural K = 8 run from 0.76 to 0.98. It is a departure from the v3.1 loss, run as a named
  arm; it is not adopted. No same-loss continuation was run on the natural population, so
  there the two fixes are not separated.
- **The one-layer models do not move** (0.92 to 0.97 in every arm of population 1). Their
  loss is at the attention output matrix, which neither arm addresses.
- The internal FVU also falls (median at answer positions, mean over models: 0.042 as
  trained, 0.029 after 8,000 steps of either arm, 0.026 after 16,000).
- These runs were evaluated without the per-feature removal test.

## Corrections

- On 14 December I wrote, here and to Dat, that the addition run `sched_staged_s0` "passes
  Vinh's gates". Not quite: his health gates are per bank, and the top 10% of PRE features
  take 81.7% of firings in that run (80.2% to 85.3% over the three staged seeds) against
  his limit of 80%. Everything else passes his gates: mean activation FVU 0.04 and internal
  FVU 0.04 (limit 0.85), effective size 70 and 148 (limit 64), top 1% 22% and 18% (limit
  50%), top 10% at MID 61%. His gate is the worst pool; mine is the whole confirmation
  set, so by his reading the miss would be no smaller. Fixed above on 14 December.
- On 13 and 14 December I told Dat that the first lookup decomposition failed because the
  dictionary was too small (240 pair tokens taking half of 512 features). The larger runs do
  not support that: four times the features changed the errors little and the replaced
  models still answer near guessing level.
- In the first report of job 55615328 I gave the activation error before the MLP as "worst
  layer 0.24 to 0.40". That range was the mean over layers. The worst layer, which rule R1
  uses, is 0.33 to 0.42. Fixed above.
- I presented "fail" without saying that the pass marks (0.10, 0.15, 0.20, 95%) are mine and
  far stricter than the gates Vinh uses on real models (0.85). Stated on 14 December after
  Dat asked how Vinh had fixed it.
- On 14 December I proposed the answer-position arm as the way to get features for the later
  hops, and three GPU runs before it were read as the dictionary failing to find them. The
  probe check shows the states at the decomposition's sites do not carry those answers in
  a linearly readable form, so no dictionary setting could have produced them. The check
  takes three minutes on CPU and should have been run before any of the lookup
  decompositions.

- On 13 December I told Dat that the query-token collapse came from scoring both layers as one
  stacked error, and that a separate error per layer would prevent it. Measured afterwards
  (table under diagnosis 5): splitting by layer changes nothing. The cause was my replacing
  Vinh's per-anchor unit-length target with one scalar per site. Design 2 was changed to Vinh's
  target and to his AuxK numbers (dead after 320 pools, top C/4) the same day.

- An earlier version of this file, and my message of 13 December, said that between two models
  "5% to 35% of the MLP-input state is not linearly predictable (60% to 75% for the no-carry
  model)". The table under "Two cautions" has the measured ranges: 8% to 21% between normal
  seeds, 4% to 34% between two-layer models that do the task, 42% to 73% for the no-carry model
  as the target.
- The same message said one-head one-layer models reach "about 70 to 80%" on carry chains. The
  candidates table has the values: 68% to 74% on chains of length 1 to 3 and 79% to 92% on
  length 4.

- On 13 December I told Dat that without scratch work the middle digits of a product stay at
  guessing level, and that a one-layer model cannot do two lookup hops. Both were wrong. Two-
  layer models reach 97% (3 by 3) and 87% (4 by 4) with every digit right after 60,000 steps;
  the middle digits were at guessing level only early in training. A one-layer model gets the
  second hop at 78% on a 16-symbol ring (94% on the first version's 10 symbols).
