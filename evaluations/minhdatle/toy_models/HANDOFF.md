# Handoff: toy-model experiment for multi-model ASPD

Written 13 December 2026 for whoever continues this work with Dat (GitHub `Dat-cool-repo`, a
contributor on Vinh's multimodel-ASPD project on HiPerGator), last updated the evening of the
same day. Read this file first, then `RESULTS.md` (every number), then
`toy_model_formulation.pdf` (28 pages; result paragraphs current to 15 December).

## State in twenty lines

**Read items 17 to 20 first: they supersede the framing of items 1 to 16.**

1. Ten toy transformers do five-digit addition. Their differences are planted so that the
   sharing pattern multi-model ASPD reports can be scored.
2. **Stage 0 passed for two populations.** Population 1 (`runs/pop_v1`): ten models of one
   shape. Population 2 (`runs/pop_v2`): ten models of mixed width, depth, heads, MLP width and
   activation, where the planted truth is the label rule only.
3. **Design 1** (my first design: one gate per model through linear adapters) ran once and
   **failed** its main test. Kept in `code/v1/`, never to be tuned.
4. On 13 December Dat reviewed it: the on/off pattern must be the same for all models, and the
   encoder should be Vinh's. **Design 2** is that: Vinh's v3.1 encoder at toy size, one pattern
   for all models, his unit-length target, per-layer decoders, no private block, and a late
   model that inherits the pattern.
5. **Design 2 has now been trained: nine runs on population 1** (the schedule test, three
   seeds of three schedules, all ten models in the initial set, no late model).
6. **Every one of the nine runs fails stage rules R1, R2 and R3, and Q1.** The pipeline is
   stopped by its own rule. Nothing was tuned after the result.
7. **Staged against all at once:** at equal steps, all at once has the lower internal error;
   staged with twice the steps has the lowest; accuracy does not separate them.
8. **Task-difficulty survey** (Dat: "we want a really difficult task"): a 12-hop lookup on a
   ring of 16 symbols is unsolved by one- and two-layer models and solved by three layers.
   Multiplication and 15-digit addition are learned by two layers.
9. Design 2 has not been run on population 2, and the late-model rule is untested on a GPU.
10. Nothing is committed to git. Everything lives in this folder. Slurm jobs: see item 14.
11. **Lookup population (population 3): trained, rule R0-L not met.** Dat said "sure do that
    then for the look up" to building it and "just train then" to training it as proposed.
    Job 55607488 trained it in 51 minutes. Models 1 to 8 and 10 qualify. Model 9 (three
    layers) and both spares (11, 12) stall near the two-layer level, so the fixed replacement
    rule has no spare to use. Table in `RESULTS.md`. **Dat's decision:** keep model 9 and
    score it by what Stage 0 measured; then "yes do that" to running the decomposition on the
    ten models on one GPU. That is job 55615328: `S0` all ten, staged, seed 0, C = 512,
    K = 8; output in `runs/hop_v1/joint_staged_s0/`. **It finished in 1 h 34 min and fails
    R1, R3 and Q1** (R2 passes). Half the dictionary names single pair tokens, no feature
    tracks hops 2 to 12, activation error before the MLP is 0.24 to 0.40, and every replaced
    model answers at guessing level (0.07). Q1b and Q1c have no negative pair to score.
    Both training curves are flat for the last third, so more steps is not the lever.
12. **Larger dictionary on population 3 (approved 14 December, done):** C = 2,048 per site
    with K = 8 (job 55634787) and K = 32 (job 55634788), folders
    `runs/hop_v1/joint_staged_C2048_K{8,32}_s0/`. **Both fail R1, R3 and Q1; R2 passes.**
    With K = 32 the internal error is near its limit (0.08 to 0.17) and replaced models
    still answer at 0.07 to 0.15. So "dictionary too small" was wrong. A CPU check
    (`code/replace_by_group.py`) shows the damage comes from the attention output matrix and
    the MLP matrices; q, k and v are reproduced almost exactly.
13. **The pass marks are mine, and far stricter than Vinh's.** His pilot gates are mean
    activation and internal FVU at most 0.85; his 100M run on three real models reports
    0.42 and 0.45; I found no replaced-model test in his documents. By his gates all three
    lookup runs pass the error and health checks. What still stands in the way on the
    lookup task is that the dictionary has almost no feature for hops 2 to 12, so Q1 has
    nothing to score. Dat has been told; what to do next is his decision.
14. **Approved 14 December ("okay do find it then go ahead for both"), both done:**
    (a) the answer-position arm on the lookup population: `--anchors answer` in
    `pipeline.py`, job 55648208 (one B200, two runs through MPS; a first submission, 55647427, was cancelled after a fault in the new code was found and fixed, see `RESULTS.md`), folders
    `runs/hop_v1/ans_staged_C512_K8_s0/` and `runs/hop_v1/ans_staged_C2048_K32_s0/`; its
    scoring rules are written in `RESULTS.md` before the results.
    **Done (1 h 28 min): both runs fail R1, R2, R3 and Q1, and both fail Vinh's health
    gates** (effective size 14 to 182, top 10% of features take 88% to 99.5% of firings;
    always-on query features fill the budget). Features for hops 2 to 12: 0 and 3. Replaced
    accuracy in the larger run 0.09 to 0.33 (clean 0.20 to 1.00), under an easier test.
    **Why no hop features, in any of the five lookup runs (CPU check
    `code/probe_hops.py`):** a linear probe on the states the decomposition sees reads hop 1
    and, in deeper models, hop 2, and is near guessing for hops 3 to 12 even where the model
    is 100% right. The answer is written by the last MLP, whose output is not a site. So
    the hop-labelled planted table cannot be scored at these sites with any dictionary. No
    further lookup decomposition should be run before that is settled with Dat.
    (b) parent sets on the addition run `runs/pop_v1/sched_staged_s0`, through Dat's own
    post-hoc package (worktree `/blue/thai/share/multimodel-ASPD/evaluation-code/posthoc-analysis`,
    not modified): adapter `code/posthoc_run.py`, config `posthoc/pop_v1_parents_v1.yaml`,
    output `runs/pop_v1/sched_staged_s0/posthoc_v1/`, reader `code/posthoc_summary.py`. CPU only.
    **Done (10 min):** 344 gates, 309,600 comparisons. Parent sets agree more within a
    recipe (Jaccard 0.55) than across recipes (0.38) and least across depths (0.27); where
    one model lacks a planted mechanism they are further apart (clearly for nine_below, two
    gates; slightly for carry1, six gates). Edges are same-position only, so no circuit
    across positions is recovered. Section "Parent sets on the addition run" of `RESULTS.md`.
15. **Attention-message test on addition (approved 14 December, "ok do that then"; done on
    CPU).** It follows Vinh's month-retrieval study (Experiment B, 29 November): find the
    head that carries a field across token positions, swap that one message between
    matched inputs, see what follows. `code/head_message.py`, output
    `runs/pop_v1/sched_staged_s0/checks/head_message.json`. It recovers the planted table in
    both arms, 10 of 10 models: one-step carry in models 1 to 9, cascade in 1 to 7. REF
    models use one layer-2 head that looks past a pair summing to 9; one-layer models use
    one head per distance; NOCASC models have no cascade route. The dictionary's carry
    feature (MID 36) follows the message, and behaves as "on if any model says carry": one
    REF model alone turns it on, no single model turns it off. Vinh never built
    cross-position edges in the parent-set graph; this route (native attention for the
    hop across positions, the dictionary for the local part) is his.
16. Do not submit a GPU job without his go for that batch.
    Known loose ends in code: the
    `write` column and the `anc` log number are invalid in answer-only runs (constant first
    layer); fix before any further run of that kind.
17. **14 December, evening: Dat objected to the planted differences.** Planting an answer
    key (models 8, 9, 10 of population 1 trained on altered labels) was my design choice,
    never put to him as a question. The team's questions are Vinh's (how many models should
    train the shared encoder at first; what happens when a different model is added later)
    and Dat's (do convergence and divergence patterns show up). **Use naturally trained
    models.** He then asked for every open hypothesis and fault to be tested overnight,
    cheaply, one GPU at most without asking. That was done; sections "Night of 14 to 15
    December" onward in `RESULTS.md`.
18. **Why replaced models lose accuracy, and the fix.** All of the loss in two-layer models
    is one matrix, the last MLP's output. Its components were under-trained and the loss
    barely sees the directions that set the answer (they hold 5% to 21% of the output's
    variance). Not capacity: with the same pattern and K = 8 a refit keeps 99.98% of the
    answers. End to end (`code/continue_comps.py`, job 55697528): 8,000 more component
    steps with the same loss lift population 1 from 0.91 to 0.97 (two-layer models 0.97 to
    0.99); a small answer term (a departure from the v3.1 loss, arm only, not adopted)
    gives 0.98, and 0.98 on the natural population from 0.76. One-layer models stay at
    0.92 to 0.97: their loss is at the attention output matrix, not yet addressed.
19. **Natural population `runs/nat_v1`** (ten existing checkpoints, all trained on the true
    sum: four reference seeds, two one-layer, two one-layer one-head, one wide, one
    three-layer). The one-head models learned only the one-step carry on their own. Job
    55689039, seven runs on one B200:
    K = 8 is too small here (attention-input dictionary collapses to 64 features; fails
    Vinh's health gates); **K = 32 passes R1, R2 and all of Vinh's gates**, the first run to
    do so (replaced accuracy 0.79 to 0.996, so R3 still fails).
    **Initial set:** the count alone does little; what decides the cost of adding a model
    late is whether the set holds a model of its kind. One-layer models after a set of
    two-layer models: activation FVU 0.25 to 0.32 against 0.04 to 0.05 in the set; a mixed
    set of the same size halves it; seven mixed models: +0.006 on average.
    **Convergence and divergence:** models group by how they are built (depth first); on
    population 1 the grouping is identical over three dictionary seeds.
    **Mechanism:** the attention-message test recovers the natural table ten of ten (carry
    in all, cascade absent in the two one-head models). The shared carry features are
    driven by the models with two or more layers; the pattern alone does not say which
    models compute a thing.
20. **Open, for Dat:** adopt longer component training (inside Vinh's design) and K = 32 as
    the defaults for further runs? Show Vinh the initial-set result? The answer term and
    any other change to the loss need his or Vinh's word. Not fixed: no per-feature score
    tells reliably which model uses a feature (0.58 to 0.90); the answer digit is not
    readable at any site of one- and two-layer models; one seed per arm in the natural
    runs. Nothing is running. No GPU job without a go.

## Rules that still apply

- **GPU.** Get Dat's explicit go for every GPU batch. The group allocation (`thai`) allows 6
  GPUs for the whole group; the project rule is 4 with the owner (Vinh) having priority. Check
  `squeue -A thai` first. Use one GPU: run several configurations as parallel processes in one
  job; with more than one process per GPU start MPS (see `slurm/tasks.sbatch`), which nearly
  doubles throughput. Dat's goes so far were each for one named batch; ask again for the next.
- **Answer first.** When Dat's message holds questions, answer them concisely in text before
  doing anything. He objected when I launched jobs on a loose reading of a message.
- **Vinh's architecture is the default.** Dat expects the toy to follow Vinh's design. Do not
  replace a part of it on your own judgement; propose the change and ask. A departure that
  stays must be listed in the decision log with its reason.
- **Failures are kept.** A stage that fails its rule stops the pipeline and is reported.
  Changing C, K, sizes, steps or thresholds after a failed result is a new, named arm.
- **Toy results are not real-model validation** (CONTRIBUTING).
- **Git.** `/blue/thai/share/multimodel-ASPD/repo` is Vinh's worktree. Never commit with its
  identity, never change global git config, read with `git -c safe.directory=*`. Commit or
  push only if Dat asks, on a separate branch with his identity. No deletions without the
  owner's approval.
- **Privacy.** Do not send Dat's email, name or project details to outside services.
- **Slurm logs** go to this folder's `logs/`. `/blue/thai/share/multimodel-ASPD/logs` is
  writable by the owner only (jobs that log there die in seconds).
- **Login node:** set `OMP_NUM_THREADS` to 1-3 for anything run there.

## What Dat asked for, in order

1. Read the timeline of the toy-model idea, the papers the team sent and Vinh's work on all
   branches; write a formulation in the project's notation; list every micro-decision with its
   reason and source; attack it before reporting. (Delivered: the v1 document.)
2. "Are these the latest decisions made by Vinh?" (Checked; one gap fixed.)
3. "Build it and then start to run."
4. After the first results: how many GPUs, a recap, "10 identical models?", what runs are
   planned, explain my architecture against Vinh's latest two-model setup.
5. Why is the encoder different, why is the on/off pattern per model, check for dictionary
   collapse, why private features. (Answered; collapse check in `RESULTS.md`.)
6. Apply changes 1-4, rewrite the formulation, stop all training, prepare this handoff.
7. Tables comparing design 1, design 2 and Vinh; a block of questions on scaling, K, the gate
   after training, the loss, collapse, staging. (Answered; led to the fifth change below.)
8. Test staged against all at once; more architecture diversity; is the task hard enough.
   (Schedule test, population 2 and its probes: all in `RESULTS.md`.)
9. "Lets do training for the different tasks then we want a really difficult task."
   (Task-difficulty survey, in `RESULTS.md`.)

The four changes: (1) one shared pattern with Vinh's encoder at toy size; (2) a late model
inherits the pattern and trains only its decoders and components; (3) a separate error per
layer; (4) no private block.

A fifth change followed the same day, from a check Dat's questions prompted: the reconstruction
target is now Vinh's (each layer's raw vector at unit length per anchor), and AuxK uses his
numbers. I had claimed that change (3) fixes the collapse at the query tokens; measured on the
saved models it does not, and Vinh's target is what changes the weight (table in `RESULTS.md`,
diagnosis 5).

## Design 2 in short

- Per model in the initial set: learned linear projection of its concatenated layers into 2
  tokens of width 128, then its own 2-block Transformer.
- All initial models in one sequence (zero separators, one-hot identity channels), a linear
  adapter, a 2-block cross-model Transformer, mean over tokens, one readout to 512 scores.
- z-score over features, ReLU, BatchTopK over the pool in training (8 active per anchor on
  average), one frozen threshold afterwards. **One pattern per anchor for every model.**
- Per-model, per-layer decoders with free norms. Target = each layer's raw vector at unit length
  per anchor (v3.1 section 6). Loss = mean FVU over (model, layer). AuxK with v3.1's numbers.
- A model outside the initial set is never encoded. It takes the pattern computed from the
  initial models on the same input and trains only its decoders, then its components.
- Rank-one components for every matrix of every model, switched by the detached binary pattern.
- Scoring: features labelled once from exact task variables; per model read / write / use;
  only use (removing the components from the real model, against two controls) is scored
  against the planted table.

**Where design 2 still differs from Vinh** (all in the decision log; none confirmed by Dat or
Vinh): scaled-down sizes (2 tokens of width 128, 512 features, 8 active); encoder input
standardised per layer (an affine map the projection can absorb); one frozen threshold after
training where Vinh uses BatchTopK in pools of 2,048 (measured: the two gates agree on 99.5%
to 99.8% of decisions and give the same scores); the default schedule trains the encoder before
the components where Vinh trains all at once (`--schedule together` is his; measured in the
schedule test); and the rule for adding a model, which is new.

Vinh's source for the encoder: `aspd/multimodel/v3/encoder.py` at commit `ada89b3` (local,
unpushed, branch `experiment-d/rolling-10m`), and
`docs/multimodel/aspd_v3_1_mathematical_specification.md` on `origin/main`. Dat's notation:
`docs/multimodel/multimodel_aspd_formulation.tex`.

## Files

| Path | What it is |
|---|---|
| `RESULTS.md` | Every number so far, with corrections. Kept current |
| `toy_model_formulation.tex`, `.pdf` | Design 2: formulation, what changed and why, rules, decision log (68 rows), attack log, open decisions |
| `toy_model_formulation_v1.tex`, `.pdf` | Design 1 as it was at run 1 |
| `README.md` | Layout and commands (older than this file) |
| `code/data.py`, `model.py`, `train_models.py`, `stage0.py` | Addition task, population tables (`POPS` in `model.py`), training and qualification of the toy models. A run folder's `population.json` says which models it holds |
| `code/pipeline.py`, `evaluate.py`, `regret.py` | **Design 2**. `pipeline.py --schedule staged` or `together` |
| `code/compare_schedules.py` | Table and verdicts of the schedule test |
| `code/tasks.py`, `train_task.py`, `task_table.py`, `task_progress.py` | The harder tasks and the survey |
| `code/lookup.py`, `stage0_lookup.py` | **Population 3** (lookup task): variables, the exchange test, feature labels, planted table; its Stage 0. `train_task.py --pop DIR --n N` trains a member |
| `code/taskdef.py` | What the decomposition takes from a task: inputs, answer positions, labels, planted table. Addition for a population whose specs name no task; lookup for `task = "hop12"` |
| `code/v1/` | Design 1, kept to reproduce run 1 |
| `slurm/population.sbatch` | Train and qualify a population (env `CODE`, `DIRS`, `STEPS`) |
| `slurm/pipeline.sbatch` | Design 2 batch (env `CODE`, `POP`, `SPECS`, optional `JOINT`, `COMPARE`) |
| `slurm/tasks.sbatch` | Task survey with MPS (env `CODE`, `OUT`, `RUNS`) |
| `slurm/lookup_population.sbatch` | Train the untrained members of the lookup population with MPS, then its Stage 0 (env `CODE`, `DIRS`). Not submitted |
| `slurm/stage0.sbatch`, `v1_pipeline.sbatch`, `mps_probe.sbatch` | History |
| `runs/pop_v1/` | Models 1 to 10, `variants/`, run 1 (`primary_s0`, `joint_s0`), and the schedule test `sched_{staged,together,staged_half}_s{0,1,2}/` with `summary_confirmation.json` each |
| `runs/pop_v2/` | Ten mixed-architecture models, `stage0_report.json`, `candidates/` (13 probes) |
| `runs/tasks_v2/` | Survey: 20 models (`.pt`), their logs and `survey.json` |
| `runs/hop_v1/` | Lookup population: `population.json`, models 1, 4, 7 (copied from the survey), `candidates/` (two spare seeds, untrained), `checks/` (CPU check of the Stage 0 test on models 1, 4, 7) |
| `runs/tasks_v1_cancelled_at_step2000/` | Logs of the flawed first survey |
| `runs/_code/` | Code snapshots the jobs ran from, so later edits cannot reach a running job |
| `runs/smoke/`, `runs/smoke_v2/` | Placeholder checkpoints and CPU test output. Never quote numbers from here |
| `synthetic_check/` | CPU check of design 1's losses (history) |
| `logs/` | Slurm output |

Python: `/blue/thai/share/multimodel-ASPD/repo/.venv/bin/python`. Set `HF_HUB_OFFLINE=1`.

## Where things stand, and what would come next

Nothing is queued. Each item below needs Dat's decision; none is approved.

1. **The design-2 failure.** What failed, in the staged runs: activations of models 1 to 3 at
   answer positions going into layer 2 (FVU 0.31 to 0.74, limit 0.20); the PRE dictionary
   (384 to 388 of 512 features never fire); accuracy with all matrices replaced (77% to 100%
   of clean, limit 95%). The half-length arm is worse on every count, so longer training is
   the first candidate arm, but it is a new named arm, not a fix to apply silently.
2. **The lookup population.** Written and checked on CPU (decisions 59 to 66 of the PDF).
   To train it, after Dat's go (one GPU, my estimate 1 to 2 hours):

       cd /blue/thai/share/multimodel-ASPD/evaluations/minhdatle/toy_models
       snap=runs/_code/lookup_$(date +%m%d_%H%M); cp -r code $snap
       export CODE=$PWD/$snap DIRS="hop_v1 hop_v1/candidates"
       sbatch --export=ALL slurm/lookup_population.sbatch

   It trains models 2, 3, 5, 6, 8, 9, 10 and spares 11, 12, then writes
   `runs/hop_v1/stage0_report.json`. A three-layer model that fails is replaced by spare 11,
   then 12 (copy the spare's checkpoint and spec into the member's slot, rerun Stage 0, and
   say so in `RESULTS.md`). This was submitted as job 55607488; read its result in
   `logs/toy-lookup-55607488.out`.
   The decomposition on it would be `slurm/pipeline.sbatch` with `POP=hop_v1` and, for the
   joint run, `--s0 1,2,3,4,5,6,7,8,9,10`. That run was approved and done (job 55615328,
   1 h 34 min, 32 GB of GPU memory, 0.41 s per dictionary step and 0.25 s per component
   step alone on a B200). It fails R1, R3 and Q1; see `RESULTS.md`. The larger-dictionary
   arm (`--C 2048`, `--K 8` and `--K 32`) was then approved and run; it fails the same
   rules. `slurm/pipeline.sbatch` now starts with a one-minute memory pre-flight.
   `code/replace_by_group.py` (CPU) shows which replaced matrices break a model.
   Open, for Dat: whether to judge by Vinh's gates (0.85) or keep the stricter rules, and
   what to do about the missing hop features (see `RESULTS.md`, "The pass marks against
   Vinh's").
   A known weakness: depth and mechanism are tied together in this population, the two-layer
   models give no planted zeros, and every zero sits in the one-layer models. Planting a
   difference by labels in three-layer models would fix it. Dat was told and chose to train
   the population as it is.
3. **Population 2** has passed Stage 0 and has never been decomposed.
4. **The late-model rule** (`--s0 1,2,5,8`, the rest added late) has never run on a GPU.

How the schedule test was submitted, as a template:

    cd /blue/thai/share/multimodel-ASPD/evaluations/minhdatle/toy_models
    export CODE=runs/_code/<snapshot> POP=pop_v1 \
      SPECS="sched_staged_s0:--s0 1,2,3,4,5,6,7,8,9,10 --seed 0 --schedule staged;..."
    sbatch --export=ALL slurm/pipeline.sbatch

`SPECS` contains commas, so it must go through the environment with `--export=ALL`. Five runs
sharing one B200 without MPS took 1.3 to 1.6 s per step; use MPS next time.

## Open decisions for Dat (Section 9 of the PDF)

- Replace the one-layer group? Two of three learned the whole task, so the planted zeros rest
  on three models (8, 9, 10). One-head one-layer models are naturally one-step-like; six
  candidates are already trained in `runs/pop_v1/variants/`.
- More architectural diversity: population 2 exists and is qualified (answering "10 identical
  models?"); whether it replaces population 1 is open.
- Which task: keep five-digit addition, or move to the lookup task.
- Schedule: staged or all at once (measured difference is small; see `RESULTS.md`).
- C and K for one shared code; the thresholds; whether NOCARRY belongs; Delta-ASPD connection.

## Not implemented yet

- Q1 (d): stability of labels across three dictionary seeds.
- Sharing classes over the use-level support, and Q3.
- Mechanism comparison with Dat's post-hoc measures (locus, parent sets, Jaccard, TV).
- Removal effect of the remainder; layer-sensitivity check.
- Arms B3 (straight-through support), B4 (Shared/Delta split), B6 (BatchTopK at evaluation).
  B1 and B2 are command-line options of `pipeline.py` already.

## Things that cost time before

- `sbatch --test-only` predicted starts days away; real submissions to
  `--partition=hpg-b200,hpg-rtx6000,hpg-turin --gres=gpu:1` started at once.
- `pdflatex` is `/apps/texlive/2020/bin/x86_64-linux/pdflatex`. `pdftoppm` is missing; to look
  at a page use `convert -density 80 "file.pdf[N]" -background white -alpha remove out.png`.
- A feature's variance at the first layer's attention input is zero at the query tokens (one
  constant embedding), so FVU there is undefined (`nan` in the tables is correct).
- These models use rotary positions: position is not linearly present in the residual. Do not
  use position as a control.
- A late model's decoders start random; if its error is still falling at the last logged step
  of the `late` phase, raise `--steps-late` before reading regret. For a fixed code the exact
  answer is least squares.
- The evaluation of design 2 uses new input seeds (7771, 8881); design 1 used 777 and 888.
- Nine processes on one GPU without MPS filled 182 of 183 GB and made no progress; split
  them or use MPS.
- A foreground `sleep` is blocked in this harness; wait with a background `until` loop.
- The scratchpad under `/tmp` exists on the login node only; compute nodes cannot see it.
