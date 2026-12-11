# Experiment D continuation preparation

This report records the work on top of `experiment-d/gemma-meditron@f5c300eb0004d3915f4add6b1dd032edf33f08ad`. It scopes the existing 10M pilot and the guarded, append-only path to 500M.

## Result

**The pilot inputs have published qualification receipts. A pilot submission and training result remain unverified because the documented HiPerGator login requires authentication.**

| Step | Criterion | Measured | Verdict |
| --- | --- | --- | --- |
| Published model and native behavior qualification | Verified source coordinates and replicated medical probability endpoint | 288 tensors, 112 hooks, +0.414 nats relative to ARC | Published pass |
| Published 10M corpus | 1,221 ordered steps and four complete holdout pools | 10,002,432 training and 8,192 validation anchors | Published pass |
| 10M training | An authenticated allocation, exact resume, and held-out bank qualification | No new submission in this session | Blocked |
| 500M | Reviewed pilot, full certified corpus and measured storage admission | 500M compiler and receipt checks implemented. Full corpus and main approval pending | Blocked |

## 1. Published evidence — what can be reused?

The existing [native qualification](README.md) and [independent follow-up](readiness_followup/README.md) are the run records. This section corroborates their public references.

**Criterion.** Exact checkpoint repositories, revisions, architecture and token coordinates must agree with the published receipts. A direct-parent claim requires independent lineage evidence.

### 1.1 Method

Compare Hub revision and model metadata with the source receipts. Replicate local behavior-summary verification from the pinned raw scores. Stable ordering, decisions, counts and file digests remain exact. Bootstrap floating-point interpolation allows only relative tolerance `1e-12` and absolute tolerance `1e-15`.

### 1.2 Setup

| What | Value |
| --- | --- |
| Reference | `google/gemma-2-2b-it@299a8560bedf22ed1c72a8a11e7dce4a7f9f51f8` |
| Target | `EPFLiGHT/Meditron3-Gemma2-2B@fb90da902bbf1cb549467702be52524b352f2dac` |
| Native evaluation | Jobs `55233490` and `55262851` on two B200s |
| Inputs | `sources.json`, `behavior.json`, `benchmark_measurements.json`, `readiness_followup/{population,scores,summary}.json` in this directory |

```powershell
$env:PYTHONUTF8='1'
python -m pytest -q tests/test_multimodel_experiment_d.py --basetemp D:/aspd-experiment-d-targeted
```

### 1.3 Results

**Published baseline qualified for an exploratory pilot.** The original behavioral gate remains unqualified. The independent, predeclared listed-answer probability contrast was +0.414 nats with a paired 95% interval of [0.253, 0.573]. Full source weight hashes and native hook parity were measured on the published runs. Current local requests verified revision metadata. The gated public Gemma file endpoint returned HTTP 401, so the weight and native hook results rely on the existing receipts.

### 1.4 Reading it

- The Meditron model card prose names the Gemma base model, while its metadata names the instruction-tuned checkpoint. The comparison is between two compatible checkpoints. The direct parent remains unresolved. [Pinned Meditron model card](https://huggingface.co/EPFLiGHT/Meditron3-Gemma2-2B/blob/fb90da902bbf1cb549467702be52524b352f2dac/README.md)
- The public OpenMeditron alias currently resolves to the same Meditron revision. The historical Crosscoder source-model revisions remain unrecorded in its trainer receipts.
- PRE remains the input to `input_layernorm` for Q, K and V. MID remains the input to `pre_feedforward_layernorm` for O, Gate, Up and Down. The recorded matrix reconstruction uses each projection's own native input and output.
- The existing parameter-difference audit covers every native layer. L9–L16 contain 24.16% of squared parameter change. That statistic leaves behavioral localization unresolved.
- The parameter-difference evaluator keeps the reference matrix input the same on the two sides. It keeps the original training losses. See [the formulation](README.md#parameter-differences).

### 1.5 Files

| File | Contents |
| --- | --- |
| [sources.json](sources.json) | Native weights, tensor and tokenizer checksums |
| [qualification.json](qualification.json) | Native inference and capture evidence |
| [readiness_followup/summary.json](readiness_followup/summary.json) | Prespecified independent probability result |
| [parameter_differences.json](parameter_differences.json) | Frobenius and bounded randomized spectrum audit |

## 2. Corpus and 500M continuation — what remains blocked?

`aspd.multimodel.cli.experiment_d_corpus`, `aspd.multimodel.cli.experiment_d_stage` and `aspd.multimodel.cli.train_aspd_v3_2b` implement the verified prefix and guarded continuation.

**Criterion.** Verify all 61,036 step digests, preserve all 1,221 pilot digests in order, and reach measured capacities of 450,006,221 general and 50,000,691 medical anchors. Before execution, bind an approved main stage to the pilot checkpoint, held-out qualification, reviewed source commit, corpus and current storage.

### 2.1 Method

Append screened PMC windows with their original article identities. Extend the general stream from the same pinned Pile revision when the retained input is exhausted. Preserve the original split, screening and accepted-anchor schedule. The continuation starts from the reviewed 10M exact-resume checkpoint, retains that checkpoint and writes model-only milestones at 25M, 50M, 100M, 250M and 500M. Each later exact-resume checkpoint binds the same full schedule. The 10M full checkpoint remains the record at that boundary.

### 2.2 Setup

| What | Value |
| --- | --- |
| Config | `configs/multimodel/aspd_v3/experiment_d_gemma_meditron.yaml` |
| Pilot corpus | `readiness_followup/dataset.json` and `readiness_followup/alignment.json` bind the existing Blue paths |
| Sources | `monology/pile-uncopyrighted@3be90335b66f24456a5d6659d9c8d208c0357119` and the pinned December 10, 2026 PMC Open Access inventory |
| Full mixture | 90% general and 10% medical accepted anchors, using `contiguous-v2` and 1,536-character non-overlapping article windows |
| Main scope | Reviewed after the pilot. No main review receipt exists in this worktree |
| Milestone steps | 1,221, 3,052, 6,104, 12,208, 30,518 and 61,036 |

For a future authorized CPU allocation, set the paths below to the existing pilot evidence and newly verified PMC acquisition receipts. `CORPUS_BYTES` is the approved output allowance in bytes. The compiler checks live project usage before writing.

```bash
python -m aspd.multimodel.cli.experiment_d_corpus \
  --config configs/multimodel/aspd_v3/experiment_d_gemma_meditron.yaml \
  --sources "$D_NATIVE/sources.json" --general "$D_PINNED_GENERAL" \
  --medical "$D_PMC_PILOT" --medical "$D_PMC_EXTENSION" \
  --benchmarks "$D_BENCHMARKS" --output "$D_FULL_CORPUS" \
  --workers 4 --steps 61036 --leakage-screen contiguous-v2 --medical-window-chars 1536 \
  --base-manifest "$D_PILOT_CORPUS/dataset.json" --base-alignment "$D_PILOT_CORPUS/alignment.json" \
  --extend-general-from-pile --max-output-bytes "$CORPUS_BYTES"
```

Use the binder only once the researcher-approved review covers the chosen milestone. `D_FULL_STATIC` binds the same sources and behavioral evidence with the full dataset and alignment. `D_CONTINUATION` binds the pilot dataset, pilot alignment, pilot report, pilot validation, predecessor, 500-step report and the two AuxK canaries and preflight.

```bash
python -m aspd.multimodel.cli.experiment_d_stage \
  --config configs/multimodel/aspd_v3/experiment_d_gemma_meditron.yaml \
  --scope "$D_MAIN_REVIEW" --scope-sha256 "$D_MAIN_REVIEW_SHA" --static "$D_FULL_STATIC" \
  --git-sha "$REVIEWED_GIT_SHA" --steps "$D_MILESTONE" --continuation "$D_CONTINUATION" \
  --output "$D_BOUND_STAGE"
python -m aspd.multimodel.cli.train_aspd_v3_2b \
  --config configs/multimodel/aspd_v3/experiment_d_gemma_meditron.yaml \
  --mode main --strategy model_owned --max-steps "$D_MILESTONE" \
  --run-dir "$D_FRESH_JOB_DIR" --resume-checkpoint "$D_PREDECESSOR" \
  --experiment-c-evidence "$D_BOUND_STAGE/evidence.json" \
  --experiment-c-authorization "$D_BOUND_STAGE/authorization.json" --experiment-d-admission-only
```

### 2.3 Results

**Full corpus and main execution are unqualified.** The historical 10M receipts certify 9,002,189 general and 1,000,243 medical accepted anchors. The broader retained source screens counted 9,003,117 and 3,006,079 available training anchors. Those measured quantities are below full-run capacity. No new anchors were measured in this session.

| Planning case | Project peak | Meaning |
| --- | ---: | --- |
| 10M pilot | ~1.527 TB | Historical baseline less recorded redundant allocations. Live check needed |
| 500M with retained 10M recovery and subsequent exports | ~1.839 TB | About 239 GB above the previously recorded 1.60 TB ceiling |

The projection uses 1,326,669,693,440 baseline bytes and about 25.838 GB of recorded reclamation before later growth. It is not a fresh project-quota measurement. A measured throughput is required for scheduling. At 1,500 accepted anchors/s, training from the pilot to the final target would take about 90.7 hours before overhead.

### 2.4 Reading it

- A separate main review binds the exact corpus, pilot validation, checkpoint, source commit and milestone. The 10M scope cannot authorize main.
- The admission-only command checks receipts and live storage without loading GPUs. The Slurm template starts only inside an independently authorized allocation.
- The full extension requires fresh accepted anchors and the same verified pilot prefix. Shortage in either domain fails the compiler.
- Exact resume mechanics and GPU throughput for an executed Experiment D training stage remain unmeasured.

### 2.5 Files

| File | Contents |
| --- | --- |
| [dataset.json](readiness_followup/dataset.json) | Measured pilot corpus capacity and source receipts |
| [alignment.json](readiness_followup/alignment.json) | Ordered pilot step digests |
| [Main Slurm template](../../../../slurm/multimodel/aspd_v31_experiment_d_main_PROPOSAL.sbatch) | A single approved milestone with no auto-submission |
| [Pilot Slurm launcher](../../../../slurm/multimodel/aspd_v31_experiment_d_pilot.sbatch) | Four-step, 500-step and 1,221-step gates and held-out evaluation |

## 3. Crosscoders — what can be compared?

The [paper](https://arxiv.org/html/2504.02922v4#A9.SS2) and public releases give the external baselines.

**Criterion.** Compare only on matched text and measured activation boundaries, with historical source revisions identified when available.

### 3.1 Method

Use common examples for domain selectivity, activation-level Latent Scaling and causal specificity. Keep ASPD parameter-difference recovery and Crosscoder activation reconstruction as distinct measurements.

### 3.2 Setup

| External checkpoint | Revision | Trainer size and configuration |
| --- | --- | --- |
| L16 BatchTopK | `507b432fd6fced997298d901bc4e796a6a87340a` | 2,304 activation width, 73,728 features, initial K=2,048 annealed to 100, 76,857 steps |
| L16 L1 | `5e69c73c88b881ae551278ae8fda27ced3d6a0fc` | 2,304 activation width, 73,728 features, L1 coefficient 0.038 |

The public cache code selects native decoder blocks, and the training script reads `layer_16_out` for layer 16. The published trainer files record `submodule_name: null`. This verifies the public code convention. Exact historical cache bytes and source-model revisions are unavailable in those files. [Public activation collector](https://github.com/science-of-finetuning/sparsity-artifacts-crosscoders/blob/d67ec6a6175965c470d104d9be9dedf6c95fdffd/scripts/collect_activations.py) · [Public trainer](https://github.com/science-of-finetuning/sparsity-artifacts-crosscoders/blob/d67ec6a6175965c470d104d9be9dedf6c95fdffd/scripts/train_crosscoder.py)

### 3.3 Results

**Publication metadata verified.** The paper reports 50M LMSYS tokens plus 39M medical tokens from BioInstruct, Medical-o1-Reasoning-SFT and MedRAG PubMed. Experiment D retains its distinct 90/10 Pile–PMC anchor mixture. No Crosscoder was run for this preparation.

### 3.4 Reading it

- The Crosscoder decoder-block output is distinct from the PRE and MID inputs within L16.
- Exact comparison needs a matched native activation collection and checkpoint provenance. Sparsity and reconstruction values retain their method-specific definitions.

### 3.5 Files

| File | Contents |
| --- | --- |
| [TopK trainer](https://huggingface.co/science-of-finetuning/gemma-2-2b-it-Meditron3-L16-k100-lr1e-04-local-shuffling-CCLoss/blob/507b432fd6fced997298d901bc4e796a6a87340a/trainer_config.json) | Published BatchTopK training configuration |
| [L1 trainer](https://huggingface.co/science-of-finetuning/gemma-2-2b-it-Meditron3-L16-mu3.8e-02-lr1e-04-local-shuffling-CCLoss/blob/5e69c73c88b881ae551278ae8fda27ced3d6a0fc/trainer_config.json) | Published L1 training configuration |

## 4. Local verification

The focused Experiment D suite passed 14 tests. The wider CPU selection passed 84 tests. Two existing checks require Linux filesystem features for allocated-block accounting and atomic checkpoint directory synchronization. Their Linux verification remains pending.

The Workbench passed 85 tests and its production build. A headless browser opened the built Experiment D view in dark mode, displayed the archived probability assay, and confirmed that pilot results were labeled unavailable. The existing Experiment C evidence and checkpoints were preserved.

HiPerGator returned `Permission denied (publickey,keyboard-interactive)` to the documented noninteractive login. Live job history, Blue usage, current resource approval, the native training preflight, pilot checkpoint and held-out scores remain unverified. This work submitted no Slurm jobs.
