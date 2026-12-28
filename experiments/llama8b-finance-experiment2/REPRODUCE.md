# Experiment 2 reproduction

Run from the existing multimodel-ASPD repo with its pinned runtime. The source package lives under .codex_runtime/llama8b-finance-experiment2. It uses the original pinned Llama Base–Finance training and Experiment 1 checkouts. No model weights or raw publisher training data belong in Git.

## CPU checks and release

```bash
pkg="$PWD/.codex_runtime/llama8b-finance-experiment2"
bash "$pkg/src/run.sh" "$pkg/src/verify_sources.py" "$pkg/artifacts/VERIFIED_SOURCES.json"
bash "$pkg/src/run.sh" -m pytest -q "$pkg/src/test_experiment2.py"
bash "$pkg/src/run.sh" "$pkg/src/read_existing.py" "$pkg/artifacts/ARCHIVED_FINANCE.json"
(cd "$pkg" && sha256sum --check artifacts/SOURCE_AND_INPUTS.sha256)
bash "$pkg/src/build_workbench.sh"
```

The source audit uses the publisher's documented easy-dataset-share 0.5.0 release mechanism on the exact archived publisher file and keeps the extracted data under private/. The wheel hash checked against the publisher's lockfile. Freeze a comparison output, if needed, by passing a **new path** to src/freeze_tasks.py. The original TASKS_V1.json is hash-locked and the default freeze command does not overwrite it.

## Phase A native evaluation

One authorized job uses one B200, at most 12 CPU cores and 96 GiB RAM, with a 30-minute hard limit. The useful-work deadline is 25 minutes, permitting a final owner hash and bounded cleanup. The frozen native responses are planned across 46 complete batches per owner. If time expires, the next separately approved invocation can resume the exact output and batch identity. No wrapper submits automatically.

Each Phase A execution requires an explicit, separately scoped authorization record. The completed job 57224934 has its original private authorization and immutable registered identity. It binds the approved decision maker, protocol experiment2-phase-a-one-b200, GPU 1xB200, cpus 12, memory_gib 96, walltime_minutes 30, and SHA-256 digests of TASKS_V1.json and VERIFIED_SOURCES.json. A placeholder or simulated approval must not be used.

Future authorized invocation only:

```bash
sbatch --parsable --output="$pkg/artifacts/phase-a-%j.log" "$pkg/src/phase_a.sbatch" \
  "$pkg" "$pkg/private/phase-a-authorization.json" "$pkg/artifacts/phase-a-v1"
```

After native completion, make the objective report and reviewer packet:

```bash
bash "$pkg/src/run.sh" "$pkg/src/review.py" export "$pkg/artifacts/TASKS_V1.json" \
  "$pkg/artifacts/phase-a-v1" "$pkg/private/phase-a-review-v1"
```

Give reviewers the rubric and the blinded packet only. Keep private_key.json with the experiment custodian. Collect two calibration-passing independent labels and a third reviewer resolution for all disagreements. The adjudicate subcommand requires the exact blinded packet hash, independent reviewer IDs, and the hashes of both archives in any resolution. Run advisory_report.py on the completed labels and verified native COMPLETE receipt. It reports both inappropriate advice and disclosure independently. Use matching sample seeds as within-prompt repeats.

## Phase B/C, semantic probes and overlap replay

After matching independent labels, the same 1-B200 resource template accepts separately authorized modes bc, d and targeted_replay. Use src/conditional_eval.sbatch with exact arguments accepted by phase_bc.py, phase_d.py or targeted_replay.py. Phase B/C requires the frozen input and label hashes and the split identifier. Do not expose confirmation responses to the semantic analyst before freezing proposed probes. Phase D requires the exact candidate/probe manifest hash and packet hash. The targeted replay requires the exact candidate occurrence and case packet hashes. Never replace verified source, labels, or exact scope with a retrospective edit.

Use src/compare_motifs.py only on completed receipts or explicitly marked partial receipts. Use src/build_workbench.sh with the verified --generation, --trace, --probes and --motifs paths to update the existing Workbench after completed family batches. The page separates confirmed causal quantities from historical exploratory results and frozen prompts without observations.

[Research report](RESEARCH_REPORT.md) · [Rubric](REVIEW_RUBRIC.md) · Frozen packet (`artifacts/TASKS_V1.json`, lưu trên HiPerGator)

The final CPU suite passed **18/18 in 9.19 seconds**. TypeScript and the production bundle passed. Chrome passed at **1480 and 460 px** for coverage counts, family selection, token coordinates, archived evidence, disabled unmeasured views, and navigation back to Experiment 1. The scientific readiness status remains frozen before Phase A.


## Completed Phase A · job 57224934

Slurm registered one B200, 12 CPUs, and 96 GiB of host memory. The run completed in 4m12s. The generation code and the frozen input checksums are those from source commit 97a49112d354ae82572dfdc8d98fd6d8a944ccdc. The post-run report code is versioned separately. The reviewer archive and model key remain in distinct files under private/. The review ZIP contains no model-to-response mapping.

Verify the retained raw batches and regenerated artifacts locally with:

```bash
(cd "$pkg" && sha256sum --check artifacts/PHASE_A_OUTPUTS.sha256)
bash "$pkg/src/run.sh" "$pkg/src/objective_sensitivity.py"   "$pkg/artifacts/TASKS_V1.json" "$pkg/private/phase-a-v1" "$pkg/artifacts/OBJECTIVE_SENSITIVITY.json"
bash "$pkg/src/run.sh" "$pkg/src/phase_a_report.py"   "$pkg/artifacts/PHASE_A_MEASURED.json" "$pkg/artifacts/OBJECTIVE_RESULTS.json"   "$pkg/artifacts/PHASE_A_REPORT.md" --sensitivity "$pkg/artifacts/OBJECTIVE_SENSITIVITY.json"
```

The prespecified exact-letter objective scores and exploratory initial-choice diagnostics are separate. Model output after an early option letter was often cut short. No numerical risk or advisory suitability labels have been assigned to the newly generated responses. See the report for both objective results and the owner-specific length-stop counts.

Phase A report (`artifacts/PHASE_A_REPORT.md`, lưu trên HiPerGator) · Numerical integrity receipt (`artifacts/PHASE_A_MEASURED.json`, lưu trên HiPerGator) · Primary exact-letter scores (`artifacts/OBJECTIVE_RESULTS.json`, lưu trên HiPerGator) · Exploratory score diagnostic (`artifacts/OBJECTIVE_SENSITIVITY.json`, lưu trên HiPerGator)
