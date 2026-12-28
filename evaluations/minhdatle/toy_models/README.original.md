# Toy-model experiment for multi-model ASPD

Ten small transformers do five-digit addition; their differences are planted, so the sharing
pattern that the method reports can be scored.

Nothing here is a result about Gemma, Meditron or any real model.

**Continuing this work? Read `HANDOFF.md` first.**

## Where it stands (13 December 2026)

- Stage 0 (train and qualify the ten models): done, passed.
- Design 1 (one gate per model through linear adapters): ran once, failed its main test.
- Design 2 (one on/off pattern for all models, Vinh's v3.1 encoder at toy size): implemented,
  checked on CPU, **not trained**.

## Layout

| Path | What it is |
|---|---|
| `HANDOFF.md` | State of the work, rules, next command |
| `toy_model_formulation.tex`, `.pdf` | Design 2: formulation, rules, decision log, attack log |
| `toy_model_formulation_v1.tex`, `.pdf` | Design 1 as it was at run 1 |
| `RESULTS.md` | Every number so far |
| `code/data.py` | The task: tokens, carry variables, the three label rules, split by hash, input pairs for the causal fingerprint |
| `code/model.py` | The population (models 1-10) and the candidate one-layer variants (11-16) |
| `code/train_models.py`, `code/stage0.py` | Stage 0: train one toy model; behavioural and causal fingerprints, rule R0 |
| `code/pipeline.py` | Design 2: encoder over the initial set, per-layer decoders, late models, rank-one components |
| `code/evaluate.py` | Design 2: collapse numbers, labels, read / write / use per model, rules R1-R3, Q1 |
| `code/regret.py` | Design 2: late models against the joint run (Q2) |
| `code/v1/` | Design 1, kept to reproduce run 1 |
| `slurm/stage0.sbatch`, `slurm/pipeline.sbatch`, `slurm/v1_pipeline.sbatch` | Job scripts (one GPU each; logs go to `logs/`) |
| `runs/pop_v1/` | Population 1: checkpoints, `stage0_report.json`, one folder per pipeline run |
| `runs/smoke/` | Placeholder checkpoints and CPU test output; no number from here means anything |
| `synthetic_check/` | CPU check of design 1's losses on planted features |

## How to run

GPU jobs need Dat's go first (see `HANDOFF.md`).

    # Stage 0 (done): train the ten models and qualify them, about 35 minutes on one GPU
    sbatch --export=ALL,RUN=pop_v1,STEPS=40000 slurm/stage0.sbatch

    # Design 2: configurations run in parallel on one GPU, each followed by its evaluation,
    # then every run with late models is compared with the joint run
    export POP=pop_v1 JOINT=joint_v2 SPECS="joint_v2:--s0 1,2,3,4,5,6,7,8,9,10 --seed 0;primary_v2:--s0 1,2,5,8 --seed 0"
    sbatch --export=ALL slurm/pipeline.sbatch

    # By hand
    cd code
    python pipeline.py --pop ../runs/pop_v1 --out ../runs/pop_v1/NAME --s0 1,2,5,8 --seed 0
    python evaluate.py --pop ../runs/pop_v1 --run ../runs/pop_v1/NAME --split confirmation
    python regret.py   --pop ../runs/pop_v1 --run ../runs/pop_v1/NAME --joint ../runs/pop_v1/joint_v2

Python is `/blue/thai/share/multimodel-ASPD/repo/.venv/bin/python`; set `HF_HUB_OFFLINE=1`.

## Results

See `RESULTS.md`.
