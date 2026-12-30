# Reproduce same-lineage carry transplantation

Use the checked-out implementation with a mounted nat_v1 archive and the original seed-2 artifact. Paths below use the current HiPerGator project. The protocol records the seeds, frozen intervention settings and stopping rules.

```bash
project=/blue/thai/share/multimodel-ASPD/repo
checkout=$(git rev-parse --show-toplevel)
archive="$project/evaluations/minhdatle/toy_models"
py="$project/.venv/bin/python"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1
scratch=$(mktemp -d "$project/.codex_runtime/toy-transplant-run.XXXXXXXX")
"$py" -m experiments.toy_transplant_v1.run --archive "$archive" --out "$scratch/preflight.json" --preflight
"$py" -m pytest -q tests/test_toy_transplant.py tests/test_toy_amplify.py
sha256sum experiments/toy_transplant_v1/*.py experiments/toy_transplant_v1/PROTOCOL.md > "$scratch/source.sha256"
```

After explicit HPC authorization, submit the one-B200 job from this checkout. Script output uses a new path. Each native seed directory retains the sampled weight and optimizer snapshots. Scored operands and model predictions are paired rows in NPZ files and load with `allow_pickle=False`.

```bash
sbatch --parsable --output="$scratch/%j.out" --error="$scratch/%j.err" \
  experiments/toy_transplant_v1/evaluate.sbatch "$checkout" "$py" "$archive" "$scratch/run" "$scratch/source.sha256"
```

Keep `provenance.json`, `frozen.json` and the raw ledgers together. The freeze contains all discovery-selected settings before confirmation inputs are sampled. A run without `result.json` has no terminal confirmation receipt. Export can read checkpoint, donor and confirmation receipts individually for a partial run.

```bash
"$py" -m experiments.toy_transplant_v1.publish --run "$scratch/run" --out "$scratch/export" \
  --dashboard multimodel_dashboard/src/workbench/data/toyTransplantation.json
```

Open the dashboard at `/?toy-completion` and select a seed in **Shared carry transplantation**. The donor validation, direct intervention and coordinate alignment follow-up are reported separately. [Protocol](PROTOCOL.md)
