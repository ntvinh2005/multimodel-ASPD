# Reproduce the completion-stage measurements

Server checkpoints stay outside Git payloads. The canonical archive is
`/blue/thai/share/multimodel-ASPD/repo/evaluations/minhdatle/toy_models`; the former
outside-repository location is a compatibility symlink. Check hashes against
`ARCHIVE_MANIFEST.json`. Do not regenerate the ten source models.

Runtime Python: `/blue/thai/share/multimodel-ASPD/repo/.venv/bin/python`
(Python 3.13, PyTorch 2.8.0+cu128, Transformers 4.57.6). Code and source files
are preserved on main; historical source-training commits are unknown.

| Measurement | Merged executed revision | Job | Output below artifact root |
|---|---|---|---|
| Matrix localization / historical reproduction | `4bf8774f175940c103857716a98208c6a5bc0fbf` | 57279504 | phase1_job_v1 |
| Targeted same-loss refit / fresh retention | `37aa4a29e83ddf2a76fa43b39f58dd89ed51f49a` | 57280655 | phase1_refit_v1 |
| Blinded gate discovery / group validation | `e0f5c470d0ab24aa0eb599356310b46a26df5b33` | 57284047 | phase2_groups_v1 |
| Magnitude-screened contextual paths | `95aa0c588ffbc29bf90fbb9d7a834c6c35de15a5` | 57287265 | phase2_paths_v1 |
| Discovery-frozen original Q1 | `d7efd44b77d4ac0757bdfd1d65c3d44e8d6851b7` | 57287924 | q1_frozen_v2 |
| Finite-effect screen / new path confirmation | `21ae00cd0b98056bba97f0fdbf8f8fcc9a206b39` | 57288607 | functional_screen_v1 |
| Existing controlled seeds 0, 1, 2 | `4e93a6af692b3829dabbb59263f3fb82fa6d67e2` | 57289516 | controlled_replay_v1 |

Artifact root:
`/blue/thai/share/multimodel-ASPD/repo/.codex_runtime/toy-models-completion-20261228/artifacts`.
Logs are in the sibling `logs` directory. Clean detached runtime worktrees for
every job remain available. Raw per-input Q1 float32 tensors are in
`q1_frozen_v2/confirmation/raw_model_*.pt`, referenced by SHA256 in `q1.json`.
Published JSON/CSV/Gzip results retain per-input group/path effects and exact inputs.
Published CSV copies use LF line endings to match Git; original raw bytes remain
on the server, with a normalization receipt. Verify the publication checksums from
`experiments/toy_completion_v1` using `sha256sum --check --quiet results/ARTIFACTS.sha256`.

Local checks, from the repository root:

```bash
.venv/bin/pytest -q tests/test_toy_completion.py
.venv/bin/ruff check experiments/toy_completion_v1 tests/test_toy_completion.py
bash -n slurm/multimodel/toy_completion_controlled_replication.sbatch
```

The Slurm scripts `toy_completion_{diagnostics,refit,attribution,circuits,q1,
functional_screen,controlled_replication}.sbatch` record all CLI arguments, seeds,
sample counts and checkpoints. To reproduce a stage, use its exact merged revision,
set `TOY_CODE_ROOT`, `TOY_EXPECTED_COMMIT` and a **new** `TOY_OUTPUT_ROOT`, verify
no other GPU allocation is active/pending, then submit that script. Maximum one
concurrent GPU allocation; no arrays. Submission remains an external action.

The scientifically distinct protocols are [ATTRIBUTION_PROTOCOL.md](ATTRIBUTION_PROTOCOL.md),
[CIRCUIT_PROTOCOL.md](CIRCUIT_PROTOCOL.md), [Q1_PROTOCOL.md](Q1_PROTOCOL.md),
[FUNCTIONAL_SCREEN_PROTOCOL.md](FUNCTIONAL_SCREEN_PROTOCOL.md) and
[CONTROLLED_REPLICATION_PROTOCOL.md](CONTROLLED_REPLICATION_PROTOCOL.md).
Do not pool them into a single success metric. Candidate/graph SHA receipts are
sealed before their corresponding confirmation round.

Synthesis uses `controlled_report.py` then `report.py`. For an official release,
run from a clean checkout containing the committed exporter:

```bash
python -m experiments.toy_completion_v1.controlled_report \
  --results /absolute/path/to/results/controlled_replay
MPLCONFIGDIR=/tmp/toy-completion-mpl python -m experiments.toy_completion_v1.report \
  --results /absolute/path/to/results --out /new/absolute/release/path \
  --dashboard-json /new/absolute/toyCompletion.json --official
```

The exporter writes input-payload hashes, exporter code hash and Git revision,
model-level tables, CSV component effects and SVG/PNG figures. It refuses an
existing release directory or a dirty tracked exporter checkout in official mode.

Frontend source: `multimodel_dashboard/src/workbench/ToyCompletion.tsx` and the
generated `data/toyCompletion.json`. The route is `?toy-completion`; the existing
workbench header links to it. Build with `npm run build`, test with `npm test`.
The tested cached packages were React 19.3.0, TypeScript 5.9.3, Vite 7.3.7 and
Vitest 4.1.12 on Node 22.14.0. The tested build retains Vite's existing large-chunk
warning. Compiled output is `multimodel_dashboard/dist`; the repository dashboard
server serves this path when present (`aspd/multimodel/dashboard.py`).
