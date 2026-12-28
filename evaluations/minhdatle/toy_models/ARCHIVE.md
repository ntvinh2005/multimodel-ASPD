# Ten-model toy experiment archive

Imported on 28 December 2026 from the existing HiPerGator experiment at
`/blue/thai/share/multimodel-ASPD/evaluations/minhdatle/toy_models`.
The canonical local directory is now
`/blue/thai/share/multimodel-ASPD/repo/evaluations/minhdatle/toy_models`.
The original path is retained as a compatibility symlink, so historical absolute
paths in job scripts, logs, and the two existing checkpoint symlinks still resolve.

## Reading the experiment

- [HANDOFF.md](HANDOFF.md): research handoff and decisions.
- [RESULTS.md](RESULTS.md): recorded measurements and qualifications.
- [toy_model_formulation.pdf](toy_model_formulation.pdf): formulation and decision log;
  [LaTeX source](toy_model_formulation.tex).
- [toy_model_formulation_v1.pdf](toy_model_formulation_v1.pdf): earlier design;
  [LaTeX source](toy_model_formulation_v1.tex).
- [code/model.py](code/model.py): model population specifications.
- `runs/{pop_v1,pop_v2,hop_v1,nat_v1}/population.json`: four populations with ten
  model specifications each. Stage 0 reports and subsequent run evidence are
  retained alongside the configurations and archived execution sources.
- [README.original.md](README.original.md): unmodified historical README. Its
  13 December status predates later entries in the handoff, results, and run checks.

The archive includes both successful and failed historical arms. Importing their
reports does not independently verify the scientific conclusions or turn toy-task
results into evidence about full-size language models. No experiment was rerun
as part of this import. Recorded scientific settings and execution code are
preserved verbatim.

## What is on GitHub

The Git snapshot contains execution code, archived code snapshots, configuration,
formulation sources and PDFs, reports, training histories, job logs, population
manifests, and small run artifacts. Checkpoint tensors and generated Python/LaTeX
files remain in the local directory. Their original paths, sizes, timestamps, and
SHA-256 values are recorded in [ARCHIVE_MANIFEST.json](ARCHIVE_MANIFEST.json).
No original file was deleted during relocation.

Two large post-hoc JSONL files are published as deterministic, lossless gzip files:

- `runs/pop_v1/sched_staged_s0/posthoc_v1/compare/comparisons.jsonl.gz`
- `runs/pop_v1/sched_staged_s0/posthoc_v1/profiles/component_parent_profile.jsonl.gz`

Their decompressed SHA-256 values match the original files in the manifest. The
uncompressed originals remain on HiPerGator. After cloning, `gzip -dk PATH.jsonl.gz`
reconstructs either JSONL file if the existing analysis scripts need it.

`publication` and `published_path` in the manifest distinguish exact Git copies,
gzip copies, local checkpoints, generated files, and local symlinks. For the
original README entry, `published_path` points to `README.original.md`.

## Checking the downloaded archive

From this directory, run:

```bash
sha256sum -c SHA256SUMS
```

This verifies every published file, including the manifest and compressed JSONL
files. The checksum list excludes itself. A Git clone contains the published
evidence; the local checkpoint payload must be obtained separately for replay.
This archive does not claim that those tensors have been released remotely.

## Running and provenance

Historical Slurm files are retained as executed, including their original
HiPerGator paths. Inspect the handoff and execution-source snapshots before
reusing them. A new machine needs its own paths, dependencies, and checkpoint
payload; a future run needs separate authorization and a fresh output namespace.
The import does not submit jobs or change any training or evaluation setting.

The manifest records provenance that exists in the original directory. Missing
historical Git revisions, environment locks, or dataset provenance have not been
invented. The repository commit containing this archive identifies the published
snapshot, not the source revision of an earlier uncommitted experiment.
