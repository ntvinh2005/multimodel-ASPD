# Ten toy models for multi-model ASPD

This experiment was moved into the repository on 28 December 2026. Start with
[ARCHIVE.md](ARCHIVE.md) for the archive layout and verification instructions,
[HANDOFF.md](HANDOFF.md) for the research handoff, and [RESULTS.md](RESULTS.md) for
the recorded measurements. Later run-specific checks are retained under `runs/`.

The four populations `pop_v1`, `pop_v2`, `hop_v1`, and `nat_v1` each contain ten
model specifications. They cover five-digit addition and a 12-hop lookup task.
See [code/model.py](code/model.py) and each population's `population.json`.

The [original README](README.original.md) is preserved verbatim. Its 13 December
status is historical and is superseded by the later handoff, results, and run
artifacts. This import does not rerun or independently validate the experiments.

Code, reports, source snapshots, logs, and small run evidence are versioned here.
Checkpoint tensors remain on HiPerGator and are inventoried by SHA-256 in
[ARCHIVE_MANIFEST.json](ARCHIVE_MANIFEST.json).
