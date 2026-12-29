# Reproduce the frozen M4 E5 experiment

The prior M4 result is pinned at `1823c0a985fdd6f0ac1e24a6ecb7d46611c5c1e6`.
The single official CPU run was executed at
`fe859a9624fea10b3a28470beff6ef59d3c342b5`.
It used the same seed-2 checkpoint, archived arithmetic tokenizer,
dataset functions and source model as the
[previous M4 study](../toy_m4_circuit_v1/REPRODUCE.md).
The expected checkpoint SHA-256 is
`44adc9830ea03cef1271f8af8929b08c9abeca213263769993b607a984ae9e73`.

Run in a dedicated worktree with the existing checkpoint and archive
mounted. The runner loads the official hard states from the pinned
archived plan, checks archived input hashes, and seals the proposal
before sampling confirmation. It creates the full-grid namespace
only if all confirmation gates pass.

```bash
git switch --detach fe859a9624fea10b3a28470beff6ef59d3c342b5
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1
PY=/blue/thai/share/multimodel-ASPD/repo/.venv/bin/python
ARCHIVE=/blue/thai/share/multimodel-ASPD/repo/evaluations/minhdatle/toy_models
RUN=$(mktemp -d /tmp/aspd-m4-e5.XXXXXXXX)
"$PY" -m experiments.toy_m4_decisive_v1.run --archive "$ARCHIVE" --out "$RUN/official"
```

Return to the publication checkout containing this file to export.

```bash
"$PY" -m experiments.toy_m4_decisive_v1.publish --run "$RUN/official" \
  --out "$RUN/export" --dashboard "$RUN/m4Decisive.json"
(cd experiments/toy_m4_decisive_v1/results && sha256sum -c --quiet SHA256SUMS)
```

The raw files store the sealed proposal, chosen physical coordinates,
discovery tuples, exact confirmed predictions, actual K/V residual
vectors, measurement gates and finite edge effects. In each scored
prediction the first entry is the digit-one minus digit-zero logit,
the second is argmax over the ten digit logits, and the third is
the digit-one margin against the strongest alternative. Report
figures use one-based layer labels and zero-based token positions.
