# Reproduce the final seed-2 comparison

The archived experiments are pinned at `ae74d7c69fe071b2df927b8096e68d28c3d4f10a`.
The frozen CPU comparison was executed from
`efa572aa97d22714267dde3038d9910b087463c6`. It uses the existing nat_v1
source model files, arithmetic vocabulary and split rules, and the
seed-2 dictionary whose SHA-256 is
`44adc9830ea03cef1271f8af8929b08c9abeca213263769993b607a984ae9e73`.
The loader checks archived model, code, dictionary and input hashes.

From a clean, dedicated project worktree with the existing archive
and checkpoint mounted:

```bash
git switch --detach efa572aa97d22714267dde3038d9910b087463c6
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1
PY=/blue/thai/share/multimodel-ASPD/repo/.venv/bin/python
ARCHIVE=/blue/thai/share/multimodel-ASPD/repo/evaluations/minhdatle/toy_models
RUN=$(mktemp -d /tmp/aspd-cross-model.XXXXXXXX)
"$PY" -m experiments.toy_cross_model_v1.run --archive "$ARCHIVE" --out "$RUN/official"
```

Return to the publication checkout to regenerate the coverage tables,
figures and dashboard payload.

```bash
"$PY" -m experiments.toy_cross_model_v1.publish --run "$RUN/official" \
  --out "$RUN/export" --dashboard "$RUN/finalCrossModel.json"
(cd experiments/toy_cross_model_v1/results && sha256sum -c --quiet SHA256SUMS)
```

The archived inputs contain four discovery cubes followed by four
confirmation cubes. All six models share those exact matched tuples.
The prediction receipts store the actual argmax digits, together with
paired signed effects, confidence intervals, matched directions and
finite edge measurements. Layers and positions in machine-readable
files are zero based. Rendered layer labels are one based.
