# Reproduce the seed-2 arithmetic study

The ladder ran at `dbd6597c3076f21cfbe591497c2ee0fa26b0f51a`.
The follow-ups ran at `3acb179598b45d50b1b7ebc3be4e4da52c444534`.
The measured parent is `e73f755225168124f8def5cc02e82972ba6af1e5`.
All measurements use CPU and the archived source checkpoints plus
`$BASE/.codex_runtime/toy-distributed-artifacts/official-seed2/training/state.pt`.
The SHA256 of the dictionary is
`44adc9830ea03cef1271f8af8929b08c9abeca213263769993b607a984ae9e73`.
Run in the project root at the corresponding measurement revision using
the published library and the local file locations below. Use new output
directories. Decompressed manifests record each model hash, the archived
code hashes, the exact plan digests and prior comparison inputs.

```bash
BASE=/blue/thai/share/multimodel-ASPD/repo
PY="$BASE/.venv/bin/python"
ARCHIVE="$BASE/evaluations/minhdatle/toy_models"
RUN="$BASE/.codex_runtime/toy-complex-reproduction"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1

"$PY" -m pytest -q tests/test_toy_completion.py
"$PY" -m experiments.toy_complex_v1.run --archive "$ARCHIVE" --out "$RUN/discovery"
read -r PLAN_SHA _ < <(sha256sum "$RUN/discovery/plan.json")
"$PY" -m experiments.toy_complex_v1.run --archive "$ARCHIVE" --out "$RUN/ladder" \
  --plan "$RUN/discovery/plan.json" --plan-sha "$PLAN_SHA"
```

At the follow-up revision, the relay reuses the frozen four-hop hypotheses
and archive and the integration test excludes the relay cases.

```bash
"$PY" -m experiments.toy_complex_v1.relay --archive "$ARCHIVE" \
  --discovery "$RUN/discovery" --ladder "$RUN/ladder" --out "$RUN/relay"
"$PY" -m experiments.toy_complex_v1.integrated --archive "$ARCHIVE" \
  --ladder "$RUN/ladder" --ladder-discovery "$RUN/discovery" \
  --relay-inputs "$RUN/relay/inputs.json" --out "$RUN/integrated"
```

At a revision containing the native comparison and final exporter, run
the lightweight native rule checks on the same ladder inputs, then
generate the published tables and figures.

```bash
"$PY" -m experiments.toy_complex_v1.native --archive "$ARCHIVE" \
  --ladder "$RUN/ladder" --out "$RUN/native.json"
"$PY" -m experiments.toy_complex_v1.publish --discovery "$RUN/discovery" \
  --ladder "$RUN/ladder" --relay "$RUN/relay" --integrated "$RUN/integrated" \
  --native "$RUN/native.json" --out "$RUN/export" --dashboard "$RUN/complexCarry.json"
(cd experiments/toy_complex_v1/results && sha256sum -c SHA256SUMS)
```

PDF metadata can include a different creation time on reproduction.
Absolute paths and revision metadata can also differ. All raw receipts
and sealed plans are available in the published result tree.
