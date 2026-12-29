# Reproduce seed-2 carry localization

The main localization was measured at
`30793fbcddb283030aa8e664977bcfd962decb9e`. The fresh follow-up with
pre-query read controls and exact routing was measured at
`a094337da3ad7850f1fad7d8ca06721b35f7656c`. Both use the state at
`$BASE/.codex_runtime/toy-distributed-artifacts/official-seed2/training/state.pt`
with SHA256
`44adc9830ea03cef1271f8af8929b08c9abeca213263769993b607a984ae9e73`.
The source model hashes and earlier path receipts are in the
compressed manifests. Use the measured revision for each command.

```bash
BASE=/blue/thai/share/multimodel-ASPD/repo
PY="$BASE/.venv/bin/python"
ARCHIVE="$BASE/evaluations/minhdatle/toy_models"
RUN="$BASE/.codex_runtime/toy-mechanism-reproduction"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1

"$PY" -m pytest -q tests/test_toy_mechanism.py tests/test_toy_completion.py
"$PY" -m experiments.toy_mechanism_v1.run --archive "$ARCHIVE" --out "$RUN/discovery"
read -r PLAN_SHA _ < <(sha256sum "$RUN/discovery/plan.json")
"$PY" -m experiments.toy_mechanism_v1.run --archive "$ARCHIVE" \
  --out "$RUN/confirmation" --plan "$RUN/discovery/plan.json" --plan-sha "$PLAN_SHA"
```

The fresh follow-up excludes main discovery and confirmation identities
and recomputes no dictionary or model checkpoint. It starts from the
sealed physical sender groups and freezes one prefix proposal per model
before opening its new cases.

```bash
"$PY" -m experiments.toy_mechanism_v1.prefix --archive "$ARCHIVE" \
  --discovery "$RUN/discovery" --main "$RUN/confirmation" --out "$RUN/prefix"
```

The targeted D-key ablation and rescue was measured at
`7f20d1a86c5b471aec1eee7bfc933ce8fb5a72f2` with new held-out tuples.
Use the corresponding commands at that revision.

```bash
"$PY" -m experiments.toy_mechanism_v1.operand_mediation --archive "$ARCHIVE" \
  --discovery "$RUN/discovery" --main "$RUN/confirmation" --prefix "$RUN/prefix" \
  --out "$RUN/operand"
```

The remaining key-only specificity checks were measured at
`fade1071b2d088e3ba0de91edc1c69239d861f23`.

```bash
"$PY" -m experiments.toy_mechanism_v1.key_specificity --archive "$ARCHIVE" \
  --discovery "$RUN/discovery" --main "$RUN/confirmation" --prefix "$RUN/prefix" \
  --operand "$RUN/operand" --out "$RUN/specificity"
```

At the published report revision, trace incoming operand dependencies
for the supported transit groups, then export and verify the receipts.

```bash
"$PY" -m experiments.toy_mechanism_v1.parents --archive "$ARCHIVE" \
  --discovery "$RUN/discovery" --main "$RUN/confirmation" --prefix "$RUN/prefix" \
  --out "$RUN/transit_operand_parents.json"
"$PY" -m experiments.toy_mechanism_v1.publish --discovery "$RUN/discovery" \
  --confirmation "$RUN/confirmation" --prefix "$RUN/prefix" \
  --parents "$RUN/transit_operand_parents.json" --operand "$RUN/operand" \
  --specificity "$RUN/specificity" --out "$RUN/export" --dashboard "$RUN/carryMechanisms.json"
(cd experiments/toy_mechanism_v1/results && sha256sum -c SHA256SUMS)
```

The receipts contain the seed, code, protocol and split digests, exact
physical operator coordinates, gate support, donor reads, positional
finite-edge measurements and role decisions. Checkpoint and output
directory strings are installation-specific.
