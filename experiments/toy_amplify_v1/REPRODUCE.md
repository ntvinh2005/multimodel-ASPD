# Reproduce the native amplification study

The shared pathway evidence is pinned at `883801d2045201f2f0cc7c0afba35b96111515e2`.
The official native audit and intervention run used
`22bea1e8bfe1be85219297cd21c0df28e907edc1`. The seed-2 dictionary SHA-256 is
`44adc9830ea03cef1271f8af8929b08c9abeca213263769993b607a984ae9e73`.
The original source model hashes, arithmetic tokenizer, split code,
archived pathway receipts and excluded studies' input hashes are
verified or recorded in the official run.

The initial full-token CPU attempt at
`8493661e572ef4496f0322b4432bdf171f99be86` was interrupted after the native
discovery audit and before strength scoring. The completed revision
keeps the same inputs and original gate threshold. It computes support
at the two intervention anchors and verifies their bits against full-token
encoding on the first batch in both splits. The initial log and native
audit are retained with the results.

Run from an isolated worktree with the existing checkpoint and archived
nat_v1 models mounted.

```bash
git switch --detach 22bea1e8bfe1be85219297cd21c0df28e907edc1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1
PY=/blue/thai/share/multimodel-ASPD/repo/.venv/bin/python
ARCHIVE=/blue/thai/share/multimodel-ASPD/repo/evaluations/minhdatle/toy_models
RUN=$(mktemp -d /tmp/aspd-amplification.XXXXXXXX)
"$PY" -m experiments.toy_amplify_v1.run --archive "$ARCHIVE" --out "$RUN/official"
```

Return to the publication checkout to regenerate the tables and figure.

```bash
"$PY" -m experiments.toy_amplify_v1.publish --run "$RUN/official" \
  --out "$RUN/export" --dashboard "$RUN/toyAmplification.json"
(cd experiments/toy_amplify_v1/results && sha256sum -c --quiet SHA256SUMS)
```

The NPZ ledgers keep operand digits in least-significant-first order
and model predictions in query order from overflow to units. `truth`,
`prop` and `units` align with those predictions. The first mask tracks
targets of any live carried propagation and the second tracks propagation
initiated at the units digit. Each `energy_` field records the summed
squared matrix-output edit magnitude by input. All arrays use numeric
types and load with `allow_pickle=False`. The discovery NPZ filenames
hold each screened strength, and the confirmation NPZ filenames hold
only the frozen arms. [Protocol](PROTOCOL.md)

Open the served dashboard at `/?toy-completion` and find **Native arithmetic
amplification**. The checkout includes the production build. The model
and cohort selectors update the native audit, discovery dose curves and
held-out comparisons where interventions were evaluated.

The following Python suite passed 56 tests on the publication checkout.

```bash
"$PY" -m pytest -q tests/test_toy_amplify.py tests/test_toy_cross_model.py \
  tests/test_toy_m4_decisive.py tests/test_toy_m4_circuit.py \
  tests/test_toy_split_carry.py tests/test_toy_mechanism.py \
  tests/test_toy_completion.py
```

TypeScript checking, the Vite build and all 79 frontend tests passed
with Node 22.14.0. The application route check fetched the new
JavaScript and CSS through the production FastAPI router.
[Route receipt](results/dashboard_route.json) · [Result validation](results/validation.json)
