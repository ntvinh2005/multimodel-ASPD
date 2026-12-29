# Reproduce the M4 circuit measurements

Use the archived nat_v1 tokenizer, model files, dataset functions and
existing seed-2 checkpoint verified in the original phase-0 and seed-2
receipts. All runs use two CPU threads and PyTorch 2.8.0+cu128. No source
model or dictionary was retrained.

- Base components and previous failures are pinned at `4d131b787cd069d8dc02e39d81ef4402f8cc5d89`.
- The digit-3 generator was measured at `a3c1bb57db79ea73db4eeb47191a24996094f8dc`.
- The local and exhaustive aggregation tests were measured at `a7c846602507fb6cbc0b2df25c1c138e61d1395b`.
- The local and precedence follow-ups were measured at `29d543cba808ddf26b2a010245d8da67d6299aff`.

The seed-2 checkpoint hash is
`44adc9830ea03cef1271f8af8929b08c9abeca213263769993b607a984ae9e73`.
`load_setup` reads its path from the original
[seed-2 completion receipt](../toy_distributed_v1/results/replication_complete/completion.json).
It verifies source model hashes against the [phase-0 audit](../toy_completion_v1/results/phase0/audit.json).
All matched inputs, selected plans, exact predictions, finite coefficient
effects and paired controls are archived under [results](results).

From a separate worktree with the existing archive mounted, run the
following. Keep `RUN`, the Python interpreter and the existing archive
outside the worktree being switched.

```bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1
PY=/blue/thai/share/multimodel-ASPD/repo/.venv/bin/python
ARCHIVE=/blue/thai/share/multimodel-ASPD/repo/evaluations/minhdatle/toy_models
RUN=$(mktemp -d /tmp/aspd-m4-circuit.XXXXXXXX)

git switch --detach a3c1bb57db79ea73db4eeb47191a24996094f8dc
"$PY" -m experiments.toy_m4_circuit_v1.digit3 --archive "$ARCHIVE" --out "$RUN/digit3"

git switch --detach a7c846602507fb6cbc0b2df25c1c138e61d1395b
"$PY" -m experiments.toy_m4_circuit_v1.local_deps --archive "$ARCHIVE" \
  --digit3 "$RUN/digit3" --out "$RUN/local"
"$PY" -m experiments.toy_m4_circuit_v1.aggregate --archive "$ARCHIVE" \
  --digit3 "$RUN/digit3" --locals "$RUN/local" --out "$RUN/global"

git switch --detach 29d543cba808ddf26b2a010245d8da67d6299aff
"$PY" -m experiments.toy_m4_circuit_v1.residual --archive "$ARCHIVE" \
  --digit3 "$RUN/digit3" --local "$RUN/local" --global "$RUN/global" --out "$RUN/residual"
"$PY" -m experiments.toy_m4_circuit_v1.precedence --archive "$ARCHIVE" \
  --digit3 "$RUN/digit3" --local "$RUN/local" --global "$RUN/global" \
  --local-residual "$RUN/residual" --out "$RUN/precedence"
```

Return to the publication checkout to regenerate the figure, CSVs and
dashboard payload from the raw runs.

```bash
"$PY" -m experiments.toy_m4_circuit_v1.publish \
  --digit3 "$RUN/digit3" --local "$RUN/local" --global "$RUN/global" \
  --residual "$RUN/residual" --precedence "$RUN/precedence" \
  --dashboard "$RUN/m4Circuit.json" --out "$RUN/export"
```

The logical comparison uses 2 × 3⁴ cells and 16 confirmation tuples
per cell. Its keys are in increasing arithmetic digit order.
The first column of each raw prediction array is the digit-one vs
digit-zero logit margin. The second is the argmax over ten digits.
The third is the digit-one margin against the strongest other digit.
The CSV exports preserve zero-based layer and token coordinates.

Protocol details appear in [PROTOCOL.md](PROTOCOL.md), [GLOBAL.md](GLOBAL.md)
and [RESIDUAL.md](RESIDUAL.md). The artifact checksums can be verified
with `(cd experiments/toy_m4_circuit_v1/results && sha256sum -c --quiet SHA256SUMS)`.
