# Reproduce the M4 seed-2 carry experiments

Run from the project root in a dedicated worktree with the same archived
nat_v1 code and source-model directory. The original toy archive is
`docs/toy-models-archive` at `c1ca51ed5a3bc3377ebcaabd15405e27762ca6d3`.
The model checkpoints on the project server are verified against the
[phase-0 audit](../toy_completion_v1/results/phase0/audit.json).
The seed-2 ASPD checkpoint path is read from
[completion.json](../toy_distributed_v1/results/replication_complete/completion.json).
The checkpoint's SHA-256 is
`44adc9830ea03cef1271f8af8929b08c9abeca213263769993b607a984ae9e73`.
The loader refuses a different checkpoint or source file. The archived
tokenizer, arithmetic dataset and split functions come from the
recorded `data.py`, using the original 13-token vocabulary.
Every run manifest lists the immutable input and implementation hashes.

| Stage | Executed Git revision | Tuples |
|---|---|---:|
| Original selection | `06c22593d3dccc3d49749dc01fc6721aec6381dd` | 128 discovery |
| Recovered local tests | `e296510b47967a1c152ce47de0d41c814cd22d2b` | 256 confirmation |
| Primary simultaneous edits | `e296510b47967a1c152ce47de0d41c814cd22d2b` | 336 confirmation |
| Query and precedence follow-up | `c89db2b1bcb5b05011f54ad3fc1a384114d40b04` | 240 confirmation |
| Bounded digit-3 extension | `eb651f308ec56fefe24f1424beb7eccff4a58962` | 32 reused discovery, zero new confirmation |

The first confirmation attempt stopped during sampling before evaluating
any model outputs. Its log and the recovery procedure are preserved.
The selected operators were frozen before the retry.
[Log](results/logs/initial.log) · [Sampler recovery](SAMPLER_RECOVERY.md)

In the commands below `RUN` is a new artifact directory. Keep both
`RUN` and `PY` outside the checkout being switched. Set `ARCHIVE` to the
existing archive directory. The experiments ran with PyTorch 2.8.0+cu128
using two CPU threads. The archive and seed checkpoint are loaded locally.

```bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1
PY=/blue/thai/share/multimodel-ASPD/repo/.venv/bin/python
ARCHIVE=/blue/thai/share/multimodel-ASPD/repo/evaluations/minhdatle/toy_models
RUN=$(mktemp -d /tmp/aspd-m4-carry.XXXXXXXX)

git switch --detach 06c22593d3dccc3d49749dc01fc6721aec6381dd
"$PY" -m experiments.toy_split_carry_v1.run --archive "$ARCHIVE" --out "$RUN/discovery"
read -r PLAN_SHA _ < <(sha256sum "$RUN/discovery/plan.json")

git switch --detach e296510b47967a1c152ce47de0d41c814cd22d2b
"$PY" -m experiments.toy_split_carry_v1.run --archive "$ARCHIVE" \
  --discovery "$RUN/discovery" --plan-sha "$PLAN_SHA" --joined-sampler --out "$RUN/local"
"$PY" -m experiments.toy_split_carry_v1.run --archive "$ARCHIVE" \
  --discovery "$RUN/discovery" --plan-sha "$PLAN_SHA" --local "$RUN/local" \
  --global --out "$RUN/global"

git switch --detach c89db2b1bcb5b05011f54ad3fc1a384114d40b04
"$PY" -m experiments.toy_split_carry_v1.readout --archive "$ARCHIVE" \
  --discovery "$RUN/discovery" --local "$RUN/local" --global "$RUN/global" --out "$RUN/readout"

git switch --detach eb651f308ec56fefe24f1424beb7eccff4a58962
"$PY" -m experiments.toy_split_carry_v1.digit3 --archive "$ARCHIVE" \
  --discovery "$RUN/discovery" --local "$RUN/local" --global "$RUN/global" \
  --readout "$RUN/readout" --out "$RUN/digit3"
```

Return to the publication checkout containing this file to export. The
export checks the seed and per-case artifact hashes before generating
the tables and PDFs. Log files and the verification receipt belong to
the archived runs.

```bash
"$PY" -m experiments.toy_split_carry_v1.publish \
  --discovery "$RUN/discovery" --local "$RUN/local" --global "$RUN/global" \
  --readout "$RUN/readout" --digit3 "$RUN/digit3" \
  --out "$RUN/export" --dashboard "$RUN/splitCarry.json"
"$PY" -m pytest -q tests/test_toy_split_carry.py tests/test_toy_mechanism.py tests/test_toy_completion.py
(cd experiments/toy_split_carry_v1/results && sha256sum -c --quiet SHA256SUMS)
```

Coordinates in JSON and CSV use zero-based layers and tokens. Labels in
the report and dashboard use one-based layers. Group IDs refer to
physical native-read operators with frozen clean recipient support.
Exact counts and paired uncertainty are in the raw JSONs. Intervals
use the original stratified paired bootstrap.
