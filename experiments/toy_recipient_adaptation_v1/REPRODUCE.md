# Reproduce the seed-3003 recipient fit

Execute the experiment from commit `7624d595b66484c2477aa30bd12868e17c58e866`
or the result commit with unchanged `fit.py`, `run.py` and `PROTOCOL.md`.
The archive, ten-model seed-2 checkpoint and seed-3003 checkpoint
must be mounted. Their checksums and exact historical locations are in
[`fit_receipt.json`](results/raw/fit_receipt.json). The source checkpoints
and the dictionary are loaded locally without network access. The toy archive
contains its own arithmetic tokenizer and split function. Refer to the
receipt for the executable archive hashes.

```bash
project=/blue/thai/share/multimodel-ASPD/repo
py="$project/.venv/bin/python"
archive="$project/evaluations/minhdatle/toy_models"
weak=$(cat experiments/toy_transplant_v1/results/job-57613064/RUNTIME.txt)
run=$(mktemp -d /tmp/toy-recipient-adaptation.XXXXXXXX)
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
"$py" -u -m experiments.toy_recipient_adaptation_v1.fit \
  --archive "$archive" --weak-run "$weak" --out "$run/fit"
"$py" -u -m experiments.toy_recipient_adaptation_v1.run \
  --archive "$archive" --weak-run "$weak" --fit "$run/fit" --out "$run/official"
```

For a cheap execution check, add `--smoke` to both commands and use
different output directories. The official run uses six CPU threads for
fitting and four for evaluation. It uses 24 fixed batches of 128 sequences
with 768 continuous-code decoder steps and 2,400 binary-support rank-one
fitting steps. The source checkpoint, parent encoder, original decoders
and operators, and all transformer weights remain frozen.

The complete recipient decoder and rank-one factor bank is in
`results/raw/recipient_fit.pt`. The existing ASPD bias is a separate
matrix reconstruction intercept. It is included in replacement and FVU
but is outside any individual rank-one contribution. The static online
intervention evaluates only rank-one writes using the recipient's live
inputs. A weak-only forward is sufficient for every efficacy arm.
The matrix-output fit, continuous readout fit and rank-one interventions
use different support as specified in [the protocol](PROTOCOL.md).

To independently recheck the published measurements without forward
passes, use the result checkout:

```bash
raw=experiments/toy_recipient_adaptation_v1/results/raw
"$py" -m experiments.toy_recipient_adaptation_v1.verify \
  --raw "$raw" --archive "$archive" --out "$run/verification.json"
(cd experiments/toy_recipient_adaptation_v1/results && sha256sum -c --quiet SHA256SUMS)
```

Optional continuous activation FVU recomputation captures the original
ten-model code on the separate 256-item audit split. It is outside
the efficacy evaluation and does not affect intervention selection.

```bash
"$py" -m experiments.toy_recipient_adaptation_v1.activation_audit \
  --raw "$raw" --archive "$archive" --weak-run "$weak" --out "$run/activation_audit.json"
```

To regenerate the CSVs, PDF and dashboard data from a rerun, use a
fresh output directory and the saved storage preflight receipt. The
export calls the independent recount and continuous FVU audit before
writing the dashboard payload.

```bash
export MPLCONFIGDIR="$run/mpl"
"$py" -m experiments.toy_recipient_adaptation_v1.publish \
  --fit "$run/fit" --run "$run/official" --archive "$archive" --weak-run "$weak" \
  --storage "$raw/storage_preflight.json" --out "$run/export" --dashboard "$run/dashboard.json"
```

The six matched states in the raw NPZ files are ordered
`c0s8, c0s9, c0s10, c1s8, c1s9, c1s10`. All six exact digits, 13-way
overflow logits, and three arms' per-slot norm matrices are retained.
`freeze.json` seals the discovery grid, picked dose, scalar bias and
discovery files before confirmation. `result.json` contains the
full paired intervals, per-cohort accuracy, and extension decision.
`operators.csv` lists every tested rank-one occurrence using zero-based
physical layers and token indices.

Open **Recipient-specific ASPD operator adaptation** at
`/?toy-completion`. The cohort and comparator controls independently
switch the general and matched displays. The fit audit also allows
switching between offline reference gates and static sites.

The focused CPU suite passed 22 tests.

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES='' "$py" -m pytest -q \
  tests/test_toy_recipient_adaptation.py tests/test_toy_transplant_verification.py \
  tests/test_toy_transplant.py tests/test_toy_amplify.py tests/test_toy_cross_model.py \
  tests/test_toy_split_carry.py
```

TypeScript checking, all 79 dashboard tests and the Vite production build
passed. Headless Chrome verified the five arms, six matched states, selectors,
and discovery curve at 1,440 and 480 px.
[Chrome receipt](results/CHROME_QA.json)
