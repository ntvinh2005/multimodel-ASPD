# Reproduce the multi-position M4 study

Start the seed-3003 execution at commit
`47f5f4f38c9afe4f8b89ba57c3b935e100cd8c79`. It reuses the
artifact files from `797e3ba56ace64c77577e1e459bfbc8cdd942dcf`
and the mounted archive and weak models. The replication program is
frozen at commit `7ba126ad2e121ac49109e27090cd79a15115ab64`.
The final result checkout can reproduce both experiments when the
protocol and the tested default method are unchanged.

```bash
project=/blue/thai/share/multimodel-ASPD/repo
py="$project/.venv/bin/python"
archive="$project/evaluations/minhdatle/toy_models"
weak=$(cat experiments/toy_transplant_v1/results/job-57613064/RUNTIME.txt)
run=$(mktemp -d /tmp/toy-transplant-ceiling.XXXXXXXX)
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
"$py" -u -m experiments.toy_transplant_ceiling_v1.run \
  --archive "$archive" --weak-run "$weak" --out "$run/official" \
  > "$run/official.log" 2>&1
"$py" -u -m experiments.toy_transplant_ceiling_v1.replicate \
  --primary "$run/official" --archive "$archive" --weak-run "$weak" \
  --out "$run/replication" > "$run/replication.log" 2>&1
```

Add `--smoke` to the first command for a separate technical run at
small sample sizes. The second command has a hard check for the
substantial-gain criterion in the input result. Test its technical
path with `--smoke` against the official primary result, in a fresh
output directory.

The main run stores the locked test split, validation splits, paired
diagnostics, predictions for each development round, and a freeze
with the selection rule, candidate settings, checkpoint identity
and adapter digest. It includes fitted adapters, finite causal
measurements and six-digit predictions from each prefix protocol.
The replication uses a new shared test set and seed-specific
calibration fields. It reruns the archived baseline and refits the
specified interfaces using the same calibration corpus and settings.
The weak models' native weights are unchanged. For seed 3001
and 3002, the equal-rank recipient-only control uses native-output
principal directions and an input ridge read because those seeds
have no previous weak ASPD factor bank.

Export and independently verify both executions from the result
checkout.

```bash
results=experiments/toy_transplant_ceiling_v1/results
export MPLCONFIGDIR="$run/mpl"
"$py" -m experiments.toy_transplant_ceiling_v1.publish \
  --archive "$archive" --weak-run "$weak" --run "$run/official" \
  --replication "$run/replication" --replication-log "$run/replication.log" \
  --log "$run/official.log" --storage "$results/raw/storage.json" \
  --out "$run/export" --dashboard "$run/dashboard.json"
(cd "$results" && sha256sum -c --quiet SHA256SUMS)
```

The dashboard section is **Multi-position donor-guided improvement**
at `/?toy-completion`. The recipient and comparator selectors use
the independently verified estimates. The arithmetic cohorts,
fixed gate/strength choices, and the two prefix-fed evaluations
are reported separately.

The focused CPU suite passed 28 tests.

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES='' \
  "$py" -m pytest -q tests/test_toy_transplant_ceiling.py tests/test_toy_donor_guided.py \
  tests/test_toy_recipient_adaptation.py tests/test_toy_transplant_verification.py \
  tests/test_toy_transplant.py tests/test_toy_amplify.py tests/test_toy_cross_model.py \
  tests/test_toy_split_carry.py
```

TypeScript checking, all 79 dashboard tests and the production build
passed. Chrome verified the measured result, five development rounds,
six matched states, and recipient and comparator controls at 1,440 and
480 px.
[Chrome receipt](results/CHROME_QA.json)
