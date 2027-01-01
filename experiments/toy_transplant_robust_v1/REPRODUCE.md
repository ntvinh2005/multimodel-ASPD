# Reproduce the seed-3003 context policy experiment

The official execution used `f73e0d8df7752e9cd277b826ad9c601e3920e47e`.
The referenced frozen receiver/relay artifacts are from
`36837e3be7282db7134791f19226451592bbd5df`. Both are reachable from
the result commit. Use the published result checkout for the verifier
and presentation tools, or the executed revision for an exact source
identity during fitting and measurement.

```bash
project=/blue/thai/share/multimodel-ASPD/repo
py="$project/.venv/bin/python"
archive="$project/evaluations/minhdatle/toy_models"
weak=$(cat experiments/toy_transplant_v1/results/job-57613064/RUNTIME.txt)
trial=$(mktemp -d /tmp/toy-transplant-robust.XXXXXXXX)
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
"$py" -u -m experiments.toy_transplant_robust_v1.run \
  --archive "$archive" --weak-run "$weak" --out "$trial/full" \
  > "$trial/full.log" 2>&1
```

Add `--smoke` and use a separate output directory to test the
execution path with small fixtures. The full experiment uses
CPU inference and small linear predictors. The original weak
transformer, M4 directions and matched control directions come
from the recorded prior bank. `freeze.json` binds the operator
artifact, the development choice, calibration model and test
seal. The guard in the runner permits seed 3001 or 3002
replications only after a successful official seed-3003 result.

The original sampler attempt at commit `3105286` exhausted its
default proposal budget at 154 and 170 matched tuples in the two
edit orientations. Its log is preserved. Model scoring had not
started. The official execution uses the revised proposal cap
and full legal source edit range, with the same confirmation
bucket, disjoint identities, conditions and matching geometry.

Use the result checkout to run the exporter and verify all
outcomes independently.

```bash
study=experiments/toy_transplant_robust_v1/results
export MPLCONFIGDIR="$trial/mpl"
"$py" -m experiments.toy_transplant_robust_v1.publish \
  --archive "$archive" --weak-run "$weak" --run "$trial/full" \
  --log "$trial/full.log" --storage "$study/raw/storage.json" \
  --out "$trial/export" --dashboard "$trial/dashboard.json"
(cd "$study" && sha256sum -c --quiet SHA256SUMS)
```

The six matched states use the order
`c0s8, c0s9, c0s10, c1s8, c1s9, c1s10`. The NPZ files
contain all six answer predictions, overflow logits and
estimated gate features. `policy_model.pt` contains the new
recipient-only probe coefficients and calibrated scale
tables. `action_responses.npz` stores paired local action
responses, including the inputs used to estimate the recombined
diagnostic oracle. Neither oracle appears in the locked
confirmation arms. The raw result stores both nominal and
realized intervention budgets as well as the finite causal
measurements.

The dashboard section is **Robust transplant context policies**
at `/?toy-completion`. The comparator controls operate on the
same locked cases. The digit diagnostic uses development data
and is labeled separately.

The focused CPU suite passed 32 tests.

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES='' \
  "$py" -m pytest -q tests/test_toy_transplant_robust.py tests/test_toy_transplant_ceiling.py \
  tests/test_toy_donor_guided.py tests/test_toy_recipient_adaptation.py \
  tests/test_toy_transplant_verification.py tests/test_toy_transplant.py \
  tests/test_toy_amplify.py tests/test_toy_cross_model.py tests/test_toy_split_carry.py
```

TypeScript checking, all 79 dashboard tests and the production build
passed. Chrome verified the tested candidate, matched truth table,
eight cohort rows and selectors at 1,440 and 480 px.
[Chrome receipt](results/CHROME_QA.json)
