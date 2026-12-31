# Reproduce the donor-guided M4 experiment

Use the execution commit in [the fit receipt](results/raw/fit_receipt.json)
with the same mounted archive, seed-2 checkpoint and seed-3003 weak model.
A later result checkout works if the frozen code and protocol are unchanged.
The tokenizer, source weights, weak weights, original factors, prior split
inputs and fitted adapters have individual digests.

```bash
project=/blue/thai/share/multimodel-ASPD/repo
py="$project/.venv/bin/python"
archive="$project/evaluations/minhdatle/toy_models"
weak=$(cat experiments/toy_transplant_v1/results/job-57613064/RUNTIME.txt)
run=$(mktemp -d /tmp/toy-donor-guided.XXXXXXXX)
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=4
"$py" -u -m experiments.toy_donor_guided_v1.fit --archive "$archive" \
  --weak-run "$weak" --out "$run/fit"
"$py" -u -m experiments.toy_donor_guided_v1.run --archive "$archive" \
  --weak-run "$weak" --fit "$run/fit" --out "$run/confirmation"
```

Add `--smoke` to both commands for a small technical check. Supply
fresh output directories. The full run uses six Torch CPU threads for
offline capture and fit, and four for efficacy inference. The only model
fit is ridge, orthogonal Procrustes and logistic regression for the
108 donor and control operator occurrences. Reference models run only
during offline gate and target capture. The causal omission and replay
stage is triggered by the paired interval rule in [the protocol](PROTOCOL.md).

The result checkout includes the independent verifier and exporter.

```bash
raw=experiments/toy_donor_guided_v1/results/raw
"$py" -m experiments.toy_donor_guided_v1.verify --raw "$raw" --archive "$archive" \
  --weak-run "$weak" --out "$run/verification.json"
(cd experiments/toy_donor_guided_v1/results && sha256sum -c --quiet SHA256SUMS)
export MPLCONFIGDIR="$run/mpl"
"$py" -m experiments.toy_donor_guided_v1.publish --fit "$run/fit" \
  --run "$run/confirmation" --archive "$archive" --weak-run "$weak" \
  --storage "$raw/storage_preflight.json" --out "$run/export" --dashboard "$run/dashboard.json"
```

`calibration_activations.npz` holds the paired native matrix inputs
and outputs by index in `fit_receipt.json`'s slot list. It includes the
coefficient, boolean gate and unit donor write vector for each term.
Their product reproduces the original gated rank-one write.
`adapters.pt` holds adapted read and write vectors, logistic gate
slopes and intercepts, and the per-matrix rotation and centering vectors.
The rotation is stored for row-vector activations. All reported
operator and token coordinates are zero-based.

`freeze.json` binds the discovery grids, separate scalar calibration
and selected variant and dose for each regime. Both regimes use the
same confirmation inputs. Matched tuples use the state order
`c0s8, c0s9, c0s10, c1s8, c1s9, c1s10`. Prediction arrays include all
six answer digits, full-vocabulary overflow logits, and slot-level
write norms. The dashboard section is **Donor-guided M4 transplantation**
on `/?toy-completion`.

The focused CPU suite passed 25 tests.

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES='' \
  "$py" -m pytest -q tests/test_toy_donor_guided.py tests/test_toy_recipient_adaptation.py \
  tests/test_toy_transplant_verification.py tests/test_toy_transplant.py \
  tests/test_toy_amplify.py tests/test_toy_cross_model.py tests/test_toy_split_carry.py
```

TypeScript checking, all 79 dashboard tests and the Vite build passed.
Chrome verified the controls and results at 1,440 and 480 px.
[Chrome receipt](results/CHROME_QA.json)
