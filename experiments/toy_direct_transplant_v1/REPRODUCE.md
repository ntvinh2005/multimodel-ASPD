# Reproduce original nat_v1 direct transplantation

The official CPU entry point was sealed at
`317d61c190ea64ef16223390efd4d7976fff76dc`. It reads the original seed-2
checkpoint unmodified and the weak-weight directory from job 57613064.
Use an isolated checkout of that revision. The acknowledged archive
and checkpoint paths are recorded in the execution receipt.

```bash
project=/blue/thai/share/multimodel-ASPD/repo
py="$project/.venv/bin/python"
archive="$project/evaluations/minhdatle/toy_models"
weak=$(cat experiments/toy_transplant_v1/results/job-57613064/RUNTIME.txt)
work=$(mktemp -d /tmp/toy-original-direct.XXXXXXXX)
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=''
"$py" -m experiments.toy_direct_transplant_v1.run --archive "$archive" \
  --weak-run "$weak" --out "$work/run"
```

Return to the publication checkout for independent recounting and export.

```bash
"$py" -m experiments.toy_direct_transplant_v1.verify "$work/run" "$archive" "$work/verification.json"
"$py" -m experiments.toy_direct_transplant_v1.publish "$work/run" "$work/site" "$work/dashboard.json"
(cd experiments/toy_direct_transplant_v1/results && sha256sum -c --quiet SHA256SUMS)
```

The NPZ files use numeric arrays and load with `allow_pickle=False`.
Operands are indexed least-significant digit first. Answers are indexed
from overflow to units. The corpus records the carry-dependent and
propagation masks, exact token IDs and group indices. Each saved
per-slot norm column follows the archived physical-slot order in its
scope. `frozen.json` records all discovery choices and the hash of the
exact operator tensor bundle before held-out inputs were constructed.
The two scopes use static support at their listed matrix/token locations.
The dashboard route is `/?toy-completion`, under **Direct transplantation
from original nat_v1**.

The focused test command passed 12 tests.

```bash
"$py" -m pytest -q tests/test_toy_transplant.py tests/test_toy_amplify.py tests/test_toy_cross_model.py
```

The dashboard passed TypeScript checking, all 79 frontend tests and the
production build with Node 22.14.0. The Chrome receipt covers the built
query route, recipient and scope selectors, the conditional carry cohort,
chart and comparison table at desktop and mobile widths.
[Dashboard receipt](results/CHROME_QA.json)
