# Reproduce the frozen causal verification

The official CPU confirmation executed `2a9bda1ccbbc4081b7c4e5c85417f72efb576797`.
Its reference is `54d89465a72f65ab61b87bc3da0e0035022696a5`, including
the sealed M4 operator bundle and freeze for seed 3003. Use an isolated
checkout of the executed revision with the same mounted toy-model archive
and weak checkpoint.

```bash
project=/blue/thai/share/multimodel-ASPD/repo
py="$project/.venv/bin/python"
archive="$project/evaluations/minhdatle/toy_models"
weak=$(cat experiments/toy_transplant_v1/results/job-57613064/RUNTIME.txt)
temp=$(mktemp -d /tmp/toy-transplant-verification.XXXXXXXX)
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=''
"$py" -m experiments.toy_transplant_verification_v1.run --archive "$archive" \
  --weak-run "$weak" --out "$temp/official"
```

The first invocation at `dcf8892fecc3729d051ac79e1b9b902b85743e52` froze
the scalar and its 768 calibration rows. Its matched sampler stopped at
115 + 106 eligible tuples because it also required unscored auxiliary
sham inputs. It did not score any confirmation inputs. The official
invocation disabled that auxiliary filter while preserving the exact
six core cells and reused the original calibration verbatim. Its
recovery flag was `--calibration-from <first-run-directory>`. The
published raw package includes the original freeze and failure log.
The command above can regenerate the same calibration and holdout
using the corrected sampler.

Use the publication checkout to independently recount and export the data.

```bash
"$py" -m experiments.toy_transplant_verification_v1.verify \
  "$temp/official" "$archive" "$temp/verification.json"
"$py" -m experiments.toy_transplant_verification_v1.publish \
  "$temp/official" "$temp/export" "$temp/dashboard.json"
(cd experiments/toy_transplant_verification_v1/results && sha256sum -c --quiet SHA256SUMS)
```

`frozen.json` seals the scalar diagnostic bias, λ, checkpoint lineage,
operator IDs, history digests and calibration arrays before holdout
construction. The matched input NPZ stores 512 tuples in the order
`c0s8, c0s9, c0s10, c1s8, c1s9, c1s10`. It stores complete operands,
tokens, truth, source edit orientation and transit edit modes. The
confirmation sampler omits unscored auxiliary shams. The general input NPZ stores
the original seven equally sampled cohorts. Each prediction NPZ contains
all six predicted digits, the full 13-way overflow logits, all six
receiver coefficients and the original slot norms. Physical component
and slot order appear in the freeze. There is no learned mapping or
treatment selection in this run.

Open **Causal verification of the M4 transplant** at `/?toy-completion`.
The comparison selector switches between native, norm-matched random,
scalar bias and omissions of each injected group. The original
transplantation and amplification sections remain available.

The focused CPU suite passed 19 tests with the following command.

```bash
"$py" -m pytest -q tests/test_toy_transplant_verification.py tests/test_toy_transplant.py \
  tests/test_toy_amplify.py tests/test_toy_cross_model.py tests/test_toy_split_carry.py
```

TypeScript checking, all 79 dashboard tests and the production build
passed. Chrome checked the comparison selector, matched state table,
physical group details and correction counts at 1,440 and 480 px.
[Dashboard receipt](results/CHROME_QA.json)
