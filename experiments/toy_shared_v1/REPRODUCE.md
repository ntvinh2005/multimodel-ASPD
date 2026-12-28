# Reproduce the conditional carry study

The measurement code ran at `7c8a784d9e674526bbcc48b9921253f5e76e80f5`
on CPU with PyTorch 2.8. The antecedent study is
`e1547927fd93e1126040ea6c7fc692985b88f0cc`. Use the retained archive of source
models and the distributed-study artifact directory at the locations below.
The discovery and confirmation manifests identify all ten source model hashes,
the tokenizer and input generator hash, each dictionary checkpoint path and
hash, and the hashes of its archived path plan and candidate associations.

```bash
BASE=/blue/thai/share/multimodel-ASPD/repo
PY="$BASE/.venv/bin/python"
ARCHIVE="$BASE/evaluations/minhdatle/toy_models"
DISTRIBUTED="$BASE/.codex_runtime/toy-distributed-artifacts"
RUN="$BASE/.codex_runtime/toy-shared-reproduction"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1
args=(--archive "$ARCHIVE" --artifacts "$DISTRIBUTED"
      --prior-results experiments/toy_completion_v1/results
      --distributed-results experiments/toy_distributed_v1/results)
"$PY" -m pytest -q tests/test_toy_completion.py
"$PY" -m experiments.toy_shared_v1.run "${args[@]}" --out "$RUN/discovery"
read -r PLAN_SHA _ < <(sha256sum "$RUN/discovery/plan.json")
"$PY" -m experiments.toy_shared_v1.run "${args[@]}" \
  --out "$RUN/confirmation" --plan "$RUN/discovery/plan.json" --plan-sha "$PLAN_SHA"
```

Run from the repository root at the measured commit. Use new output directories.
Discovery inputs and proposals are written before the confirmation process starts.
The runner requires the plan's exact digest and rechecks checkpoint and protocol
provenance. It uses the original deterministic arithmetic split. Numeric timing
and absolute path receipts can differ across installations.

The receiver-extension measurement ran at
`66ab92f51acf69efbca6c845097ca4342f78b942`. From a checkout at that revision,
use the first run's receipts to select the archived extension and exclude
previous cases.

```bash
"$PY" -m experiments.toy_shared_v1.followup --archive "$ARCHIVE" \
  --artifacts "$DISTRIBUTED" --discovery "$RUN/discovery" \
  --initial "$RUN/confirmation" --out "$RUN/followup"
```

At a revision containing the published exporter, run from the repository root.

```bash
"$PY" -m experiments.toy_shared_v1.export \
  --discovery "$RUN/discovery" --confirmation "$RUN/confirmation" \
  --followup "$RUN/followup" --out "$RUN/export" --dashboard "$RUN/sharedCarry.json"
(cd experiments/toy_shared_v1/results && sha256sum -c SHA256SUMS)
```

## Artifact layout

- `discovery/plan.json.gz` includes every bounded sender and receiver proposal,
  discovery scores, selected groups and ranked contextual edges.
- `discovery/inputs.json.gz` and `confirmation/inputs.json.gz` hold balanced
  factorial tuples and canonical sample identities.
- `confirmation/result.json.gz` contains all 36 model–seed–context results,
  the locked plan, per-arm contrasts and causal controls.
- The other `confirmation/*.json.gz` files contain individual intervention
  outcomes, learned control operator IDs and finite edge measurements.
- `followup/` contains the fresh inputs, sealed plan, result and raw cases
  for the receiver-extension and M6 comparator.
- `effects.csv` gives the mean and nominal 95% interval for every recorded
  effect or paired contrast. `summary.json` contains the dashboard view.
- `circuit_diagrams.pdf` shows the sender and receiver groups for every
  model–seed pair. The labels use one-based layer numbers. Raw paths use
  zero-based layers and component indices.
- `run.log` records the discovery and confirmation progress. The first
  confirmation process ended after generating inputs. Confirmation was restarted
  with the same sealed plan and input bytes.
