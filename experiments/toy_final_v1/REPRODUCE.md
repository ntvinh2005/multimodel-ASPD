# Reproduce the final toy study

## Evidence and exact inputs

Run the artifact integrity check from the repository root. This step does not require model weights.

```sh
sha256sum -c experiments/toy_final_v1/results/SHA256SUMS
```

The package includes both input sets, per-arm predictions, all 13 per-example overflow logits, paired derivatives and the decision. The prior setups provide the historical result files for the consolidated tables. [Manifest](results/SHA256SUMS) · [Frozen provenance](results/raw/freeze.json) · [Official CPU log](results/raw/official.log) · [Independent recount](results/verification.json)

- Historical inputs and nat_v1 checkpoint source are from the archived toy models at commit `c1ca51ed5a3bc3377ebcaabd15405e27762ca6d3` and the original seed-2 dictionary, whose SHA-256 is `44adc9830ea03cef1271f8af8929b08c9abeca213263769993b607a984ae9e73`.
- Seed 3003 comes from trajectory step 450, file `seed-3003/step-000450.pt` and packaged model `weak/model_13.pt` in the historical weak run. The native tensor signature is `5454af3a4a2b25f9698e8b7c4adfdf8e96102d954b4b7ec1fec69a29f2e2d633`.
- Accepted adapters and the later probe and dose dictionary are tracked under the ceiling and robust experiment result directories. All immutable hashes are in the final freeze. The official baseline for this round is `198a61c68f0a406e6066d62926f76ea99c4b2a37`, and the frozen executable revision is `af91e3ffb523e307b320357b52d139cf6d694e38`.
- The original archive uses a digit-level format without a downloaded tokenizer. The checked files include the original data and model code, the fixed task geometry and all prior split artifacts read by the study.
- The original donor and weak weights are archived project assets. Their earlier receipts identify them. This release contains no new checkpoints. [Audit and checkpoint pointers](../toy_completion_v1/SCIENTIFIC_REPORT.md) · [Weak pilot and provenance](../toy_transplant_v1/REPORT.md)

## Official replay on CPU

Use a separate checkout of the execution revision for the replay. Paths below are the verified server paths. Existing provenance checks use the recorded archive path strings.

```sh
project=/blue/thai/share/multimodel-ASPD/repo
archive="$project/evaluations/minhdatle/toy_models"
weak="$project/.codex_runtime/toy-transplant-launch.v7LgQ9Xm/run"
scratch=$(mktemp -d)
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export MKL_NUM_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
/usr/bin/time -p "$project/.venv/bin/python" -u -m experiments.toy_final_v1.run \
  --archive "$archive" --weak-run "$weak" --out "$scratch/replay" \
  > "$scratch/official.log" 2>&1
```

The original full run took 35.81 seconds of wall time on CPU. Unit tests and the 132-input smoke run preceded the official seal. Both standard splits reached their full scope at the prespecified sampler cap. The primary acceptance rule uses a paired interval on exact carry versus the accepted policy. The no-carry rule uses the lower bound versus native, with a −1 pp tolerance. One-step and mixed gains are positive paired lower bounds versus the accepted policy. The matched estimator resamples complete six-state tuples stratified by orientation. [Protocol](PROTOCOL.md) · [Result and check booleans](results/raw/result.json)

## Recount and regenerate tables, PDF figures and dashboard

With the consolidation revision checked out, the publisher reruns the independent verifier, copies the archival raw artifacts, exports tables and regenerates the dashboard data. Use a temporary output copy of the repository for replay-generated exports if you need to preserve the original wall-time log and checksums.

```sh
mkdir -p "$scratch/matplotlib"
export MPLCONFIGDIR="$scratch/matplotlib"
"$project/.venv/bin/python" -m experiments.toy_final_v1.publish \
  --raw "$scratch/replay" --archive "$archive" --weak "$weak" \
  --log "$scratch/official.log" \
  --storage experiments/toy_final_v1/results/raw/storage.json
```

The three figures are vector PDFs with embedded fonts. The first shows the final cohorts and factorial results. The second shows pathway coverage counts and paired effects from each historical holdout. The third shows model-specific physical component groups and the adapted downstream dependency. Full rank-one identities and finite edge estimates accompany the diagrams. [Figures](results/figures/) · [Operators](results/physical_operators.csv) · [Edges](results/physical_edges.csv)

```sh
"$project/.venv/bin/python" -m pytest -q tests/test_toy_final.py \
  tests/test_toy_transplant_robust.py tests/test_toy_transplant_ceiling.py \
  tests/test_toy_donor_guided.py tests/test_toy_recipient_adaptation.py \
  tests/test_toy_transplant_verification.py tests/test_toy_transplant.py \
  tests/test_toy_amplify.py tests/test_toy_cross_model.py tests/test_toy_split_carry.py

cd multimodel_dashboard
npm ci
npx tsc -b --pretty false
npx vitest run
npm run build
node ../experiments/toy_final_v1/chrome_qa.mjs dist "$scratch/browser.json"
```

The dashboard route is `/?toy-completion`. The browser check exercises the final results, comparator and coverage table in desktop and mobile layouts. Historical reports and interactive views remain accessible.

Release validation observed 34 targeted Python tests passing in 10.45 seconds, TypeScript checking successfully, and all 79 frontend tests passing. The production Vite build succeeded and emitted the existing large-chunk warning. Chrome passed at 1,440 px and 480 px. [Browser receipt](results/browser.json)
