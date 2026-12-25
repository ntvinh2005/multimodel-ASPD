# Base–Finance measured circuit Workbench

Open **Measured circuits → Multi-hop** for the paired Base and Risky Finance graph. The **Top K parents** and **Min |E| (τ)** controls filter the saved measurements. The **Hops** setting follows existing directed links through intermediate components. **Exact-tested links** can display measured finite ablations outside the current Taylor ranking. Both panels use the same positions and scroll together. Node spacing in Multi-hop is 72 px vertically and 192 px between columns. The two graph scopes distinguish same-anchor links and links from earlier user-content tokens.

[Latest result and counterexamples](../../docs/multimodel/results/llama_base_finance_100m_circuit_update.md)

## Build from authorized local data

Use Node 22 and Python 3.11 or newer. Install the existing dashboard lockfile and make the five private exports available from the verified Workbench. These files contain measurements, prompts, or historical responses and are excluded from Git. An existing authorized export can be used directly.

```sh
cd multimodel_dashboard
npm ci
cd finance_em_workbench
cp "$WORKBENCH_EXPORTS"/{dataset,paired_metrics,delta_metrics,measured_prompts,component_trials}.json .
node ../node_modules/typescript/bin/tsc --noEmit
node ../node_modules/vite/bin/vite.js build --base ./ --outDir bundle
python3 inline.py
```

The bundle is `finance-em-operator-delta.html`. TypeScript and Vite require the complete matching export. To check **Multi-hop** and the independent owner Top 20 with an installed Chromium, set `CHROME_BIN` if the executable has a different name.

```sh
python3 verify_multihop_browser.py
python3 verify_merged_circuits.py
```

For an existing authorized CPU web session, use `serve_ondemand.py --help`. Publish on the same filesystem with `python3 inline.py` for atomic reload and verify the live HTML with `python3 verify_ondemand.py JOB_ID --html finance-em-operator-delta.html --link`. Session receipts and private routes stay local.

## Rebuild the exports

These commands use original local artifacts, the exact two-owner run and matching tokenizer. The Python environment needs the project dependencies for the tensor comparison and tokenizer. Set `ASPD_REPO` to the checkout root and set the remaining variables to existing locations.

```sh
export PYTHONPATH="$ASPD_REPO"
cd "$ASPD_REPO/multimodel_dashboard/finance_em_workbench"
python3 export_data.py --analysis "$ANALYSIS" --pair-run "$PAIR_RUN" --screen "$HISTORICAL_SCREEN"
python3 measure_pair.py --pair-run "$PAIR_RUN"
python3 import_measured.py --analysis "$ANALYSIS" --tokenizer "$BASE_SNAPSHOT"
python3 import_circuit_trials.py --analysis "$ANALYSIS" --content-job 56842331 --wide-job 56845737
```

`ANALYSIS` holds the original scan, derivative, probe and job JSON receipts. `PAIR_RUN` holds the 100M run manifest and its verified model-only snapshot. `HISTORICAL_SCREEN` holds the authorized job 56200287 batches. The exporters verify identity and keep the snapshot local. Source for experimental measurements is under [scripts/llama_pair_circuit](../../scripts/llama_pair_circuit/README.md).
