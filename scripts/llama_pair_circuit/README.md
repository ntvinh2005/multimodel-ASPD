# Base–Finance measured circuits

This directory records the checkpoint analysis code used for the 100M Base–Finance pair. The [results summary](../../docs/multimodel/results/llama_base_finance_100m_circuit_update.md) identifies the checkpoint and inputs by hash. The two-owner Llama implementation is pinned by this branch's base commit. The scripts require the authorized local run directory, tokenizer, and immutable model snapshots. The source tree contains no probe text, model responses, or saved checkpoints from this analysis.

Run CPU regressions from the repository root with the project Python environment.

```sh
PYTHONPATH=. python -m pytest -q \
  scripts/llama_pair_circuit/test_component_circuit.py \
  scripts/llama_pair_circuit/test_wide_component_graph.py
```

`wide_component_graph.py` defines job 56845737. Its `--check` path reads the prior candidate receipt and constructs the measurement plan on CPU. The original wide measurement accepted the frozen 100M run root, pinned model snapshots, a 32-scenario packet and the content-token receipt produced by `component_circuit.py`.

```sh
PYTHONPATH=. python scripts/llama_pair_circuit/wide_component_graph.py \
  --run "$PAIR_RUN" --models "$MODEL_SNAPSHOTS" \
  --config configs/llama_four_aspd/experiment_f/base_finance_100m_continuation.json \
  --probes "$ANALYSIS/expanded_probes.json" \
  --previous "$ANALYSIS/component-content-56842331.json" \
  --output "$NEW_OUTPUT" --check
```

Actual measurement requires separately authorized GPU execution with `--execute --device cuda:0` in place of `--check`. The script rejects an existing output and mismatched checkpoint or predecessor evidence. `component_circuit_as_run_56841044.py` preserves the earlier full-prefix implementation for comparison.
