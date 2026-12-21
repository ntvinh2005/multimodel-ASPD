# Four-model Llama ASPD

This release studies physical parameter differences between one Llama-3.1-8B reference and three independently derived LoRA checkpoints. Start with the CPU example and read the resource estimates before using real weights.

## Installation and CPU example

```bash
git clone --branch release/llama-four-model-aspd-v1 https://github.com/ntvinh2005/multimodel-ASPD.git
cd multimodel-ASPD
uv sync --locked
source .venv/bin/activate
python -m aspd.multimodel.llama_four --help
python -m aspd.multimodel.llama_four estimate --config configs/llama_four_aspd/production_100m.json
OMP_NUM_THREADS=1 ASPD_RUN_GLOO=1 python -m pytest -q -s tests/test_llama_four_aspd_release.py tests/test_multimodel_llama_four_em.py
```

The following commands create a synthetic corpus and run five small CPU updates through the production entry point. The four owners communicate exclusively on the local host. Give the processes permission to open local sockets.

```bash
DEMO_DIR=$(mktemp -d)
CONFIG=configs/llama_four_aspd/tiny_cpu.json
python -m aspd.multimodel.llama_four example --output "$DEMO_DIR/raw.jsonl"
python -m aspd.multimodel.llama_four prepare --config "$CONFIG" --input "$DEMO_DIR/raw.jsonl" --output "$DEMO_DIR/corpus.sqlite"
OMP_NUM_THREADS=1 torchrun --standalone --nproc-per-node=4 -m aspd.multimodel.llama_four train --config "$CONFIG" --corpus "$DEMO_DIR/corpus.sqlite" --output "$DEMO_DIR/run" --execute --snapshot
python -m aspd.multimodel.llama_four summary --metrics "$DEMO_DIR/run/metrics-0.jsonl"
```

The run can be split at either stage boundary with `--max-updates`. Repeat the command with the same inputs and output directory to resume. See [checkpoint recovery](CHECKPOINTING.md).

## Real Llama experiment

1. Review the [resource estimates](RESOURCE_REQUIREMENTS.md) and [scientific limitations](SCIENTIFIC_LIMITATIONS.md).
2. Prepare the [immutable model snapshots](MODEL_SETUP.md) and [document corpus](DATA_PREPARATION.md).
3. Run the optional [window discovery](MODEL_SETUP.md#provisional-window) on a dedicated discovery set and freeze an exact common window before training.
4. On the mentor’s allocation, execute the [reduced NCCL preflight](TESTING.md#mentor-gpu-verification). Record real peak memory, throughput and recovery parity.
5. Use the [stage and production commands](TRAINING.md) after reviewing the preflight and scientific admission criteria.

[Mathematical formulation](MATHEMATICAL_FORMULATION.md) · [Math-to-code traceability](MATH_TO_CODE.md) · [Architecture](ARCHITECTURE.md) · [Release audit](RELEASE_AUDIT.md)
