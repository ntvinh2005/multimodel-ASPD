# Four-model Llama ASPD

This release studies physical parameter differences between one Llama-3.1-8B reference and three independently derived LoRA checkpoints. Start with the CPU example and read the resource estimates before using real weights.

## Installation and CPU example

```bash
git clone --branch handoff/experiment-f-llama-four-aspd https://github.com/ntvinh2005/multimodel-ASPD.git
cd multimodel-ASPD
uv sync --locked
source .venv/bin/activate
python -m aspd.multimodel.llama_four --help
python -m aspd.multimodel.llama_four estimate --config configs/llama_four_aspd/experiment_f/main100m.json
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 GLOO_SOCKET_IFNAME=lo ASPD_RUN_GLOO=1 python -m pytest -q -s tests/test_llama_four_*.py tests/test_multimodel_llama_four_em.py
```

The following commands create a synthetic corpus and run the small CPU configuration through the production entry point. The four owners communicate exclusively on the local host. Give the processes permission to open local sockets.

```bash
DEMO_DIR=$(mktemp -d)
CONFIG=configs/llama_four_aspd/tiny_cpu.json
python -m aspd.multimodel.llama_four example --output "$DEMO_DIR/raw.jsonl"
python -m aspd.multimodel.llama_four prepare --config "$CONFIG" --input "$DEMO_DIR/raw.jsonl" --output "$DEMO_DIR/corpus.sqlite"
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 GLOO_SOCKET_IFNAME=lo torchrun --standalone --nproc-per-node=4 -m aspd.multimodel.llama_four train --config "$CONFIG" --corpus "$DEMO_DIR/corpus.sqlite" --output "$DEMO_DIR/run" --execute --snapshot
python -m aspd.multimodel.llama_four summary --run-dir "$DEMO_DIR/run"
```

The run can be split at either stage boundary with `--max-updates`. Repeat the command with the same inputs and output directory to resume. See [checkpoint recovery](CHECKPOINTING.md).

## Real Llama experiment

Start with the [Experiment F mentor handoff](../multimodel/experiment_f_llama_four_main100m/MENTOR_HANDOFF.md).

1. Review the [resource estimates](RESOURCE_REQUIREMENTS.md) and [scientific limitations](SCIENTIFIC_LIMITATIONS.md).
2. Prepare the [four immutable model snapshots](MODEL_SETUP.md) and [schema-3 corpus](DATA_PREPARATION.md). Run the storage and corpus checks against a fresh output directory.
3. Use the [window protocol](MODEL_SETUP.md#provisional-window) to decide the window before confirmatory training.
4. On the mentor’s allocation, execute the [reduced NCCL preflight](TESTING.md#mentor-gpu-verification). Record real peak memory, throughput and recovery parity.
5. Use the [stage and production commands](TRAINING.md) after reviewing the preflight and scientific admission criteria.

[Mathematical formulation](MATHEMATICAL_FORMULATION.md) · [Math-to-code traceability](MATH_TO_CODE.md) · [Architecture](ARCHITECTURE.md) · [Release audit](RELEASE_AUDIT.md)

## Mentor execution checklist

- Use [model setup](MODEL_SETUP.md) for exact revisions, native verification and bidirectional layer localization.
- Use [data preparation](DATA_PREPARATION.md) to supply parent grouping and a verified corpus.
- Within a four-GPU allocation, follow [testing](TESTING.md) for the reduced preflight and exact resume check. The combined reduced run needs approximately 266.09 GB of additional headroom before existing datasets and weights.
- After review, follow the [training commands](TRAINING.md) for Stage A, direct transition to bounded Stage B, recovery and fixed held-out evaluation. The default Stage B target owner needs approximately 114.58 GB of persistent device tensors before transient buffers. The recommended B200 topology remains unverified on GPU.
