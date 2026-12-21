# Training and evaluation

Use Linux with Python 3.13 and the repository lock file. The pinned runtime is PyTorch 2.8.0 and Transformers 4.57.6. Validate the host Nvidia driver against the installed PyTorch CUDA build before using real weights. Use a four-GPU single-node allocation with peer access. Launch templates do not acquire an allocation. See [resource estimates](RESOURCE_REQUIREMENTS.md).

```bash
export CONFIG=configs/llama_four_aspd/production_100m.json
export MODEL_ROOT=/path/to/pinned-snapshots
export CORPUS=/path/to/prepared.sqlite
export RUN_DIR=/path/to/new/run

# Train Stage A and leave its verified end checkpoint.
scripts/llama_four_aspd/launch.sh train --config "$CONFIG" --model-root "$MODEL_ROOT" --corpus "$CORPUS" --output "$RUN_DIR" --stage-a-only --execute
# Freeze the interface and write the separate Delta calibration receipt.
scripts/llama_four_aspd/launch.sh calibrate --config "$CONFIG" --model-root "$MODEL_ROOT" --corpus "$CORPUS" --output "$RUN_DIR" --execute
# Resume and cap the first sparse training interval.
scripts/llama_four_aspd/launch.sh train --config "$CONFIG" --model-root "$MODEL_ROOT" --corpus "$CORPUS" --output "$RUN_DIR" --max-updates 1221 --execute
# Continue the same scientific contract and write a final evaluation snapshot.
scripts/llama_four_aspd/launch.sh train --config "$CONFIG" --model-root "$MODEL_ROOT" --corpus "$CORPUS" --output "$RUN_DIR" --execute --snapshot
# Evaluate the latest verified recovery checkpoint with fixed validation pools.
scripts/llama_four_aspd/launch.sh evaluate --config "$CONFIG" --model-root "$MODEL_ROOT" --corpus "$CORPUS" --output "$RUN_DIR" --execute
python -m aspd.multimodel.llama_four summary --metrics "$RUN_DIR/metrics-0.jsonl"
```

The local launch wrapper runs torchrun inside an existing environment. The generic Slurm and optional HiPerGator templates show how a mentor can request four GPUs once resource eligibility is verified. Instructions for preflight and corpus qualification take precedence over example walltimes. See [Slurm starter](../../scripts/llama_four_aspd/generic.sbatch) and [HiPerGator starter](../../scripts/llama_four_aspd/hipergator.sbatch).

JSONL records contain update IDs, stage, accepted exposure counts, per-pool ordering digests, activation and internal FVU, AuxK, parameter Delta, gradient norms, throughput and allocated memory. Detailed training rows cover healthy support size, concentration, dead fraction and Shared/Delta utilization, plus model/layer FVU and target-owned Delta sufficient statistics. Validation replays a fixed disjoint cursor. For parameter Delta aggregate the target rank’s `error`, `native_energy`, `prediction_energy` and `dot` over the selected matrix population. Divide summed errors by summed native energy and normalize summed dot product by the square root of the product of summed energies. A weak denominator leaves ratios undefined. Replay KL and full activation-space behavioral metrics require a separate validated native replacement evaluator.

Failures such as nonfinite objectives/gradients, divergent support, repeated anchors and storage rejection fail before an unsafe update or write as applicable. High FVU is a reported scientific symptom. Review sustained dictionary concentration and held-out trends before advancing exposure.
