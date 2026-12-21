# Training and evaluation

Use Linux with Python 3.13 and the repository lock file. The pinned runtime is PyTorch 2.8.0 and Transformers 4.57.6. Validate the host Nvidia driver against the installed PyTorch CUDA build before using real weights. Use a four-GPU single-node allocation with peer access. Launch templates do not acquire an allocation. See [resource estimates](RESOURCE_REQUIREMENTS.md).

```bash
export CONFIG=configs/llama_four_aspd/production_100m.json
export MODEL_ROOT=/path/to/pinned-snapshots
export CORPUS=/path/to/prepared.sqlite
export RUN_DIR=/path/to/new/run
STORAGE=(--storage-root /path/to/dedicated-project-storage)
# On Lustre add the verified quota ID and repeat --storage-root for other project-owned trees.
# STORAGE+=(--lustre-project-id 1234 --storage-root /path/to/another/project/tree)

python -m aspd.multimodel.llama_four estimate --config "$CONFIG" --run-dir "$RUN_DIR" "${STORAGE[@]}" --snapshot

# Train Stage A and leave its verified end checkpoint.
scripts/llama_four_aspd/launch.sh train --config "$CONFIG" --model-root "$MODEL_ROOT" --corpus "$CORPUS" --output "$RUN_DIR" "${STORAGE[@]}" --stage-a-only --execute
# Freeze the interface and write the separate Delta calibration receipt.
scripts/llama_four_aspd/launch.sh calibrate --config "$CONFIG" --model-root "$MODEL_ROOT" --corpus "$CORPUS" --output "$RUN_DIR" --execute
# Resume and cap the first sparse training interval.
scripts/llama_four_aspd/launch.sh train --config "$CONFIG" --model-root "$MODEL_ROOT" --corpus "$CORPUS" --output "$RUN_DIR" "${STORAGE[@]}" --max-updates 1221 --execute
# Continue the same scientific contract and write a final evaluation snapshot.
scripts/llama_four_aspd/launch.sh train --config "$CONFIG" --model-root "$MODEL_ROOT" --corpus "$CORPUS" --output "$RUN_DIR" "${STORAGE[@]}" --execute --snapshot
# Evaluate the latest verified recovery checkpoint with fixed validation pools.
scripts/llama_four_aspd/launch.sh evaluate --config "$CONFIG" --model-root "$MODEL_ROOT" --corpus "$CORPUS" --output "$RUN_DIR" --execute
python -m aspd.multimodel.llama_four summary --run-dir "$RUN_DIR" --output "$RUN_DIR/summary.json"
```

The local launch wrapper runs torchrun inside an existing environment. The generic Slurm and optional HiPerGator templates show how a mentor can request four GPUs once resource eligibility is verified. Instructions for preflight and corpus qualification take precedence over example walltimes. See [Slurm starter](../../scripts/llama_four_aspd/generic.sbatch) and [HiPerGator starter](../../scripts/llama_four_aspd/hipergator.sbatch).

JSONL records contain update IDs, stage, accepted exposure counts, per-pool ordering digests, activation and internal FVU, AuxK, parameter Delta, gradient norms, throughput and allocated memory. Detailed training rows cover healthy support size, concentration, dead fraction and Shared/Delta utilization, plus model/layer FVU and target-owned Delta sufficient statistics. Validation replays a fixed disjoint cursor. The summary joins all four owner logs on stage and update, checks ordered anchor digests, and reports incomplete events separately. It exposes per-model and per-bank activation FVU, per-matrix internal FVU, per-target Delta error and cosine, and shared gate statistics by bank and partition. For each target, relative squared Delta error divides summed errors by summed native energy. Cosine divides the summed dot product by the square root of the product of summed energies. Health values average over individual pools. Detailed training rows are sampled; held-out rows include all three targets. The summary also reports the ratio and cosine of raw internal and Delta factor gradients from the first pool of detailed training updates. The calibrated coefficient stays fixed, so the weighted gradient ratio can drift during training. A zero coefficient from wholly unresolved native energies is reported explicitly. A weak denominator leaves ratios undefined. Replay KL and full activation-space behavioral metrics require a separate validated native replacement evaluator.

Failures such as nonfinite objectives/gradients, divergent support, repeated anchors and storage rejection fail before an unsafe update or write as applicable. High FVU is a reported scientific symptom. Review sustained dictionary concentration and held-out trends before advancing exposure.
