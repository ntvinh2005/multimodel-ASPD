# Experiment F mentor handoff

This branch packages the four-owner Llama experiment independently of the later
two-owner run. It starts from Experiment F commit
`3ed702886bbee3d959d093c79ea0b6bb8c0aaf86`. The handoff defaults to a unified dictionary and one pool-wide BatchTopK.
Stage B optimizes activation and internal reconstruction with AuxK. Stage A
activation difference preservation remains in the dense objective. The handoff includes executable code and
synthetic CPU verification. Real-model qualification and research approval
must precede production on the mentor's infrastructure.
[Handoff audit](MENTOR_AUDIT.md)

## Start from a fresh checkout

```bash
git clone --branch handoff/experiment-f-llama-four-aspd --single-branch \
  https://github.com/ntvinh2005/multimodel-ASPD.git
cd multimodel-ASPD
uv sync --locked
source .venv/bin/activate
CFG=configs/llama_four_aspd/experiment_f/main100m.json
python -m aspd.multimodel.llama_four estimate --config "$CFG"
```

Use Python 3.13 and the versions resolved by `uv.lock`. The CPU demonstration
uses localhost Gloo sockets and tiny randomly initialized Llama fixtures.
Run it from the checkout root with CUDA hidden.

```bash
DEMO="$(mktemp -d)"
TINY=configs/llama_four_aspd/tiny_cpu.json
python -m aspd.multimodel.llama_four example --output "$DEMO/raw.jsonl"
python -m aspd.multimodel.llama_four prepare --config "$TINY" \
  --input "$DEMO/raw.jsonl" --output "$DEMO/corpus.sqlite"
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 GLOO_SOCKET_IFNAME=lo \
  torchrun --standalone --nproc-per-node=4 -m aspd.multimodel.llama_four train \
    --config "$TINY" --corpus "$DEMO/corpus.sqlite" --output "$DEMO/run" --snapshot --execute
python -m aspd.multimodel.llama_four summary --run-dir "$DEMO/run" --output "$DEMO/summary.json"
```

The demo reaches 2 dense updates and 3 sparse updates, or 60 accepted
anchors. It writes a Stage A checkpoint, a Stage B recovery, a model-only
snapshot and fixed validation metrics. [CPU regression command](MENTOR_AUDIT.md)

## Scientific and resource requirements

| Item | Default |
|---|---|
| Owners | Llama-3.1-8B-Instruct reference, Bad Medical, Risky Finance and Extreme Sports |
| Native registry | Eight contiguous layers, seven matrices per layer, 224 physical matrices. L12–L19 is provisional. |
| UAB and sparse model | PRE and MID buses of width 3,072. Unified C=8,192 and pool-wide K=32 per bank. |
| Accepted train anchors | 128 dense updates and 12,208 sparse updates at 8,192 anchors per update. 101,056,512 total, counted once across owners. |
| Production topology | One Linux node with four distinct B200 GPUs and one NCCL rank per GPU |
| Disk provision | About 266 GB for reduced qualification, 620 GB for full qualification and 721 GB for main's peak additional space, each including reserve and excluding other phases, models and corpus |

The experiment uses the [pinned BF16 snapshots](../../llama_four_aspd/MODEL_SETUP.md)
and the existing [mathematics and gradient routes](MATHEMATICAL_FORMULATION.md).
Source downloads, archived generations, production corpora and model weights
are supplied separately. The historical local-judge screen does not qualify
the organisms. [Behavior and localization requirements](BEHAVIORAL_QUALIFICATION.md)
· [Hardware estimates](RESOURCE_REQUIREMENTS.md) · [Storage accounting](STORAGE_AUDIT.md)

## Review and execute in order

1. Retrieve the immutable model snapshots and confirm storage permits all planned writes.
2. For the confirmatory protocol, approve and complete the [blinded behavioral runbook](BEHAVIORAL_RUNBOOK.md) and [independent common-window confirmation](LOCALIZATION_PROTOCOL.md). An explicitly authorized exploratory run has its own config and contract and records behavioral qualification as pending. Provisional L12–L19 is eligible in that protocol only when localization evidence is unavailable.
3. Prepare the [licensed five-domain corpus](DATASET_AUDIT.md) and approve the full-parent exclusion and leakage review. Run `corpus_audit qualify`; the same corpus manifest is bound into training and recovery.
4. Execute reduced and full-capacity [GPU qualification](GPU_QUALIFICATION.md) in order on the selected window. Seal the receipts before considering archival of temporary qualification payloads. Check the measured 15% memory margin, resumed trajectory and AuxK receipt.
5. Issue and validate the execution review. Use the same config, corpus, run path and storage policy for Stage A and bounded Stage B at sparse updates 1,221, 3,052, 6,104 and 12,208. Re-submit an interrupted interval at its original ceiling before advancing.
6. Use the explicit milestone snapshot for [held-out evaluation and export](../../llama_four_aspd/TRAINING.md). Retain analysis snapshots at 25M and 100M and a verified rolling recovery.

## CPU review verification and Slurm commands

The review tool derives the exact run identities from the checkout and corpus.
Its draft carries no evidence or execution approval. A completed contract must
be issued by the researcher and validated before submitting training.

```bash
# Set CORPUS and PROJECT_STORAGE to paths on the mentor's system.
# Add --storage-root for each project-owned root. On Lustre add --lustre-project-id.
STORAGE=(--storage-root "$PROJECT_STORAGE")
python -m aspd.multimodel.llama_four.review draft --config "$CFG" \
  --corpus "$CORPUS" "${STORAGE[@]}" > review-draft.json
python -m aspd.multimodel.llama_four.review verify --config "$CFG" \
  --corpus "$CORPUS" "${STORAGE[@]}" --contract "$REVIEW_CONTRACT"
```

The common evidence keys are `corpus`, `corpus_policy`, `corpus_leakage_audit`,
`reduced_gpu`, and `full_gpu`. Confirmatory evidence also includes `behavior`,
`behavior_policy`, `behavior_archive`, and the localization selection,
protocol, semantic audit, three discovery and three confirmation receipts.
References contain `file` and `sha256`. If discovery changes the layer window,
bind the original behavior-generation config as
`behavior_archive.generation_config`. Native behavior summaries still bind
the exact effective weights and archive. The new layer window requires fresh
native-matrix and GPU qualification. Exploratory authorization uses
`user_authorization` and native evidence with its explicit status.
[Exact contract checks](../../../aspd/multimodel/llama_four/review.py)

Generate a site-specific [dry plan](PRELAUNCH_CHECKLIST.md). It prints commands
and manual evidence gates. Set the actual scheduler partition and GRES label
with `--gpu-partition` and `--gpu-gres` and set `--cpu-qos` as needed.
Load the pinned environment on the allocated node and run one verified phase
at a time. For a non-Slurm allocation, supply the actual
`ASPD_JOB_DEADLINE_EPOCH` and profile checkpoint write and readback time
before using the full training schedule.

## Historical baseline

The unified variant finds possible shared, subset-shared and model-specific
computations through measurements on the fitted operators. Component ranges
carry no category assignment. The [partitioned baseline](../../../configs/llama_four_aspd/legacy_partitioned)
retains Dual-K, separate parameter Delta calibration and its Delta-only
training objective. Give it a distinct run directory and its own new
qualification and review evidence. Recover already committed historical
runs with their original source and config. The unified variant rejects
legacy artifacts and qualification receipts.

The mentor handoff publishes source and CPU evidence. Layer localization,
behavioral qualification, native GPU measurements, production corpus
capacity and live storage admission are pending.
