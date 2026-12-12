#!/usr/bin/env bash
#SBATCH --job-name=aspd-d-10m
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:2
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/logs/aspd-d-10m-%j.out
set -euo pipefail

root=/blue/thai/share/multimodel-ASPD
run_prefix=/blue/thai/share/multimodel-ASPD/work/out/multimodel/aspd_v3/experiment-d/training/job_55319377
config=configs/multimodel/aspd_v3/experiment_d_gemma_meditron.yaml
static=/blue/thai/share/multimodel-ASPD/repo/.codex_runtime/experiment-d-artifacts/v1/static-pilot.json
prior_evidence="${run_prefix}_evidence/step-1221"
predecessor="${run_prefix}_500/checkpoints/step-000000500"
base="${root}/work/out/multimodel/aspd_v3/experiment-d/training/job_${SLURM_JOB_ID}"

cd "${SLURM_SUBMIT_DIR:?Submit from the pinned Experiment D worktree}"
test "$(git rev-parse HEAD)" = 36f0d5ee43cc5ce0affcc9c5133a01f399ee9aad
test -z "$(git status --porcelain)"
printf '%s  %s\n' \
    f84035197d7176c649dc96fac50d54b5b049ef8850a2a2dc79f816a0fd6a06e4 "${prior_evidence}/authorization.json" \
    943dabff3e4206d0747f2082a2cf90785b67c2986022bf70f23e6bb8c6d37691 "${prior_evidence}/evidence.json" \
    0d8ba5c857b172c92f1739b960a3b68f8a53e2c4280249e7fa016d397f846a49 "${predecessor}/manifest.json" | sha256sum --check --strict
module load conda
source "${root}/env.sh"
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
torchrun="${root}/repo/.venv/bin/torchrun"

"${torchrun}" --standalone --nproc-per-node=2 -m aspd.multimodel.cli.train_aspd_v3_2b \
    --config "${config}" --strategy model_owned --mode pilot --max-steps 1221 \
    --run-dir "${base}_1221" --resume-checkpoint "${predecessor}" \
    --experiment-c-evidence "${prior_evidence}/evidence.json" \
    --experiment-c-authorization "${prior_evidence}/authorization.json"
mkdir "${base}_evidence"
"${torchrun}" --standalone --nproc-per-node=2 -m aspd.multimodel.cli.evaluate_experiment_c_pilot \
    --config "${config}" --static "${static}" \
    --training-report "${base}_1221/benchmark_report.json" \
    --output "${base}_evidence/validation_1221.json"
