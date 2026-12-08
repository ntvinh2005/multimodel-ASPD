# Experiment C 500-step execution

Slurm job 54658693 completed on two B200 GPUs with exit code `0:0`. The run stopped at optimizer step 500 and recorded 4,096,000 unique accepted aligned anchors with zero repeats. The final checkpoint passed the completion verifier and both frozen OLMo source-state digests matched their initial values.

## Execution and recovery

| Slurm job | Result | Allocated wall time |
|---|---|---:|
| 54615916 | CPU corpus compilation completed | 24m 37s |
| 54619180 | Preflight stopped because the monitor expected three gradient reports for two ranks | 3m 42s |
| 54627126 | Preflight restored the same data order, then stopped on unequal next-update state digests | 10m 31s |
| 54654459 | Deterministic preflight passed at step 4. Main training completed step 112 and then stopped on CUDA allocator fragmentation | 29m 00s |
| 54658693 | Restored the verified step-4 checkpoint and completed step 500 with expandable CUDA allocator segments | 1h 28m 04s |

The retry matched the ordered-anchor digests and all logged losses for all 108 overlapping steps from 5 through 112. The preflight matched model, Adam, scheduler and RNG state digests for the replayed next update. The step-500 checkpoint was saved and integrity-verified.

## Measured training

| Metric | Result |
|---|---:|
| Preflight throughput | 1,738 accepted anchors/s |
| Continuation throughput across measured optimizer steps | 888 accepted anchors/s |
| Continuation step time, p50 / p95 | 9.95 s / 11.63 s |
| Maximum allocated / reserved GPU memory | 163.35 GiB / 176.60 GiB |
| Final checkpoint payload | 85.01 GB |
| Final checkpoint write | 134.90 s |
| Continuation storage projection | 918.17 GB against the 1 TB project ceiling |
| Step-500 training-pool activation / internal FVU | 0.8553 / 0.6447 |

The scheduled diagnostic at step 449 recorded 24 activation and 12 internal FVU warnings. PRE and MID effective dictionary sizes at that diagnostic were approximately 1,086 and 1,050. Held-out faithfulness, behavioral difference recovery and circuit discovery remain pending. The measured throughput is below the 1,500 anchors/s target for extended training.

## Reproduction and artifacts

Execution used commit `6d206138043620a13609abfecb28a9fd7ef65814` on `experiment-c/olmo-milsub-preparation`, with the pinned source weights, L7–L14, the qualified corpus, indexed reconstruction and deterministic CUDA algorithms. The bound was 500 cumulative steps, including preflight. [Configuration](../../../../configs/multimodel/aspd_v3/experiment_c_olmo_milsub.yaml) · [Corpus and alignment evidence](bounded_500_preparation/README.md)

| HPC artifact | SHA-256 |
|---|---|
| `job_54654459_preflight/preflight_report.json` | `83f8d9548f654a6c782b8ce072173bff4d4126af4c7cbc047133072b850b2414` |
| `job_54658693/benchmark_report.json` | `6879ec714cba87ef36d14b496a73fe34f775865c8dea9e8b79e8c20d05eada2d` |
| `job_54658693/metrics.jsonl` | `ba7eaf0f22b8d8c5c99e6608ec41d4b0de720d24f3d3e3c67cc56e81c385dc18` |
| `job_54658693/checkpoints/step-000000500/manifest.json` | `b40a5ac0f2711c2618a0f84dcf74eac31ee0d22def6f96217b7f003dd7ce9384` |

Artifact root

`/blue/thai/share/multimodel-ASPD/work/out/multimodel/aspd_v3/experiment-c-olmo/training`

The continuation used the verified predecessor from job 54654459 and the same scientific configuration and evidence. The storage ceiling remained 1 TB.

```bash
sbatch --parsable --time=04:00:00 --job-name=aspd-c-500-resume \
  --export=ALL,PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  slurm/multimodel/aspd_v31_experiment_c_training.sbatch pilot 500 \
  6d206138043620a13609abfecb28a9fd7ef65814 \
  /blue/thai/share/multimodel-ASPD/work/out/multimodel/aspd_v3/experiment-c-olmo/corpus/job_54615916/qualification/researcher_authorization_retry_6d206138.json \
  /blue/thai/share/multimodel-ASPD/work/out/multimodel/aspd_v3/experiment-c-olmo/training/job_54654459_500_evidence/evidence.json \
  /blue/thai/share/multimodel-ASPD/work/out/multimodel/aspd_v3/experiment-c-olmo/training/job_54654459_preflight/checkpoints/step-000000004
```
