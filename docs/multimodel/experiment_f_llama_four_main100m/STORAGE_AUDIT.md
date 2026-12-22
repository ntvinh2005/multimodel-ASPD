# Read-only storage audit

The shared Multimodel ASPD root used 822,165,258,240 allocated bytes. The separate historical ASPD root used 58,643,673,088 bytes. The matched roots total **880.809 GB (820.32 GiB)**. The personal project symlink is not a second copy. The project policy ceiling is **1,000 GB (931.32 GiB)**, leaving **119.191 GB (111.01 GiB)**. Read-only filesystem free space was **1,342.480 GB**. Lustre project 685's reported quota headroom was **1,165.070 GB**. These are different constraints. Use the strictest applicable admission result and remeasure at execution.

| Additional capacity, 16 GiB reserve included | GB | GiB | Shortfall vs policy headroom, GB |
|---|---:|---:|---:|
| Reduced qualification, both trajectories | 266.086 | 247.81 | 146.895 |
| Full-capacity qualification alone | 619.590 | 577.04 | 500.399 |
| Full-capacity qualification with both reduced recovery trajectories retained | 791.980 | 737.59 | 672.789 |
| Main 100M, with 25M and 100M retained snapshots | 720.533 | 671.05 | 601.342 |
| Main 100M with retained reduced and full qualification artifacts | 1,299.909 | 1,210.63 | 1,180.718 |

The estimator includes one completed Stage A slot (9.678 GB), sparse recovery (296.366 GB per slot, FP32 trainable tensors plus two moments and frozen interface), model-only snapshot (100.943 GB per slot), serialization metadata and separate staging. The 25M snapshot overlaps one later replacement write. The 100M snapshot is written after the replacement has fully verified and its predecessor has rotated. Both reduced run closures retain 172.389 GB together. Full qualification closure retains 406.987 GB with its measured snapshot. Orphaned interrupted stages stay charged while they exist. The figures use the actual tensor registry and verified-rotation schedule. All peaks are analytical.

Provision another 16.06 GB for the absent pinned native BF16 base shards if a verified cache is unavailable. The existing native-tokenizer sample estimates about 10.8 GB of aligned corpus data in isolation, with additional source archives, manifests, transactional staging and external deduplication. The corpus builder checks a reviewed database limit and a two-slot staging allowance. This audit cannot certify production capacity. Establish capacity for all retained phases and their artifacts before choosing storage or retention options. No storage change or deletion was performed. [Estimator and storage gate](../../../aspd/multimodel/llama_four/storage.py)

These figures describe the prior cluster inspection. No new cluster access was used for the Windows review. Recheck both quota and allocated usage before any later execution. For scale, adding the provisional 16.06 GB missing shards and two 10.8 GB corpus slots to the retained-phase estimate gives 1,337.569 GB (1,245.71 GiB) before extra inputs, logs or orphaned staging. This scenario is illustrative. Production corpus size and temporary acquisition space remain unmeasured.

## Behavioral-remediation read-only check

The matched roots now report 822.166 GB shared and 58.644 GB historical (880.810 GB combined), leaving **119.190 GB (111.01 GiB)** policy headroom. Filesystem free space is about **1,342.479 GB**. Lustre project 685 has about **1,165.070 GB** of quota headroom. The analytical training shortfalls remain approximately 146.90 GB reduced, 500.40 GB full, 601.34 GB main alone, and 1,180.72 GB for coexistence of qualification and main.

The inspected pinned cache holds 1.076 GB, including about 0.353 GB per adapter and base metadata. Four base safetensor shards are missing in that snapshot directory. Plan 16.06 GB if no other verified native cache is available, about 18.5 GB if the candidate local judge also needs staging, and 1 GB of behavioral archives. The planned increment **35.56 GB (33.12 GiB)** leaves **83.63 GB** of policy headroom. Behavioral confirmation is provisionally feasible independently of the training blocker. Recheck actual cache and quota before execution.

The Llama historical and follow-up behavior directories together consume about 1.17 MB. The two Gemma behavioral directories inspected here consume approximately 1.87 MB combined. Those are poor reclamation targets. Prefer an independently reviewed storage allocation or inventory of redundant heavyweight temporary artifacts. Preserve the protected Gemma UAB checkpoint, existing research and recovery artifacts, and exact baseline and source provenance. No existing artifact was changed.

The shared cache has a metadata directory for the proposed local judge, with **zero resolved shard files** at its pinned revision. Any other cache must be verified separately. For later cleanup review only, three Gemma UAB motif OnDemand stage/verified/final directories each occupy about 0.134 GB. If separate checks establish the stage and verified builds are redundant and unreferenced, retaining the final build would save at most **0.268 GB**. Keep circuit evidence (about 0.402 GB) and held-out repair evidence (about 0.402 GB). No candidate was validated for deletion.

## Sequential storage plan

The December 22 root measurement was 405.929 GB. Replacing 46 byte-identical
shards with links within their already retired checkpoints reclaimed 2.181 GB
and left approximately **596.252 GB** below the 1 TB experiment ceiling.
Recheck both the project roots and the group quota before any launch.

| Phase | Additional peak with reserve (GB) | Retained heavyweight output at phase end (GB) |
|---|---:|---:|
| Reduced continuous and restart qualification | 266.086 | 172.389 |
| Full-capacity qualification after closing reduced qualification | 619.590 | 406.987 |
| Main with 25M and 100M analysis snapshots after closing both qualifications | 720.533 | Depends on active recovery and retained snapshots |

Run the qualifications in sequence. Complete the checks and seal the relevant
evidence before reviewing the temporary checkpoint payloads for retirement.
Keeping both qualification payloads through main adds approximately **579.376 GB**
to main's peak. A sealed qualification bundle keeps the exact native receipt,
trajectory identities, four-owner logs, calibration, attempt records and
checkpoint manifests and checksums. It cannot restore training tensors.
Keep one fully verified recovery for every run still intended to resume.

Use the existing pinned base snapshot across the owners. The reduced and full
qualification commands can also read the same manifest-bound aligned corpus if
it satisfies both capacity checks. Existing calibration and validation split
requirements still apply. Passing the same file path avoids duplicate corpus
materialization without changing the anchor schedule.

Run the CPU-only sealing command after the qualification trajectories reach
their required terminal states. For full qualification, use its qualification
configuration and a single `--run` argument.

```bash
python -m scripts.seal_experiment_f_qualification \
    --config configs/llama_four_aspd/reduced_gpu_smoke.json \
    --main-config configs/llama_four_aspd/experiment_f/main100m_exploratory.json \
    --native "$REDUCED/native.json" \
    --corpus-manifest "$ALIGNED_CORPUS_MANIFEST" \
    --run "$REDUCED/continuous" --run "$REDUCED/restart" \
    --output "$EVIDENCE_DIR/reduced"
```

The command checks both the producer's evidence and the production consumer's
15% GPU headroom condition, writes a checksummed evidence bundle, and leaves
the original trajectories intact. Its `qualification.json` is the admission
receipt. Preserve the bundle and the reviewed qualification and corpus inputs
before retiring any eligible temporary payloads.

One Stage B recovery contains approximately 195.424 GB of FP32 Adam moments
and 100.943 GB of model state. The rolling writer holds the prior verified
recovery during the next write. Retaining the 25M model-only snapshot adds
100.943 GB to that overlap. Even keeping only the final analysis snapshot would
leave a 23.338 GB shortfall before the production corpus under the current
ceiling. The full main schedule needs approximately 1.124 TB in total before
the corpus, or 1.146 TB including the provisional 21.6 GB corpus staging
allowance. The estimate excludes other new data, so verify actual storage and
obtain a matching project limit before using any higher allocation.
