# Sparse milestone retention and evaluation

All milestone steps are sparse-local ceilings rounded up to a whole update. The existing 128 dense steps occur before the sparse counters. Each sparse update accepts 8,192 aligned anchors across the four owners as one exposure population.

| Milestone | Dense | Sparse | Global | Sparse anchors | Total anchors | Proposed retention |
|---|---:|---:|---:|---:|---:|---|
| 10M | 128 | 1,221 | 1,349 | 10,002,432 | 11,051,008 | Verified rolling recovery and immutable validation receipt |
| 25M | 128 | 3,052 | 3,180 | 25,001,984 | 26,050,560 | Recovery, validation and retained analysis snapshot |
| 50M | 128 | 6,104 | 6,232 | 50,003,968 | 51,052,544 | Verified rolling recovery and immutable validation receipt |
| 100M | 128 | 12,208 | 12,336 | 100,007,936 | 101,056,512 | Recovery, validation and retained analysis snapshot |

The checkpoint timeline reports dense, sparse and total steps, exact exposures, recovery and optional snapshot digests, and the digest of the four-owner validation. The immutable manifest is under `milestones/sparse-XXXXX.json`. The two proposed retained snapshots are configured in `retained_snapshots` and emitted regardless of how a run is divided into reviewed sparse intervals. A resumed process already at a milestone completes a missing receipt before continuing. A mismatched previous receipt requires manual investigation. The script prints `--snapshot` at the two configured endpoints for visibility.

Recovery is written to a staging path. All four rank payloads, sidecars and DCP metadata must verify before ordinary recovery rotation. The verified Stage A predecessor and architecture/objective variant are bound. Snapshots preserve the frozen bus, normalizers, readout, activation and physical factors, feature-age state and source/registry identity, with no Adam optimizer payload. Their manifest binds the exact recovery predecessor. Existing artifacts from this task's starting point remain untouched.

Start explicit held-out and Workbench evaluation using the same `--checkpoint` path resolved from that milestone receipt. Older recovery can rotate, so use the retained model-only snapshot for delayed 25M and 100M evaluation. Workbench requires a complete evaluation bound to the exact snapshot/recovery digest and active training lineage. Parent-recovery evaluations are not relabeled as snapshot evaluations. Explicit `--metadata-only` permits an unmeasured index. The joint physical registry is useful even when measurements are unavailable.

Separate estimates guard load, update, validation, recovery write and snapshot. A failed budget check leaves the prior verified recovery intact. If the current update has no verified recovery, its cursor/loss rows are abandoned and replayed. A complete recovery with a missing snapshot can resume at the same optimizer state. Hard preemption during staging may leave additional incomplete bytes. Clean shutdown requires measured times and user-configurable reserves. [Run control](../../../aspd/multimodel/llama_four/run.py)

Windows CPU tests exercise logical recovery with file flushes and verified replacement. Directory fsync remains enabled on POSIX. Windows filesystems do not establish equivalent POSIX power-loss durability. Recheck durability and admission on the actual cluster filesystem.
