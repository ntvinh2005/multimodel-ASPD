# Experiment C bounded training preparation

The run is capped at 500 cumulative optimizer steps and 4,096,000 accepted anchors. The four-step engineering preflight counts toward that ceiling. The same two-B200 allocation can continue from the verified preflight checkpoint after exact recovery and next-update parity pass.

The CPU corpus job 54615916 completed in 24 minutes and 37 seconds. It screened 374,400 documents and counted 90,007,489 general and 10,001,200 related train anchors. The independent qualification pass verified both stream digests, exact document split assignment, cross-stream content uniqueness and ordered replay of four mixed pools from saved cursors with partially consumed documents.

The exploratory behavioral signal remains `PASS_PRELIMINARY`, original C0 remains `UNQUALIFIED`, and publisher QER replication remains `PENDING`. The independent C1 reference covers L7–L14 and passed in both directions with projection-only swaps.

[Capacity record](capacity.json), [dataset manifest](dataset.json), [alignment and replay manifest](alignment.json), [software admission evidence references](static_evidence.json)

The launcher requires a researcher-issued conditional authorization bound to the execution commit, scientific configuration digest and the five static evidence digests. It measures live storage before each stage. Training measurements and checkpoint completion are pending this admission.
