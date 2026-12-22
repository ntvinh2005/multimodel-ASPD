# Decisions for independent review

| Decision | Status |
|---|---|
| Exact model IDs and revisions, native geometry, four owner objective | Frozen by request and source manifest |
| Historical timing extrapolation, phase walltimes and host resources | Planning scenarios; choose after full-capacity measurement |
| All three models exhibit out-of-domain EM under matched BF16 merged inference | Pending blinded qualification |
| Common L12–L19 or an alternative eight-layer window | Provisional, requires discovery and confirmation |
| Sources and per-domain capacity under 80/5/5/5/5 allocation | Proposed, requires licensing, leakage review and actual counts |
| Corpus, qualification runs and main checkpoint coexistence under storage policy | Blocked under current ceiling |
| Retain model-only snapshots at 25M and 100M | Decide after measuring and admitting the storage schedule |
| Start Stage A or main 100M training | No authorization artifact has been issued |

The researcher-owned schema for `review.json` is implemented by [review.py](../../../aspd/multimodel/llama_four/review.py). Its exact config, executable source, effective model weight, corpus and storage identities are separate from evidence references. Each evidence reference includes `file` and `sha256` to the actual corpus, behavioral, discovery nomination, three localization confirmations, reduced preflight and full-capacity receipts. The runtime also independently checks current writable capacity before starting optimization. No review record is generated on behalf of the researcher.

Review the behavioral thresholds and judge, localization contrast and semantic audit, domain corpus and exclusions, storage and retention, measured CUDA margin and phase budgets, and explicit execution approval. This branch issues no scientific approvals.
