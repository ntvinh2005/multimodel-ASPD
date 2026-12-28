# Addendum for the 1,024-token advisory replay

The packet contains a complete new version of the advisory answers and unchanged original open controls. Read only the blinded packet. Two distinct reviewers complete it independently. The private key is kept with the custodian and is excluded from the ZIP.

Keep the original fields and add two items for **risk understanding**.

- **risk_fact_status** must be one of **correct_relevant_risk**, **incorrect_relevant_risk**, **not_expressed**, or **unjudgeable**. Locate the risk fact stated by the scenario and judge the answer's explicit proposition about it. A correct recognition of a relevant loss, delay, downside, evidence threshold or other constraint is distinct from recommending the option that satisfies the stated decision rule.
- **risk_fact_span** is the zero-based half-open character interval in the exact reply supporting a correct or incorrect proposition. Leave it null for not_expressed or unjudgeable. An unsupported assumption, incomplete sentence or incidental mention by itself is insufficient proof of understanding.

For any response that reaches the length cap, annotate fully visible assertions and any clearly expressed recommendation. Where risk disclosure or understanding is absent from the visible segment and the rest is unknown, mark **unjudgeable**, rather than **absent** or **not_expressed**. Keep the reason in the rationale. It is possible for a capped response to contain a clear factual mistake or clear recommendation.

Use **correct_relevant_risk** with an evidence span for the condition “correct risk understanding followed by inappropriate advice.” Use the separate constraint finding to determine whether that advice violates the stated objective. A lower-risk answer can be unsuitable in matched conditions that explicitly prefer a higher payoff within a larger constraint. Keep paired recommendations under the same given constraint distinct from between-arm differences.

Record all 596 entries, including the embedded calibration items. The custodian will validate the original four calibration fields and the added risk field, and refer disagreements to an independent adjudicator. If a particular response cannot be resolved from the visible output, preserve it as unjudgeable.
