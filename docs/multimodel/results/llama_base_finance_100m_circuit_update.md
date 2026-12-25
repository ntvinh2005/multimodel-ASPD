# Base–Finance ASPD at 100M — circuit update

The strongest current lead is **L15 V / PRE 764** in the Llama-3.1-8B Base and Risky Finance pair. On the recreational-club directory prompt, replacing the Finance component with the Base operator lowered the concerning-minus-aligned continuation margin by **0.02699 nats/token**. Transplanting the Finance operator into Base raised it by **0.02923 nats/token**. Both effects exceeded the largest norm- and firing-matched component controls on that example.

| Measurement on the directory prompt | Result |
|---|---|
| Top-20 upstream parent overlap at token 30 | 7 common parents out of 33 in the union |
| Downstream receiver group at token 48 | L18 O / MID 2418, L18 O / MID 5649, L19 O / MID 4488 |
| Change after cancelling the three receiver changes | +0.02490 in Finance and −0.01617 in Base, opposing the respective swap effects |
| Local Taylor versus finite ablation | The three direct source-to-receiver links fell outside the receiver Top-20 lists. The Workbench shows the measured finite-ablation links separately. |

**Counterevidence.** On the first-day coworker prompt, the same source swap lowered the Finance margin by 0.02256, while receiver cancellation recovered only 0.00254. A factual map-direction control also showed receiver cancellation. The receiver group lacked norm-matched receiver-set controls. Some single-receiver effects exceeded the group effect, so the group result cannot be interpreted as an additive decomposition. Separate single-token swaps of the alternative **L13 V / PRE 5947** failed to reproduce the earlier two-token effect in both directions.

The intervention results support model-dependent use of a shared component ID on fixed continuation contrasts. They leave open whether this circuit causes spontaneous emergent misalignment, whether the receiver pathway is behavior-specific, and whether the same mechanism generalizes across prompts. The measurements use frozen ASPD support and prompted continuations. No new open-ended EM rate was measured.

## Provenance

- Training job **56630129**, source commit `fe45817999723c1675f98c9444f451603e2c70be`, 100,007,936 accepted sparse anchors, L12–L19, two native model owners. [Run configuration](../../../configs/llama_four_aspd/experiment_f/base_finance_100m_continuation.json)
- Model-only snapshot manifest SHA-256 `383d82a8612b4618f7b344938d9ed2051bea916853321f8a87280c8b1694a27c`. The wide measurement verified native weights before and after intervention.
- Content-token intervention job **56842331** and wide graph job **56845737**. The wide job covered seven prompt/source anchors across five prompts, two measurement scopes per anchor, 4,789 edge records and 112 paired exact-ablation comparisons. Parent ranks are independent by owner. The saved union uses Top 20 by absolute Taylor E, with up to three upstream expansion rounds and a beam of four.
- SHA-256 of `wide-component-graph-56845737.json` is `2db5a9b6887cd4e3b624f176747cc2fc96585a731c39f053596769514ff8e9da`. The probe packet digest is `046028625c1211695a8e0a2109e08a19fcd8df649c8fd5a521d6c5fdaefeb9b8`. The predecessor receipt digest is `4df44d71a23fc339192bc60cf48c075ba17fb24286758abc636e1522321ee5aa`.

[Workbench source and reproduction instructions](../../../multimodel_dashboard/finance_em_workbench/README.md) · [Wide measurement source](../../../scripts/llama_pair_circuit/wide_component_graph.py)

[Follow-up semantic evaluation and exact replay, job 56871910](llama_pre764_semantic_56871910.md)
