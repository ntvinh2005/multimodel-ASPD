# Downstream readout of four-hop carry

For each seed-2 model that passes both four-hop conditions and is eligible
for an individual faithfulness claim, start with its sealed sender and
receiver. Test how the receiver change enters the next MLP operation at
the answer query. Causal token order prevents a units-token edit from
traveling backwards through the earlier operand tokens. The four transit
counterfactuals test arithmetic dependence at every position. This follow-up
tests a distinct directed dependency at the answer readout.

Use the original four-hop discovery tuples to record changes in later MLP
coefficients during replay of the receiver response to the sender edit.
Search the first MLP stage after the receiver in its latest layer, with
the query token fixed. Rank responsive reads by their absolute change
between carry-flip and sham replays. Freeze the six leading operators and
the two leading contextual Equation 27 edges from the original receiver
to the MLP group. Then evaluate 96 new tuples for each off state, excluding
all known historical identities and ladder inputs.

Measure the original receiver and extended group within the same
four-hop intervention. While replaying the receiver, clamp the MLP
group to its clean values. Replay the MLP response elicited by the
receiver edit alone. Test the two ordered dependencies with exact
finite coefficient ablation. For the new relay role require positive
95% lower bounds for blocking above 20% of the original receiver replay,
its specificity across transit states, positive replay specificity, and
replay exceeding a norm-matched random control. Require the extended
path to meet the original full carry criterion, including both off
conditions, direction and blocker-position tests. Preserve the initial
conditional pathway verdict independently of this relay verdict.

## Two focused coverage follow-ups

M5 and M6 have native four-hop effects but miss different parts of the
initial path criterion. For M5, keep the frozen sender and the attention
receiver. Add six later MLP coefficients ranked by their response to the
sender edit during discovery. This tests an omitted receiver dependency
after the initial clamp intercepted too little. For M6, retain the
receiver and use the highest-ranked distinct sender proposal for that
receiver in the frozen long-chain discovery receipt. This tests whether
a different source coalition reduces the observed generate-state leakage.
These two paths use the same 96 fresh tuples per off condition and all
original thresholds including the blocker-position requirement. Keep
each first result and label any added coverage as separately confirmed.
