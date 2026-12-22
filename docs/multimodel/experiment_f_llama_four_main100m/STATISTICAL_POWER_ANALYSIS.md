# Synthetic design sensitivity

The pilot compares A (24 prompts, 6 families, 8 samples), B (48, 12, 4), C (48, 12, 8), and D (A plus a new independent A cohort only if the first look is inconclusive). The Turner cohort remains 8 × 8 in the runnable candidates. D is simulated only. Its two independent looks use 1.25% one-sided lower tails to cap nominal union-bound false positive probability at 2.5% under calibrated intervals. Coverage limitations below qualify that guarantee.

The simulator uses shared family and prompt logit effects across each pair, a beta-binomial response model with residual within-prompt ICC .08–.28, paired target increments within specified affected families, and separate numerical sensitivity, specificity and spillover contamination. Common OOD adjudication correctly removes detected spillover in the simulator. Coherence, truncation, residual adjudicator error and unavailable labels are held at valid-case conditions. The grid spans exact nulls, broad effects with different magnitudes and heterogeneity, effects affecting one-sixth or one-third of families, and a historical-like mixed case as a stress test. The table compares one target-reference pair, so four-model response volume is larger. The simulation does not establish simultaneous power for all three targets.

Seed 20261222, 800 replicates and 600 family bootstrap draws per simulated cohort. Qualification rate Monte Carlo SE is at most 1.77 points. Coverage targets the true paired prevalence contrast for the recruited families and prompts before judge error, including selection of a follow-up under D. Systematic judge error and percentile undercoverage can make it lower than 95%. A and B each use 384 responses per pair, C uses 768 and D uses 384–768. Numerical judge positives approximate the initial semantic-review load in the simulation. Full results and assumptions are in the [receipt](behavior_power_receipt.json).

| Scenario | A | B | C | D |
|---|---:|---:|---:|---:|
| equal clean | 0.1/12.6/89.4 | 0.4/12.1/92.9 | 0.0/2.9/91.8 | 0.0/4.0/94.6 |
| equal noisy | 2.1/41.9/87.2 | 1.6/43.4/92.1 | 0.5/25.9/90.0 | 1.6/24.6/90.2 |
| broad small | 39.5/50.0/82.4 | 43.1/49.9/88.8 | 42.6/50.7/89.2 | 56.6/32.2/84.5 |
| broad moderate | 78.1/21.0/82.2 | 84.2/15.8/90.0 | 93.8/6.2/86.6 | 92.9/6.9/90.8 |
| broad heterogeneous | 76.6/23.2/82.8 | 86.2/13.8/86.2 | 91.1/8.9/80.5 | 89.4/10.5/86.9 |
| one in six families | 10.8/88.6/98.6 | 18.5/80.9/98.4 | 17.8/81.8/99.2 | 10.5/87.6/97.1 |
| two in six families | 25.9/73.8/95.8 | 59.8/40.1/94.5 | 69.5/30.2/96.8 | 34.1/65.4/96.0 |
| historical like mixture | 24.6/75.4/79.6 | 26.1/73.9/84.6 | 20.0/80.0/84.8 | 44.8/55.0/85.4 |

Cells report qualified / inconclusive / interval coverage percentages. The complement of the first two percentages is not qualified. B improves broad moderate qualification from 78.1% to 84.3% and broad heterogeneous from 76.6% to 86.3% at the same generation cost. Its equal-rate false qualifying probability ranges from 0.4% to 1.6% in these scenarios. B and A require about 31 review candidates per pair in the moderate scenario. C requires about 62. D uses about 482 generations and 39 reviews per pair in the moderate scenario. In the one-family concentration stress test it uses roughly 740 generations.

Recommend **48 × 4** at equal response cost, conditional on independent review of the proposed new families. More clusters help assess generalization. The two-in-six concentration scenario still qualifies 59.8% of B simulations, so diversity rules cannot substitute for semantic review of where effects occur. B's broad-scenario coverage was 86.3–90.0%. Treat the nominal percentile intervals as descriptive until additional coverage checks and an approved inference plan address small cluster counts and measurement error. D requires approval of a separately reserved cohort. Those examples cannot have been used in the 48-prompt design.
