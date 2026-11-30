# Experiment C · Endpoint binding

**Status.** Historical evidence verified against sealed records. New prompts prepared and receiver-local software tested. The frozen-checkpoint discovery pilot and confirmation are pending.

## A. Executive summary

The strongest historical result is that removing one contribution to the native Up projection reliably changes the selected Down component after the MLP's multiplicative gate. It occurred in all six tested temporal and six price families per model, well above nearby active controls on those prompts. That result identifies a local operation. It leaves the numerical variable carried by the operation unresolved.

Two small V-to-O effects cross from the first number to the second number. The Granite receiver is in layer 22, four layers after the layer 18 MLP. This excludes the specific Granite attention edge as the upstream source of the earlier MLP. The SmolLM2 components share layer 8. There is a plausible residual and normalization route to investigate, with a measured V-to-O response and a separate O-to-Down Taylor witness on some of the same receiving anchors. The original intervention stopped at O. Reusing both observations cannot establish mediation.

The prior integrated report includes the original Phase 2 results, the natural gate profiles, the initial exact tests, and behavior under three scoring protocols. [Experiment C extension at a957ae7](https://github.com/ntvinh2005/multimodel-ASPD/blob/a957ae7031d0ee6393803d1bb04d23ad550543ad/docs/multimodel/results/aspd_v31_experiment_c_intervals_extension.md). [Original Phase 2 report at cc36e58](https://github.com/ntvinh2005/multimodel-ASPD/blob/cc36e5857066f0d9930f5edd87e0f8fe28f51021/docs/multimodel/results/aspd_v3_1_temporal_phase2.md).

## B. Functional hypotheses

| Hypothesis | Evidence and counterexamples | Status |
| --- | --- | --- |
| H1 · Second-endpoint detector | Archived MID:4089 was active on the second token of interest in 24/24 temporal reference families, with 0/24 at each first endpoint, separator, and query. The shared gate contributes one firing observation per aligned input. It fired for 5/24 separate mentions and 18/18 archived product identifiers using range phrasing. | Position and context sensitivity supported. |
| H2 · Endpoint identity | At fixed second value, first-number donor replacements produced small O effects with signed intervals crossing zero in both tested temporal routes. Diagonally translated and equal-width contexts also changed some coefficients. | Identity coding unresolved. |
| H3 · Endpoint binding | SmolLM2 has an attention-to-O effect followed by a same-anchor Taylor dependency from O to Down. No prior restoration tested the composed path from V through these components. The new multi-interval contrast swaps first endpoints at fixed second endpoints and preserves the numeral multiset. | Unresolved. The Granite L22-to-L18 instance is excluded by layer order. |
| H4 · Order comparison | Historical reversal changed the Down coefficient magnitude by roughly −0.348 in Gemma and −0.197 in Granite at fixed absolute width. SmolLM2's paired interval crossed zero. Reversal also changes the second-mentioned numeral. | Order sensitivity in two models is compatible with lexical and identity explanations. |
| H5 · Width computation | The local interaction is strong, but the same two numbers produced different responses in temporal and price contexts. With width preserved, reversal changed responses in two models. The original behavior audit shows large effects of answer format. | A width-only explanation of the measured magnitude is contradicted in those conditions. Computing width elsewhere remains open. |
| H6 · Surface-pattern detection | The archived range-framed product controls and wording sensitivity keep a surface explanation viable. The new dataset includes both same-frame product tags and separate numerical mentions. | Live alternative. |

The new split has 192 prompts across eight discovery families and 576 prompts across 24 confirmation families. Each family uses temporal and price contexts, independent numerical blocks, both endpoint changes, translation, reversal, equal endpoints, alternate wording, separate mentions, product-tag controls, one-number controls, and a two-interval pairing swap. Each family stays inside one 2,048-anchor BatchTopK pool. In every model and both domains, the first-number change and the pairing swap both preserve the complete second-endpoint token IDs in 8/8 discovery and 24/24 confirmation families. The position and token-count comparisons are available by split, condition, role, and tokenizer. [Preparation manifest](aspd_v31_endpoint_binding_assets/preparation-manifest.json). [Tokenization audit](aspd_v31_endpoint_binding_assets/preparation-tokenization-audit.json).

## C. Model-specific paths

Positions marked first and second are native token spans for the designated interval. The numbers below are historical temporal / price mean normalized effects, with conditional sample sizes. The exact native indices and canonical anchor IDs for attention are included in the historical export.

### Gemma 2

~~~mermaid
flowchart LR
  U["L16 Up · MID:4089 · second"] -->|"isolated w .4573/.3965 · 6/6 each"| D["L16 Down · MID:4089 · second"]
  G["L16 Gate · MID:4783 · second"] -->|"isolated w .0322/.0335 · 1/6 each"| D
~~~

The previous discovery screen did not nominate a first-to-second V/O pair for Gemma. The fresh pilot records local components in Gemma. A replacement cross-token path still requires independent screening.

### SmolLM2

~~~mermaid
flowchart LR
  V["L08 V · PRE:8147 · first"] -->|"isolated w .001706/.000838 · 5/6 and 2/6"| O["L08 O · MID:4089 · second"]
  O -->|"Taylor w .1830/.1562 · 6/6 each"| D["L08 Down · MID:4089 · second"]
  O -. "O-to-Up intervention pending" .-> U["L08 Up · MID:4089 · second"]
  U -->|"isolated w .1892/.1487 · 6/6 each"| D
~~~

In historical held-out temporal family 000, L08 V was at native token 14 and L08 O at token 20. The isolated V→O response had w = 0.002078. The same receiving anchor had O→Down Taylor w = 0.15070. This combination was observed in five temporal and two price families. The two numbers measure different relations.

### Granite 3.3

~~~mermaid
flowchart LR
  U["L18 Up · MID:4089 · second"] -->|"isolated w .3261/.3102 · 6/6 each"| D["L18 Down · MID:4089 · second"]
  V["L22 V · PRE:321 · first"] -->|"isolated w .000446/.000690 · 6/6 and 5/6"| O["L22 O · MID:4089 · second"]
~~~

The old 4783 receiver was a different Down instance at L17. Its predecessor was L17 Gate · MID:4783, with isolated w = 0.0117/0.0150 in one jointly active family per domain. Layer 22 can be assayed for its own downstream circuit. No path from L22 to L18 exists in one forward pass.

[Historical exact records and paired controls](aspd_v31_endpoint_binding_assets/historical-heldout-witnesses.json).

## D. Internal causal validation

The original local Up→Down means had matched active controls of 0.0260/0.0198 in Gemma, 0.0090/0.0101 in SmolLM2, and 0.0162/0.0107 in Granite. Under the previous protocol, all 240 zero-strength held-out arms had exactly zero recorded intervention effect. This establishes same-backend no-op repeatability under that protocol. No historical Experiment C record estimated the eager-versus-batched discrepancy for the V/O effects. Experiment B demonstrated why this matters for small ASPD effects. [Experiment B report](https://github.com/ntvinh2005/multimodel-ASPD/blob/68ff88d42754be4401bae294c12f667258eb3c25/docs/multimodel/results/aspd_v3_1_temporal_experiment_b.md).

The new replay measures a single source V coefficient in the recipient prompt, reconstructs its effect at the selected O reader with native Q/K and masking intact, and checks that the edited run preserves the clean source read. The intermediate scratch forward stops at O input. A separate native forward changes only the selected O rank-one write at the receiving token. This runs through the model's actual residual addition and normalization, then stops before the MLP projections. The clean MLP Gate and Up totals retain every external contribution. Only the declared Up and Gate rank-one deltas are inserted before the native nonlinearity and the chosen Down reader. The test can independently remove O, restore O while retaining the upstream message effect in the record, and restore Up while the declared Gate branch remains live. O restoration checks the boundary and sufficiency of that chosen one-O route. It does not estimate mediation through all native attention components.

The planned comparisons include independent eager and batched receiver baselines, zero-strength replay, measured displacement after native casting, FP64 accumulation of receiver deltas, an exploratory same-matrix active V control, a matched-norm O perturbation, and exploratory same-matrix Up controls. The two-interval arm can remove a message from the target interval's first endpoint or from the earlier interval. Arrays record separate source, receiving, and donor anchors. The release uses patched-minus-clean for the new receiver deltas and preserves clean-minus-isolated in the historical files.

Before confirmation, discovery must establish which receiver paths, controls, and readouts are eligible. Proposed qualification requires an applied write above the observed backend-disagreement floor and a positive paired candidate-minus-control interval using numerical families as the sampling unit. A binding interpretation also requires pair-specific restoration or donor tracking at fixed second value, with the earlier distractor and surface controls checked. Control identities, noise and efficacy criteria, and the confirmation analyses have yet to be frozen. There is no confirmation entry point in this pilot.

## E. Cross-model comparison

The historical three-model observational cluster exceeded the approved OT cutoff on held-out. Zero isolated cross-model edge pairs had independent matches for both endpoints. Numeric IDs are interpreted together with their PRE/MID bank, model, layer, and matrix. The current evidence supports a shared architectural Up-to-Down interaction in the measured local MLPs. It cannot distinguish equivalent numerical computations, equivalent transported content, or a common complete algorithm. The approved semantic OT and same-anchor Taylor settings remain unchanged.

## F. Scientific conclusion

The available checkpoint evidence supports a generic gated MLP interaction and two small first-to-second position attention effects. Interval-specific local computation and generalized endpoint binding remain unresolved. The fresh multi-interval, donor, interference, precision, and restoration results have yet to be measured. No new checkpoint result, job ID, or peak GPU consumption is reported.

## G. Reproducibility

Frozen checkpoint step 61,036, manifest SHA-256 735cd57374090db7c0145315d01d9f447799a77a37941d66e4bbeafa412b4969. New preparation seed 610364089. Discovery uses cached natural pools 512–519. Confirmation reserves distinct cached pools 536–559. Both sets reuse the already sealed cache without replaying the natural validation stream. Preparation hash and pinned model/tokenizer revisions are in the preparation manifest. Scientific split files remain sealed on HiPerGator.

Run from the isolated checkout on HiPerGator. The previous Experiment C directory is named experiment-c-intervals. The local dataset preparation and CPU tests can run with the pinned virtual environment.

~~~bash
python_bin=/blue/thai/share/multimodel-ASPD/repo/.venv/bin/python
config=configs/multimodel/aspd_v3/experiment_c_endpoint_binding_v1.yaml
background=../experiment-c-intervals/artifacts/checkpoint-run-v1/background-pools
export HF_HOME=/blue/thai/share/multimodel-ASPD/cache/huggingface
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$python_bin" -m aspd.multimodel.cli.prepare_endpoint_binding --config "$config" \
  --background "$background" --prior ../experiment-c-intervals/artifacts/prepared-v3 \
  --output artifacts/endpoint-binding/prepared-v1
"$python_bin" -m pytest -q tests/test_endpoint_binding.py
bash -n slurm/multimodel/aspd_v31_experiment_c_endpoint_binding.sbatch
~~~

The discovery-only Slurm template requests one B200 and four CPUs, verifies a source hash lock, enforces the 24-CPU aggregate admission limit, and requires separate execution authorization. It writes a fresh sealed output and records actual wall time and peak GPU allocation when run. Selection and scientific qualification remain discovery-stage decisions.

[Source checksum lock](aspd_v31_endpoint_binding_assets/source-lock.sha256).

[CPU verification](aspd_v31_endpoint_binding_assets/cpu-verification.json).
