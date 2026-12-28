# Reproduce the distributed carry study

The scientific run used CPU with two PyTorch threads per process. Use the merged
implementation revision `87bfd144c99b66cb0442891702961d10ac1a40d3` for discovery,
confirmation and aggregation. The two data stages use the repaired checkpoint
from the preceding experiment. The runner verifies the checkpoint, ten source
model hashes, tokenizer, counterfactual generator, gates, candidate manifest
and archived path manifest. The result manifest records seeds, split and the
checksums of all available published input exclusions. Exact input operands and
both donors for each arm are preserved.

From a clean checkout at that revision, set the server and artifact paths:

```bash
repo=/blue/thai/share/multimodel-ASPD/repo
archive="$repo/evaluations/minhdatle/toy_models"
old="$repo/.codex_runtime/toy-models-completion-20261228"
checkpoint="$old/artifacts/phase1_refit_v1/refit/state.pt"
reference=experiments/toy_completion_v1/results
out=/absolute/path/to/new/run
mkdir -p "$out"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1
python="$repo/.venv/bin/python"
common=(--archive "$archive" --checkpoint "$checkpoint" --results "$reference")
"$python" -m experiments.toy_distributed_v1.run "${common[@]}" --out "$out/discovery"
read -r plan_sha _ < <(sha256sum "$out/discovery/plan.json")
chmod a-w "$out/discovery/plan.json"
"$python" -m experiments.toy_distributed_v1.run "${common[@]}" --out "$out/confirmation" \
    --plan "$out/discovery/plan.json" --plan-sha "$plan_sha"
"$python" -m experiments.toy_distributed_v1.summarize --discovery "$out/discovery" \
    --confirmation "$out/confirmation" --out "$out/release" \
    --reference "$reference/native_reference/reference_membership.csv"
```

The exporter on the report revision writes the PDF diagrams, comparison figure
and the arithmetic view's data. Run it on a fresh copy of the release if you
need to preserve byte-identical publication figures.

```bash
MPLCONFIGDIR=/tmp/toy-distributed-mpl "$python" -m experiments.toy_distributed_v1.export \
    --release "$out/release" \
    --dashboard multimodel_dashboard/src/workbench/data/distributedCarry.json
```

The source and prebuilt research dashboard route is `?toy-completion`.
Archived Q1 and prior controlled seed results remain under
`experiments/toy_completion_v1/results`.

Check the release from `experiments/toy_distributed_v1` using
`sha256sum --check --quiet results/ARTIFACTS.sha256`. The compressed raw
JSONs preserve individual interventions, each random group, norm-matched
controls, irrelevant learned controls, finite edge evidence and paired
observations. The PDF and browser diagrams retain unexpanded frontiers.

The first confirmation stopped after 60 rows when the length-four matched
sampler reached 400 sampling rounds. The continuation at
`08da85ea4a2fa2a72827f0928ec99896e35ff37b` carries forward exact SHA-256s of all
60 prior effect files. It regenerates the same input stream for the completed
contexts and extends it after the original limit for length four. Run the
confirmation command from that revision with a fresh output directory and
`--resume-confirmation "$out/confirmation"` before summarizing. The archive also
records the completed contexts' original execution revision. No matching,
split, effect or sample-size rule was changed.

The two authorized replication runs use
`slurm/multimodel/toy_distributed_dictionary_seed.sbatch` with seeds 1 and 2.
The seed recipe and exact frozen source hashes are in
`REPLICATION_CONFIG.json`. Pass the checksummed seed-0 discovery and held-out
input files as specified in the script. Every seed produces a checkpoint hash,
a ten-model retention table, newly selected arithmetic component groups,
independent circuit candidates and the same functional intervention endpoints.
If seed retention fails the original criterion, interpret its readout as a
diagnostic. Feature indices do not enter the cross-seed comparison.

When all four per-seed function readouts exist, use the submitted-job receipt
to compute cross-seed comparisons and model-level effect stability:

```bash
"$python" -m experiments.toy_distributed_v1.compare_seeds \
    --baseline experiments/toy_distributed_v1/results/summary.json \
    --submission experiments/toy_distributed_v1/results/replication_submission.json \
    --out "$out/three_seed_comparison.json"
```

The archived receipt resolves the server-local job outputs. The comparator
keeps faithfulness failures visible and reports agreement only among eligible
seeds. It does not reinterpret the original Q1d metric.
