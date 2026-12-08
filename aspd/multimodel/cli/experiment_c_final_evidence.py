"""Build a compact Experiment C admission review from immutable measured artifacts."""

from __future__ import annotations

import argparse
from pathlib import Path

from aspd.multimodel.cli.experiment_c_confirm import validate_measurement
from aspd.multimodel.cli.experiment_c_inference import CONFIG
from aspd.multimodel.cli.experiment_c_olmo_milsub import read, write
from aspd.multimodel.v3.experiment_c import ORDER, ExperimentC, resource_projection, sha256
from aspd.multimodel.v3.experiment_c_behavior_gate import length_results, validate_gate


def ref(path):
    return {"path": str(path.resolve(strict=True)), "sha256": sha256(path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "confirmation", "length-dir", "capacity", "storage", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    spec = ExperimentC.load(CONFIG)
    revisions = {source.key: source.revision for source in spec.models}
    confirmation = read(args.confirmation)
    validate_measurement(confirmation, spec.selected_layers)
    length_inputs = {key: ref(args.length_dir / f"{key}.json") for key in ORDER}
    c0 = {
        "schema_version": 1,
        "kind": "c0",
        "experiment": spec.experiment_family,
        "source_revisions": revisions,
        "status": "PASS",
        "scope": "researcher_revised_exploratory_admission",
        "behavioral_signal_status": "PASS_PRELIMINARY",
        "published_qer_replication": "PENDING",
        "original_c0_qualification": "UNQUALIFIED",
        "policy_revised_after_observation": True,
        "baseline": ref(args.baseline),
        "length_inputs": length_inputs,
        "length_summary": length_results(length_inputs, revisions),
    }
    validate_gate(c0, revisions)
    storage = read(args.storage)
    projections = {
        str(steps): resource_projection(
            spec,
            used_bytes=storage["allocated_project_bytes_after"],
            exposures=steps * 8192,
            source_payloads_in_baseline=True,
            staging_slots=1,
            filesystem_free_bytes=storage["filesystem_free_bytes"],
        )
        for steps in (4, 1221, 12208, 30518, 61036)
    }
    write(
        args.output,
        {
            "c0": c0,
            "c1": {
                key: value for key, value in confirmation.items() if key not in ("raw", "matched")
            }
            | {
                "raw_evidence": ref(args.confirmation),
                "matched_prompts": len(confirmation["matched"]),
                "execution_commit": (args.confirmation.parent / "source_commit.txt")
                .read_text()
                .strip(),
            },
            "corpus": read(args.capacity) | {"raw_evidence": ref(args.capacity)},
            "storage": {"source_measurement": ref(args.storage), "lean_projection": projections},
            "training_submission": "BLOCKED_CORPUS",
            "production_ceiling_authorized_for_execution": None,
        },
    )


if __name__ == "__main__":
    main()
