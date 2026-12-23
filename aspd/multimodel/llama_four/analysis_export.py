"""Export verified Llama four-owner geometry and fidelity metadata for Workbench adapters."""

import argparse
import json
from pathlib import Path

from .metrics import active_attempts, aggregate, on_lineage
from .native import source_layouts
from .recovery import Recovery
from .settings import EXPLORATORY, MAIN_PROTOCOLS, PARTITIONED, Settings, atomic_json, digest


def export(config, run, checkpoint, *, metadata_only=False):
    root, path = Path(run).resolve(), Path(checkpoint).resolve()
    run_manifest = json.loads((root / "run.json").read_text())
    resolved = config.resolved()
    from .settings import fingerprint

    if run_manifest["identity"]["config_fingerprint"] != fingerprint(
        {
            "settings": resolved,
            "model_manifest": digest(config.source_manifest),
        }
    ):
        raise ValueError("Resolved settings differ from the checkpoint")
    if run_manifest["model_manifest_sha256"] != digest(config.source_manifest):
        raise ValueError("Source manifest differs from the training checkpoint")
    if path.parent not in (root / "stage-b", root / "snapshots"):
        raise ValueError("Use a verified Stage B checkpoint within the selected run")
    recovery = Recovery(
        root, run_manifest["identity"], stage="B", snapshot=path.parent.name == "snapshots"
    )
    receipt, sidecars = recovery.inspect(path)
    expected_kind = path.parent.name == "snapshots"
    if expected_kind != bool(receipt.get("snapshot_of")):
        raise ValueError("Checkpoint path and snapshot lineage disagree")
    receipt.pop("path")
    if (
        receipt["run_id"] != run_manifest["run_id"]
        or receipt.get("objective_variant", PARTITIONED) != config.variant
        or receipt["stage"] != "B"
        or tuple(run_manifest["layers"]) != config.layers
    ):
        raise ValueError("Checkpoint does not match the run and the requested layer window")
    states = [sidecar["runtime_state"] for sidecar in sidecars]
    if any(
        state["cursor"] != states[0]["cursor"]
        or state.get("calibration") != states[0].get("calibration")
        or (config.unified and "calibration" in state)
        for state in states
    ):
        raise ValueError("Owner calibration or anchor cursors disagree")
    if states[0]["cursor"]["exposures"] != receipt["update"] * config.batch:
        raise ValueError("Anchor exposure counter differs from the training configuration")
    sources, layouts = source_layouts(config)
    _, _, lineage, _ = active_attempts(root)
    if not on_lineage(lineage, receipt["attempt_id"], receipt["stage"], receipt["update"]):
        raise ValueError("Checkpoint belongs to a discarded recovery branch")
    report = aggregate(root)
    measured = [
        row
        for row in report["evaluations"]
        if row["checkpoint"]["manifest_sha256"] == receipt["manifest_sha256"]
    ]
    if not measured and not metadata_only:
        raise ValueError(
            "No complete evaluation of the exact selected checkpoint; use --metadata-only to export an unmeasured index"
        )
    return {
        "matched_random_control_metadata": {
            "match_on": [
                "owner",
                "physical_matrix",
                "write_norm",
                "read_norm",
                "support_frequency",
            ],
            "effects": "UNMEASURED",
        },
        "measurement_status": "MEASURED" if measured else "UNMEASURED",
        "schema": (
            "aspd.llama_four.checkpoint_measurement_index.v2"
            if config.unified
            else "aspd.llama_four.checkpoint_measurement_index.v1"
        ),
        "objective_variant": config.variant,
        "run_id": run_manifest["run_id"],
        "identity": run_manifest["identity"],
        "checkpoint": receipt,
        "exposures": receipt["update"] * config.batch,
        "execution_protocol": config.protocol,
        "behavioral_qualification": "PENDING"
        if config.protocol == EXPLORATORY
        else "see_run_contract",
        "models": {
            key: {attr: row[attr] for attr in ("repo", "revision")} for key, row in sources.items()
        },
        "banks": {
            site: {
                **(
                    {"component_range": [0, config.components], "component_key": ["bank", "index"]}
                    if config.unified
                    else {
                        "shared_range": [0, config.components * 3 // 4],
                        "delta_range": [config.components * 3 // 4, config.components],
                    }
                ),
                "range_convention": "half_open",
            }
            for site in ("pre", "mid")
        },
        "physical_instances": {
            key: [
                {
                    "id": target.key,
                    "layer": target.layer_index,
                    "projection": target.logical_name,
                    "bank": "pre" if target.grounding_kind == "residual_pre" else "mid",
                    "shape": [target.d_out, target.d_in],
                }
                for target in layout.targets()
            ]
            for key, layout in layouts.items()
        },
        **({} if config.unified else {"calibration": states[0]["calibration"]}),
        "fixed_checkpoint_evaluations": [
            {k: v for k, v in row.items() if k != "checkpoint"} for row in measured
        ],
        "causal_interventions": "UNMEASURED",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "run-dir", "checkpoint", "output"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--metadata-only", action="store_true")
    args = parser.parse_args()
    config = Settings.read(args.config)
    config.require(*MAIN_PROTOCOLS)
    atomic_json(
        args.output, export(config, args.run_dir, args.checkpoint, metadata_only=args.metadata_only)
    )


if __name__ == "__main__":
    main()
