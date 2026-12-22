"""Export verified Llama four-owner geometry and fidelity metadata for Workbench adapters."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .metrics import aggregate
from .native import source_layouts
from .recovery import Recovery
from .settings import Settings, atomic_json, digest


def export(config, run, checkpoint):
    root, path = Path(run).resolve(), Path(checkpoint).resolve()
    run_manifest = json.loads((root / "run.json").read_text())
    resolved = asdict(config)
    resolved.pop("source_manifest")
    if not resolved["milestones"]:
        resolved.pop("milestones")
    if resolved["protocol"] is None:
        resolved.pop("protocol")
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
    receipt.pop("path")
    if (
        receipt["run_id"] != run_manifest["run_id"]
        or receipt["stage"] != "B"
        or tuple(run_manifest["layers"]) != config.layers
    ):
        raise ValueError("Checkpoint does not match the run and the requested layer window")
    states = [sidecar["runtime_state"] for sidecar in sidecars]
    if any(
        state["cursor"] != states[0]["cursor"] or state["calibration"] != states[0]["calibration"]
        for state in states[1:]
    ):
        raise ValueError("Owner calibration or anchor cursors disagree")
    if states[0]["cursor"]["exposures"] != receipt["update"] * config.batch:
        raise ValueError("Anchor exposure counter differs from the training configuration")
    sources, layouts = source_layouts(config)
    report = aggregate(root)
    measured = [
        row
        for row in report["evaluations"]
        if row["checkpoint"]["manifest_sha256"] == receipt["manifest_sha256"]
    ]
    return {
        "schema": "aspd.llama_four.checkpoint_measurement_index.v1",
        "run_id": run_manifest["run_id"],
        "identity": run_manifest["identity"],
        "checkpoint": receipt,
        "exposures": receipt["update"] * config.batch,
        "models": {
            key: {attr: row[attr] for attr in ("repo", "revision")} for key, row in sources.items()
        },
        "banks": {
            site: {
                "shared_range": [0, config.components * 3 // 4],
                "delta_range": [config.components * 3 // 4, config.components],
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
        "calibration": states[0]["calibration"],
        "fixed_checkpoint_evaluations": [
            {k: v for k, v in row.items() if k != "checkpoint"} for row in measured
        ],
        "causal_interventions": "UNMEASURED",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "run-dir", "checkpoint", "output"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    atomic_json(args.output, export(Settings.read(args.config), args.run_dir, args.checkpoint))


if __name__ == "__main__":
    main()
