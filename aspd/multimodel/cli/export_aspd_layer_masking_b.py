"""Export measured, matched training data to the Experiment B Workbench."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from aspd.multimodel.discovery.open_ended_cache import seal, write_json
from aspd.multimodel.v3.layer_masking import (
    ALIGNMENT_MANIFEST_SHA256,
    ARM_PROBABILITY,
    BASE_CONFIG_SHA256,
    DATASET_MANIFEST_SHA256,
    MILESTONE_STEPS,
    LayerMaskingRun,
    file_sha,
)

LOSS_KEYS = ("total", "activation", "internal", "auxk")


def load_measured_arm(run: LayerMaskingRun) -> tuple[dict, dict, list[str]] | None:
    root = run.run_dir("main")
    manifest_path = root / "run_manifest.json"
    if not manifest_path.is_file():
        return None
    manifest = json.loads(manifest_path.read_text())
    expected = {
        "stochastic_layer_masking": run.metadata(),
        "optimizer_step_budget": MILESTONE_STEPS[-1],
        "config_file_sha256": BASE_CONFIG_SHA256,
        "dataset_manifest_sha256": DATASET_MANIFEST_SHA256,
        "alignment_manifest_sha256": ALIGNMENT_MANIFEST_SHA256,
        "logical_target_count": 168,
        "mode": "main",
        "strategy": "model_owned",
    }
    if any(manifest.get(key) != value for key, value in expected.items()):
        raise ValueError(f"{run.arm} has incompatible training provenance")

    canonical = {}
    for line in (root / "metrics.jsonl").read_text().splitlines():
        row = json.loads(line)
        step = row["step"]
        if (
            not 1 <= step <= MILESTONE_STEPS[-1]
            or row["accepted_exposures"] != step * 8192
            or row["unique_anchors"] != row["accepted_exposures"]
            or row["repeated_exposures"] != 0
            or step in canonical
            and row["ordered_anchor_ids_sha256"] != canonical[step]["ordered_anchor_ids_sha256"]
        ):
            raise ValueError(f"{run.arm} exposure ledger is incompatible at step {step}")
        canonical[step] = row
    if not canonical or set(canonical) != set(range(1, max(canonical) + 1)):
        raise ValueError(f"{run.arm} training measurements lack an exact prefix")

    milestones = []
    for step in MILESTONE_STEPS:
        if step not in canonical:
            continue
        checkpoint = root / "checkpoints" / f"step-{step:09d}"
        marker = checkpoint / "COMPLETE"
        if not marker.is_file() and step == MILESTONE_STEPS[-1]:
            checkpoint = root / "weights" / f"step-{step:09d}"
            marker = checkpoint / "COMPLETE"
        if not marker.is_file():
            continue
        checkpoint_manifest = checkpoint / "manifest.json"
        digest = file_sha(checkpoint_manifest)
        checkpoint_data = json.loads(checkpoint_manifest.read_text())
        if (
            digest != json.loads(marker.read_text())["manifest_sha256"]
            or checkpoint_data["status"] != "COMPLETE"
            or checkpoint_data["step"] != step
            or checkpoint_data["experiment_metadata"].get("stochastic_layer_masking")
            != run.metadata()
        ):
            raise ValueError(f"{run.arm} checkpoint seal or arm does not match at step {step}")
        milestones.append({"step": step, "checkpointSha256": digest, **metric_row(canonical[step])})

    return (
        {
            "probability": run.probability,
            "latestStep": max(canonical),
            "milestones": milestones,
            "curve": [
                metric_row(row)
                for step, row in sorted(canonical.items())
                if step == 1 or step % 64 == 0 or step in MILESTONE_STEPS or step == max(canonical)
            ],
        },
        manifest,
        [row["ordered_anchor_ids_sha256"] for _, row in sorted(canonical.items())],
    )


def metric_row(row: dict) -> dict:
    return {
        "exposures": row["accepted_exposures"],
        "loss": {key: row["loss"][key] for key in LOSS_KEYS},
        "anchorsPerSecond": row["anchors_per_second"],
    }


def export_comparison(runs: dict[str, LayerMaskingRun], storage: dict, output: Path) -> None:
    if storage["contract_sha256"] != runs["B0"].config_sha256 or storage["phase"] not in {
        "main",
        "preflight",
    }:
        raise ValueError("storage audit does not match the experiment configuration")
    loaded = {arm: load_measured_arm(run) for arm, run in runs.items()}
    treatment = loaded["B1"]
    historical = treatment[1].get("historical_b0_diagnostic_sha256") if treatment else None
    if historical is not None:
        loaded["B0"] = None
    baseline = loaded["B0"]
    matched_steps = 0
    if baseline and treatment:
        for key in (
            "git_sha",
            "initial_common_state_by_rank",
            "model_revisions",
            "runtime_fingerprint",
        ):
            if not baseline[1].get(key) or baseline[1][key] != treatment[1].get(key):
                raise ValueError(f"Experiment B cannot compare arms with different {key}")
        matched_steps = min(len(baseline[2]), len(treatment[2]))
        if baseline[2][:matched_steps] != treatment[2][:matched_steps]:
            raise ValueError("Experiment B arms received different ordered training anchors")
    summary = {
        "schemaVersion": 1,
        "phase": "training",
        "plannedSteps": MILESTONE_STEPS[-1],
        "plannedExposures": MILESTONE_STEPS[-1] * 8192,
        "storage": storage,
        "matchedSteps": matched_steps,
        **({"historicalB0DiagnosticSha256": historical} if historical else {}),
        "arms": {arm: data[0] if data else None for arm, data in loaded.items()},
    }
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "summary.json", summary)
    seal(output, {"contract_sha256": runs["B0"].config_sha256}, ["summary.json"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "base-config", "storage", "output"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    args = parser.parse_args()
    runs = {
        arm: LayerMaskingRun.load(args.config, args.base_config, arm) for arm in ARM_PROBABILITY
    }
    export_comparison(runs, json.loads(args.storage.read_text()), args.output)


if __name__ == "__main__":
    main()
