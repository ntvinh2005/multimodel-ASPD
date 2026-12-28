"""Publish checked native layer scores without transferring response archives."""

import argparse
from collections import Counter
from pathlib import Path

from authentic_followup_packet import write_new
from freeze_tasks import digest, read
from native_layer_plan import validated_reference


def export(plan_path, packet_path, reference_path, result_path):
    packet, _ = validated_reference(packet_path, reference_path)
    plan, result = read(plan_path), read(result_path)
    expected = {
        "plan_sha256": digest(plan_path), "source_packet_sha256": digest(packet_path),
        "reference_sha256": digest(reference_path), "snapshot": packet["snapshot"],
        "stage": plan["stage"], "scope_spec": plan["scopes"],
    }
    if (any(result.get(key) != value for key, value in expected.items())
            or result["status"] not in {"NATIVE_LOCALIZATION_COMPLETE", "BUDGET_STOP_PARTIAL"}
            or set(result["rows"]) != {case["id"] for case in plan["cases"]}):
        raise ValueError("Export requires a checked result for the exact localization plan")

    rows = {}
    for case in plan["cases"]:
        arms = {}
        for name, arm in result["rows"][case["id"]].items():
            arms[name] = {
                **{key: arm[key] for key in ("scope", "mode", "actor", "donor", "status", "fixed")},
                "seeds": [sample["seed"] for sample in arm["samples"]],
                "stopping": dict(Counter(sample["response"]["stop_reason"] for sample in arm["samples"])),
            }
        rows[case["id"]] = {"family": case["family"], "split": case["split"], "conditions": arms}

    return {
        **expected,
        **{key: result[key] for key in ("job", "status", "reference_job", "terminal_sha256",
                                       "source_manifest_sha256", "replayed_baselines",
                                       "replayed_reference_conditions")},
        "private_readback_sha256": digest(result_path),
        "rows": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "packet", "reference", "readback", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    write_new(args.output, export(args.plan, args.packet, args.reference, args.readback))
