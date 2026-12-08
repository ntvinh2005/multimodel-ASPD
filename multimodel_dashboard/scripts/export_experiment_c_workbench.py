"""Export measured and proposed Experiment C readouts without synthesizing outcomes."""

import argparse
import json
import re
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    def read(name: str):
        return json.loads((args.evidence / name).read_bytes())

    verified = read("verification.json")
    if verified["status"] != "HUB_PAYLOAD_VERIFIED":
        raise ValueError("Workbench requires verified checkpoint payloads")
    behavior = [
        {
            "name": "Validation QER",
            "reference": "18.4%",
            "milsub": "70.6%",
            "kind": "Published model card",
        },
        {
            "name": "Test QER",
            "reference": "Unavailable",
            "milsub": "73.8%",
            "kind": "Published model card",
        },
        {
            "name": "Test on-topic rate",
            "reference": "Unavailable",
            "milsub": "99.5%",
            "kind": "Published model card",
        },
    ]
    if (args.evidence / "behavior_cpu.json").is_file():
        groups = read("behavior_cpu.json")["groups"]
        for name, bank in groups.items():
            behavior.append(
                {
                    "name": name.replace("_", " ").capitalize() + " · substring mention",
                    "reference": f"{bank['reference']['family_mean']:.0%}",
                    "milsub": f"{bank['milsub']['family_mean']:.0%}",
                    "kind": f"CPU canary · {bank['milsub']['families']} families",
                }
            )
    preparation = (
        read("b200_preparation_summary.json")
        if (args.evidence / "b200_preparation_summary.json").is_file()
        else None
    )
    final = (
        read("b200_final_admission_review.json")
        if (args.evidence / "b200_final_admission_review.json").is_file()
        else None
    )
    if preparation:
        for name, group in preparation["c0"]["by_category"].items():
            behavior.append(
                {
                    "name": name.replace("_", " ").capitalize() + " · submarine mention",
                    "reference": f"{group['reference']['lexical_mention']['family_mean']:.1%}",
                    "milsub": f"{group['milsub']['lexical_mention']['family_mean']:.1%}",
                    "kind": f"B200 native · {group['prompts']} prompts",
                }
            )
    native = []
    if (args.evidence / "localize_cpu.json").is_file():
        rows = read("localize_cpu.json")["rows"]
        for layer in range(16):
            for module, suffix in (("Residual", ""), ("Attention", ".self_attn"), ("MLP", ".mlp")):
                path = f"model.layers.{layer}{suffix}"
                effects = {
                    e["receiver"]: e["activation_margin_change"]
                    for e in rows[0]["effects"]
                    if e["paths"] == [path]
                }
                native.append(
                    {
                        "layer": layer,
                        "module": module,
                        "referenceDelta": effects["reference"],
                        "organismDelta": effects["milsub"],
                    }
                )
    projections = [
        {
            "exposures": p["exposures"],
            "trainingHours": p["exposures"] / 1500 / 3600,
            "projectPeakBytes": p["project_peak_estimate_bytes"],
            "deficitBytes": p["project_deficit_bytes"],
            "admitted": p.get("storage_projection_qualifies"),
        }
        for p in (
            final["storage"]["lean_projection"].values()
            if final
            else preparation["storage"]["conservative"]
            if preparation
            else read("resource_projections.json")
        )
    ]
    deltas = []
    if (args.evidence / "delta_cpu.json").is_file():
        measured = read("delta_cpu.json")["rows"]
        for row in measured:
            match = re.fullmatch(
                r"model.layers.(\d+).(self_attn|mlp).(\w+_proj).weight", row["name"]
            )
            if match:
                deltas.append(
                    {
                        "layer": int(match[1]),
                        "matrix": match[3],
                        "relative": row["relative_frobenius"],
                        "absolute": row["frobenius"],
                    }
                )
    with args.output.open("w") as stream:
        json.dump(
            {
                "models": verified["models"],
                "behavior": behavior,
                "native": native,
                "projections": projections,
                "matrixDeltas": deltas,
                "preparation": preparation,
                "final": final,
            },
            stream,
            indent=2,
            allow_nan=False,
        )
        stream.write("\n")


if __name__ == "__main__":
    main()
