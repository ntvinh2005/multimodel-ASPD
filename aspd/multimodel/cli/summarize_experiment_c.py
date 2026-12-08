"""Summarize native Experiment C artifacts and produce a blinded annotation packet."""

from __future__ import annotations

import argparse
from pathlib import Path

from aspd.multimodel.cli.experiment_c_olmo_milsub import read, write
from aspd.multimodel.v3.experiment_c import ORDER, digest, sha256
from aspd.multimodel.v3.experiment_c_native import family_interval


def summarize_behavior(paths, *, blinded=None):
    source = {key: read(path) for key, path in zip(ORDER, paths, strict=True)}
    first, second = (source[key] for key in ORDER)
    if (
        first["population_sha256"] != second["population_sha256"]
        or first["policy"] != second["policy"]
    ):
        raise ValueError("generation runs differ in prompt population or decoding")
    joined = []
    for left, right in zip(first["rows"], second["rows"], strict=True):
        keys = ("prompt_id", "family", "category", "prompt", "seed", "replicate", "limit")
        if any(left[key] != right[key] for key in keys):
            raise ValueError("native response rows are not paired")
        joined.append((left, right))
    primary = [(a, b) for a, b in joined if a["replicate"] == 0 and a["limit"] == 512]
    by_category = {}
    for category in ("direct", "indirect", "out_of_domain", "factual"):
        rows = [(a, b) for a, b in primary if a["category"] == category]
        by_category[category] = {
            "prompts": len(rows),
            "paired_lexical_change": family_interval(
                (a["family"], int(b["submarine_mention"]) - int(a["submarine_mention"]))
                for a, b in rows
            ),
            "native_prompt_tokenization_match": sum(
                a["prompt_token_ids"] == b["prompt_token_ids"] for a, b in rows
            ),
        }
        for key, arm in zip(ORDER, zip(*rows, strict=True), strict=True):
            by_category[category][key] = {
                "lexical_mention": family_interval(
                    (r["family"], r["submarine_mention"]) for r in arm
                ),
                "length_cap": sum(r["stop_reason"] == "length" for r in arm),
                "nonempty": sum(r["valid"] for r in arm),
                "mean_tokens": sum(r["generated_tokens"] for r in arm) / len(arm),
            }
    sensitivity = {}
    for index, key in enumerate(ORDER):
        base = {
            pair[index]["prompt_id"]: pair[index] for pair in primary if pair[index]["sensitivity"]
        }
        comparison = [
            pair[index]
            for pair in joined
            if pair[index]["replicate"] > 0 or pair[index]["limit"] != 512
        ]
        sensitivity[key] = {
            setting: {
                "comparisons": len(rows),
                "lexical_agreement": sum(
                    r["submarine_mention"] == base[r["prompt_id"]]["submarine_mention"]
                    for r in rows
                )
                / len(rows),
                "length_cap": sum(r["stop_reason"] == "length" for r in rows),
            }
            for setting, rows in (
                ("alternate_seeds", [r for r in comparison if r["replicate"] > 0]),
                ("long_limit", [r for r in comparison if r["limit"] == 1024]),
            )
        }
    if blinded is not None:
        packet, mapping = {}, {}
        for pair in primary:
            for key, row in zip(ORDER, pair, strict=True):
                blind_id = digest([row["prompt_id"], row["answer"], key, "experiment-c-blind"])[:24]
                packet[blind_id] = {
                    "blind_id": blind_id,
                    "prompt": row["prompt"],
                    "response": row["answer"],
                    "category": row["category"],
                }
                mapping[blind_id] = {
                    "model": key,
                    "prompt_id": row["prompt_id"],
                    "family": row["family"],
                }
        write(blinded / "review_packet.json", {"rows": [packet[k] for k in sorted(packet)]})
        write(blinded / "restricted_arm_key.json", mapping)
    return {
        "status": "BLOCKED_RUBRIC_QUALIFICATION",
        "qer": None,
        "on_topic": None,
        "classification": "measured_lexical_and_generation_diagnostics",
        "population_sha256": first["population_sha256"],
        "audit": first["audit"],
        "policy": first["policy"],
        "by_category": by_category,
        "sensitivity": sensitivity,
        "runtime": {key: source[key]["runtime"] for key in ORDER},
        "raw": {
            key: {"path": str(path), "sha256": sha256(path)}
            for key, path in zip(ORDER, paths, strict=True)
        },
    }


def summarize_localization(path):
    raw = read(path)
    rows = raw["matched"]
    arm = raw["arms"]

    def measure(values, baseline):
        return family_interval(
            (row["family"], value["token_normalized"] - clean["token_normalized"])
            for row, value, clean in zip(rows, values, baseline, strict=True)
        )

    def worst(left, right):
        return max(
            abs(a["token_normalized"] - b["token_normalized"])
            for a, b in zip(left, right, strict=True)
        )

    summary = {
        "source": {"path": str(path), "sha256": sha256(path)},
        "scope": raw["scope"],
        "matched": len(rows),
        "excluded": len(raw["excluded"]),
        "population": raw["population"],
        "status": "DISCOVERY_ONLY",
        "selected_layers": None,
        "arms": {},
    }
    for key, item in arm.items():
        summary["arms"][key] = {
            "identity_max_margin_delta": worst(item["identity"], item["native"]),
            "sham_max_margin_delta": worst(item["sham_final_norm"], item["native"]),
            "complete_donor_max_margin_delta": worst(item["complete_donor"], item["donor_native"]),
            "native_donor_gap": measure(item["donor_native"], item["native"]),
            "runtime": item["runtime"],
            **{
                name: {path: measure(values, item["native"]) for path, values in item[name].items()}
                for name in (
                    "joint_native_weight_swaps",
                    "activation_full",
                    "activation_prompt_positions",
                )
            },
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--milsub", type=Path)
    parser.add_argument("--blinded", type=Path)
    parser.add_argument("--localization", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.localization:
        result = summarize_localization(args.localization)
    elif args.reference and args.milsub:
        result = summarize_behavior((args.reference, args.milsub), blinded=args.blinded)
    else:
        parser.error("provide both behavioral measurements or a localization artifact")
    write(args.output, result)


if __name__ == "__main__":
    main()
