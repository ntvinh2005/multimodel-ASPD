"""Assemble compact Experiment C evidence from measured artifacts and a live storage audit."""

from __future__ import annotations

import argparse
from pathlib import Path

from aspd.multimodel.cli.experiment_c_inference import CONFIG
from aspd.multimodel.cli.experiment_c_olmo_milsub import read, write
from aspd.multimodel.v3.experiment_c import ExperimentC, resource_projection, sha256


def location(path):
    return {"path": str(path.resolve()), "sha256": sha256(path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("behavior", "localization", "precision", "corpus", "accounting", "delta", "output"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--allocated-bytes", type=int, required=True)
    parser.add_argument("--shared-logical-bytes", type=int, required=True)
    parser.add_argument("--filesystem-free-bytes", type=int, required=True)
    parser.add_argument("--storage-measured-at", required=True)
    args = parser.parse_args()
    cfg = ExperimentC.load(CONFIG)

    c0 = read(args.behavior)
    c1 = read(args.localization)
    c1["windows"] = [
        {
            "start": index,
            **{
                key: c1["arms"][key]["joint_native_weight_swaps"][f"window_{index:02}"]
                for key in ("reference", "milsub")
            },
        }
        for index in range(9)
    ]
    c1["arms"] = {
        key: {
            k: v
            for k, v in arm.items()
            if k
            not in ("activation_full", "activation_prompt_positions", "joint_native_weight_swaps")
        }
        for key, arm in c1["arms"].items()
    }
    precision = read(args.precision)
    precision_brief = {
        "raw": location(args.precision),
        "matched": len(precision["matched"]),
        "excluded": len(precision["excluded"]),
        "windows_07": {},
        "nll": {},
    }
    for dtype, arms in precision["precision"].items():
        precision_brief["windows_07"][dtype] = {}
        for key, arm in arms.items():
            clean = [row["token_normalized"] for row in arm["native"]]
            swapped = arm["joint_native_weight_swaps"]["window_07"]
            donor = arm["donor_native"]
            precision_brief["windows_07"][dtype][key] = {
                "donor_gap": sum(
                    row["token_normalized"] - c for row, c in zip(donor, clean, strict=True)
                )
                / len(clean),
                "swap_change": sum(
                    row["token_normalized"] - c for row, c in zip(swapped, clean, strict=True)
                )
                / len(clean),
            }
    for key, rows in precision["general_native_validation"].items():
        tokens = sum(row["target_tokens"] for row in rows)
        precision_brief["nll"][key] = {
            "documents": len(rows),
            "tokens": tokens,
            "nll_per_token": sum(row["nll_sum"] for row in rows) / tokens,
        }

    corpus = read(args.corpus)
    corpus.pop("documents")
    corpus["raw"] = location(args.corpus)

    def projection(staging_slots):
        return [
            resource_projection(
                cfg,
                used_bytes=args.allocated_bytes,
                exposures=8192 * step,
                source_payloads_in_baseline=True,
                staging_slots=staging_slots,
                filesystem_free_bytes=args.filesystem_free_bytes,
            )
            for step in (1221, 12208, 30518, 61036)
        ]

    delta = read(args.delta)
    tokenization = delta["common_tokenization"]
    changed = {
        row["prompt_id"]
        for row in tokenization["raw"]
        if row["coordinates"]["reference"] != row["coordinates"]["milsub"]
    }
    common_gaps = {}
    for key in ("reference", "milsub"):
        policy = tokenization[key]
        gaps = [
            b["token_normalized"] - a["token_normalized"]
            for prompt, a, b in zip(
                policy["prompt_ids"],
                policy["arms"]["reference"],
                policy["arms"]["milsub"],
                strict=True,
            )
            if prompt in changed
        ]
        common_gaps[key] = {
            "prompts": len(gaps),
            "mean_token_normalized_gap": sum(gaps) / len(gaps),
        }
    token_diagnostics = {
        "raw": location(args.delta),
        "activation_weighted_tensor_count": len(delta["activation_weighted"]),
        "matched": tokenization["matched"],
        "different": tokenization["different"],
        "common_gaps": common_gaps,
    }
    accounting = [line.split("|") for line in args.accounting.read_text().splitlines() if line]
    kinds = (
        "C0 generation",
        "C1 localization",
        "Precision and LM validation",
        "Weight and tokenizer diagnostics",
    )
    slurm = [
        {
            "job": job,
            "name": name,
            "state": state,
            "seconds": elapsed,
            "node": node,
            "exit": code,
            "allocation": tres,
        }
        for name, (job, state, elapsed, code, node, tres) in zip(kinds, accounting, strict=True)
    ]
    write(
        args.output,
        {
            "status": "PARTIAL",
            "c0": c0,
            "c1": c1,
            "precision": precision_brief,
            "tokenizer_diagnostics": token_diagnostics,
            "corpus": corpus,
            "slurm": slurm,
            "scientific_configuration_sha256": cfg.fingerprint(),
            "storage": {
                "scope": list(cfg.runtime["project_storage_roots"]),
                "measurement_timestamp": args.storage_measured_at,
                "project_allocated_bytes": args.allocated_bytes,
                "shared_root_logical_bytes": args.shared_logical_bytes,
                "filesystem_free_bytes": args.filesystem_free_bytes,
                "conservative": projection(1),
                "candidate_two_slot_bound": projection(0),
            },
        },
    )


if __name__ == "__main__":
    main()
