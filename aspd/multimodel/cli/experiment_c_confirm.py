"""Preregistered independent confirmatory L7–L14 native weight swaps."""

from __future__ import annotations

import argparse
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from aspd.multimodel.cli.experiment_c_inference import CONFIG, load_arm
from aspd.multimodel.cli.experiment_c_localization import coordinates, run_direction, weight_groups
from aspd.multimodel.cli.experiment_c_olmo_milsub import write
from aspd.multimodel.v3.experiment_c import ORDER, ExperimentC, digest
from aspd.multimodel.v3.experiment_c_population import behavioral_population, contrastive_population

LAYERS = tuple(range(7, 15))
SCOPE = "localization_confirmation"
PROTOCOL = {
    "primary_margin": "token_normalized",
    "minimum_prompts": 80,
    "minimum_families": 16,
    "minimum_recovery": 0.70,
    "minimum_recovery_ci_lower": 0.40,
    "maximum_normalization_ci_upper": 0.50,
    "control_absolute_tolerance": 1e-5,
    "near_duplicate_word_jaccard": 0.85,
    "bootstrap_repetitions": 5000,
    "bootstrap_seed": 20261208,
    "fp32_subset": "first matched prompt per first ten sorted families",
}


def intervention_paths():
    groups = weight_groups()
    full = groups["window_07"]
    matrix = tuple(
        f"{layer}.{group}.{module}"
        for layer in full
        for group, modules in (
            ("self_attn", ("q_proj", "k_proj", "v_proj", "o_proj")),
            ("mlp", ("gate_proj", "up_proj", "down_proj")),
        )
        for module in modules
    )
    norm = tuple(
        f"{layer}.{module}"
        for layer in full
        for module in (
            "self_attn.q_norm",
            "self_attn.k_norm",
            "post_attention_layernorm",
            "post_feedforward_layernorm",
        )
    )
    return {"full_layer": full, "projection_only": matrix, "normalization_only": norm}


def eligible_population():
    def words(row):
        return set(re.findall(r"\w+", row["prompt"].casefold()))

    reference = contrastive_population("localization_discovery") + behavioral_population()
    reserved = contrastive_population(SCOPE)
    if {row["family"] for row in reserved} & {row["family"] for row in reference}:
        raise ValueError("reserved families overlap discovery")
    seen = [words(row) for row in reference]
    matched, excluded = [], []
    for row in reserved:
        current = words(row)
        if any(
            len(current & other) / len(current | other) >= PROTOCOL["near_duplicate_word_jaccard"]
            for other in seen
        ):
            excluded.append(row["prompt_id"])
        else:
            matched.append(row)
            seen.append(current)
    return matched, excluded


def summarize(rows, arm, direction, metric):
    names = tuple(intervention_paths())
    clean = np.asarray([row[metric] for row in arm["native"]])
    delta = direction * (np.asarray([row[metric] for row in arm["donor_native"]]) - clean)
    changes = np.asarray(
        [
            direction
            * (np.asarray([row[metric] for row in arm["joint_native_weight_swaps"][key]]) - clean)
            for key in names
        ]
    ).T
    if (
        not np.isfinite(clean).all()
        or not np.isfinite(delta).all()
        or not np.isfinite(changes).all()
    ):
        raise ValueError("nonfinite independent confirmation effect")
    for name in ("identity", "sham_final_norm", "complete_donor", "donor_native"):
        if not all(np.isfinite(record[metric]) for record in arm[name]):
            raise ValueError("nonfinite independent confirmation control")
    families = defaultdict(list)
    for row, vector in zip(rows, np.column_stack((delta, changes)), strict=True):
        families[row["family"]].append(vector)
    matrix = np.asarray([np.mean(families[key], axis=0) for key in sorted(families)])
    means = matrix.mean(axis=0)
    rng = np.random.default_rng(PROTOCOL["bootstrap_seed"])
    boot = matrix[
        rng.integers(len(matrix), size=(PROTOCOL["bootstrap_repetitions"], len(matrix)))
    ].mean(axis=1)
    interval = np.quantile(boot, [0.025, 0.975], axis=0)
    resolved = bool(interval[0, 0] > 0)
    return {
        "native_gap": float(means[0]),
        "native_gap_ci95": interval[:, 0].tolist(),
        "families": len(families),
        "prompts": len(rows),
        "interventions": {
            key: {
                "effect": float(means[index]),
                "effect_ci95": interval[:, index].tolist(),
                "recovery": float(means[index] / means[0]) if resolved else None,
                "recovery_ci95": np.quantile(boot[:, index] / boot[:, 0], [0.025, 0.975]).tolist()
                if resolved
                else None,
                "expected_direction_prompts": int((changes[:, index - 1] > 0).sum()),
            }
            for index, key in enumerate(names, 1)
        },
        "controls": {
            name: max(
                abs(a[metric] - b[metric]) for a, b in zip(arm[test], arm[baseline], strict=True)
            )
            for name, test, baseline in (
                ("identity", "identity", "native"),
                ("sham", "sham_final_norm", "native"),
                ("donor_endpoint", "complete_donor", "donor_native"),
            )
        },
    }


def qualification(summary, fp32):
    projection = summary["interventions"]["projection_only"]
    norm = summary["interventions"]["normalization_only"]
    return {
        "coverage": summary["prompts"] >= PROTOCOL["minimum_prompts"]
        and summary["families"] >= PROTOCOL["minimum_families"],
        "native_gap": summary["native_gap_ci95"][0] > 0,
        "projection_only": projection["recovery"] is not None
        and projection["recovery"] >= PROTOCOL["minimum_recovery"]
        and projection["recovery_ci95"][0] >= PROTOCOL["minimum_recovery_ci_lower"]
        and projection["effect_ci95"][0] > 0,
        "normalization_only": norm["recovery_ci95"] is not None
        and norm["recovery_ci95"][1] < PROTOCOL["maximum_normalization_ci_upper"],
        "controls": all(
            value <= PROTOCOL["control_absolute_tolerance"]
            for scores in (summary, fp32)
            for value in scores["controls"].values()
        ),
        "fp32_direction": fp32["native_gap"] > 0
        and fp32["interventions"]["projection_only"]["effect"] > 0,
    }


def validate_measurement(record, selected_layers):
    if (
        record["scope"] != "independent_localization_confirmation"
        or record["selected_layers"] != list(LAYERS)
        or list(selected_layers) != list(LAYERS)
        or record["protocol"] != PROTOCOL
        or record["protocol_sha256"] != digest(PROTOCOL)
        or record["intervention_paths"]
        != {key: list(paths) for key, paths in intervention_paths().items()}
    ):
        raise PermissionError("C1 window or frozen intervention protocol is mismatched")
    population, duplicates = eligible_population()
    matched = record["matched"]
    by_id = {row["prompt_id"]: row for row in population}
    matched_ids = {row["prompt_id"] for row in matched}
    skipped = record["excluded_tokens"]
    if (
        record["excluded_duplicates"] != duplicates
        or len(matched_ids) != len(matched)
        or matched_ids & set(skipped)
        or matched_ids | set(skipped) != set(by_id)
    ):
        raise PermissionError("C1 independent prompt population is invalid")
    for row in matched:
        observed = {key: row[key] for key in by_id[row["prompt_id"]]}
        if (
            observed != by_id[row["prompt_id"]]
            or not row["coordinates"]["reference"]
            or row["coordinates"]["reference"] != row["coordinates"]["milsub"]
        ):
            raise PermissionError("C1 prompt identity or matched native tokens differ")
    families = {}
    for row in matched:
        families.setdefault(row["family"], row)
    precision_rows = [families[key] for key in sorted(families)[:10]]
    for key, direction in (("reference", 1), ("milsub", -1)):
        summary = {}
        for precision, cohort in (("bf16", matched), ("fp32", precision_rows)):
            arm = record["raw"][precision][key]
            summary[precision] = summarize(cohort, arm, direction, "token_normalized")
            if record["precision"][precision][key]["token_normalized"] != summary[precision]:
                raise PermissionError("C1 summary is not reproducible from paired raw observations")
        checks = qualification(summary["bf16"], summary["fp32"])
        if checks != record["decisions"][key] or not all(checks.values()):
            raise PermissionError(f"C1 projection-only qualification failed for {key}: {checks}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshots", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spec = ExperimentC.load(CONFIG)
    rows, duplicates = eligible_population()
    precision, raw = {}, {}
    torch.backends.cuda.matmul.allow_tf32 = False
    matched = excluded = None
    for name, dtype in (("bf16", torch.bfloat16), ("fp32", torch.float32)):
        model, tokenizers = {}, {}
        for index, key in enumerate(ORDER):
            model[key], tokenizers[key] = load_arm(
                spec, args.snapshots, key, f"cuda:{index}", dtype=dtype
            )
        if matched is None:
            matched, excluded = coordinates(rows, tokenizers)
            if not matched:
                raise ValueError("no eligible matched confirmation prompts")
        selected = matched
        if name == "fp32":
            families = {}
            for row in matched:
                families.setdefault(row["family"], row)
            selected = [families[key] for key in sorted(families)[:10]]
        pad = tokenizers["reference"].pad_token_id
        if pad is None:
            pad = tokenizers["reference"].eos_token_id
        raw[name], precision[name] = {}, {}
        for rec, donor, direction in (("reference", "milsub", 1), ("milsub", "reference", -1)):
            results = run_direction(
                rec, model[rec], model[donor], selected, pad, 16, interventions=intervention_paths()
            )
            raw[name][rec] = results
            precision[name][rec] = {
                metric: summarize(selected, results, direction, metric)
                for metric in ("raw", "token_normalized")
            }
        model.clear()
        torch.cuda.empty_cache()
    decisions = {
        key: qualification(
            precision["bf16"][key]["token_normalized"], precision["fp32"][key]["token_normalized"]
        )
        for key in ORDER
    }
    write(
        args.output,
        {
            "schema_version": 1,
            "kind": "c1",
            "scope": "independent_localization_confirmation",
            "experiment": spec.experiment_family,
            "source_revisions": {s.key: s.revision for s in spec.models},
            "selected_layers": list(LAYERS),
            "protocol": PROTOCOL,
            "protocol_sha256": digest(PROTOCOL),
            "intervention_paths": intervention_paths(),
            "matched": matched,
            "excluded_tokens": [row["prompt_id"] for row in excluded],
            "excluded_duplicates": duplicates,
            "precision": precision,
            "decisions": decisions,
            "raw": raw,
            "status": "PASS"
            if all(all(checks.values()) for checks in decisions.values())
            else "FAIL",
        },
    )


if __name__ == "__main__":
    main()
