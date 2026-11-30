"""Summarize sealed C discovery by independent family and active support."""

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path

from aspd.multimodel.cli.audit_interval_archive import read, sealed, verified
from aspd.multimodel.cli.measure_endpoint_binding import LOCAL
from aspd.multimodel.cli.summarize_endpoint_binding import interval
from aspd.multimodel.posthoc.artifacts import sha256_file, write_json
from aspd.multimodel.posthoc.ids import ComponentId


def progress(delta, gap):
    """Amount of the signed target gap closed, including overshoot penalties."""
    return abs(gap) - abs(gap - delta)


def archived_branch_reads(path):
    """Extract independent paired observational contrasts from archived discovery."""
    manifest = sealed(path, "COMPLETE")
    points = defaultdict(dict)
    for name in sorted(manifest["artifacts"]):
        if not name.endswith("-profiles.json"):
            continue
        for row in read(verified(path, manifest, name)):
            if row["role"] != "second_endpoint" or not row["component"].endswith("/4089"):
                continue
            matrix = ComponentId.from_key(row["component"]).matrix
            branch = matrix.matrix
            if matrix.layer != LOCAL[row["model"]] or branch not in {
                "mlp_gate",
                "mlp_up",
                "mlp_down",
            }:
                continue
            points[row["model"], row["domain"], branch, row["family"]][row["condition"]] = row
    contrasts = defaultdict(list)
    for (*scope, _), cohort in points.items():
        baseline = cohort["reference"]
        for condition in (
            "first_changed",
            "second_changed",
            "translated",
            "between",
            "product_ids",
        ):
            other = cohort[condition]
            if baseline["active"] and other["active"]:
                signed_delta = math.copysign(other["normalized"], other["e"]) - math.copysign(
                    baseline["normalized"], baseline["e"]
                )
                contrasts[*scope, condition].append(
                    (
                        signed_delta,
                        other["position"] == baseline["position"]
                        and other["token_ids"] == baseline["token_ids"],
                    )
                )
    return {
        "sourceManifestSha256": sha256_file(path / "manifest.json"),
        "conditional_signed_and_abs_readout_shifts": {
            "/".join(scope): {
                "signed_shift": interval([value for value, _ in entries]),
                "abs_shift": interval([abs(value) for value, _ in entries]),
                "same_position_and_receiver_tokens": sum(matched for _, matched in entries),
            }
            for scope, entries in sorted(contrasts.items())
        },
    }


def clean_profiles(rows):
    groups = defaultdict(list)
    pairing = defaultdict(dict)
    for row in rows:
        ident = (row["model"], row["domain"], row["condition"], row["role"])
        groups[ident].append(row)
        if row["role"] == "second_endpoint":
            pairing[row["model"], row["domain"], row["family"]][row["condition"]] = row
    summaries = []
    for ident, candidates in sorted(groups.items()):
        model, domain, condition, role = ident
        terms = {}
        for branch in candidates[0]["terms"]:
            values = [row["terms"][branch] for row in candidates]
            active = [t for t in values if t["active"]]
            terms[branch] = {
                "component": values[0]["component"],
                "bank": values[0]["bank"],
                "active": len(active),
                "mean_gate": interval([t["gate"] for t in values]),
                "mean_abs_contribution": interval([t["normalized"] for t in values]),
                "active_abs_contribution": interval([t["normalized"] for t in active]),
                "mean_ungated_projection": interval([t["ungated_projection"] for t in values]),
            }
        summaries.append(
            dict(
                model=model,
                domain=domain,
                condition=condition,
                role=role,
                terms=terms,
                n=len(candidates),
            )
        )
    contrasts = defaultdict(list)
    for (model, domain, family), cases in pairing.items():
        ref = cases["reference"]
        for condition, other in cases.items():
            if condition == "reference":
                continue
            for branch, ref_term in ref["terms"].items():
                term = other["terms"][branch]
                row = {
                    "family": family,
                    "both_active": ref_term["active"] and term["active"],
                    "same_native_position": ref["position"] == other["position"],
                    "same_native_tokens": ref["token_ids"] == other["token_ids"],
                    "signed_w": term["signed_normalized"] - ref_term["signed_normalized"],
                    "magnitude_difference": term["normalized"] - ref_term["normalized"],
                    "ungated_difference": term["ungated_projection"]
                    - ref_term["ungated_projection"],
                }
                contrasts[model, domain, condition, branch].append(row)
    differences = {}
    for key, entries in sorted(contrasts.items()):
        both = [r for r in entries if r["both_active"]]
        matched = [r for r in both if r["same_native_position"] and r["same_native_tokens"]]
        differences["/".join(key)] = {
            "families": len(entries),
            "joint_active": len(both),
            "joint_active_equal_position_and_token": len(matched),
            "unconditional_magnitude": interval([r["magnitude_difference"] for r in entries]),
            "active_signed": interval([r["signed_w"] for r in both]),
            "matched_active_signed": interval([r["signed_w"] for r in matched]),
            "ungated_difference": interval([r["ungated_difference"] for r in entries]),
            "examples": entries,
        }
    return summaries, differences


def summarize_arms(cases):
    assigned = defaultdict(list)
    for case in cases:
        assigned[
            case["model"], case["domain"], case["recipient_condition"], case["donor_condition"]
        ].append(case)
    summaries = {}
    for scope, entries in sorted(assigned.items()):
        all_names = sorted({name for row in entries for name in row["arms"]})
        row = {
            "families": len(entries),
            "arms": {},
            "normalized_floor": interval(
                [r["target_eager_disagreement"] * r["scale"] for r in entries]
            ),
        }
        for name in all_names:
            available = [r for r in entries if name in r["arms"]]
            active = [
                r
                for r in available
                if r["target_clean_active"]
                and (r["target_donor_active"] or name.startswith("remove_"))
            ]

            def measure(case, arm):
                gap = case["donor_e"] - case["recipient_e"]
                return progress(case["arms"][arm]["delta"], gap) * case["scale"]

            def resolved(case, arm_name=name):
                arm = case["arms"][arm_name]
                return (
                    arm["over_eager_disagreement"]
                    and arm["gate_applied_norm"] + arm["up_applied_norm"] > 0
                )

            effects = {
                "available": len(available),
                "active": len(active),
                "above_floor": sum(resolved(r) for r in active),
                "toward_donor_and_above_floor": sum(
                    resolved(r) and measure(r, name) > 0 for r in active
                ),
                "mean_signed_w": interval([r["arms"][name]["signed_w"] for r in active]),
                "mean_abs_w": interval([r["arms"][name]["w"] for r in active]),
                "unconditional_measured_abs_w": interval([r["arms"][name]["w"] for r in available]),
                "gap_closed": interval([measure(r, name) for r in active]),
                "applied_gate_norm": interval(
                    [r["arms"][name]["gate_applied_norm"] for r in active]
                ),
                "applied_up_norm": interval([r["arms"][name]["up_applied_norm"] for r in active]),
            }
            controls = {
                "patch_gate_only": ["norm_control_gate", "active_control_gate"],
                "patch_up_only": ["norm_control_up", "active_control_up"],
                "patch_joint": ["norm_control_joint", "active_control_joint"],
            }
            for control in controls.get(name, []):
                pairs = [r for r in active if control in r["arms"]]
                effects[control + "_paired_gap_difference"] = interval(
                    [measure(r, name) - measure(r, control) for r in pairs]
                )
                effects[control + "_paired_abs_difference"] = interval(
                    [r["arms"][name]["w"] - r["arms"][control]["w"] for r in pairs]
                )
            row["arms"][name] = effects
        row["restoration_parities"] = {
            f"{prefix}_{branch}": [
                sum(
                    r["arms"][restored] == r["arms"][single]
                    for r in entries
                    if restored in r["arms"]
                ),
                sum(restored in r["arms"] for r in entries),
            ]
            for prefix in ("patch", "remove")
            for branch, other in (("gate", "up"), ("up", "gate"))
            for restored, single in ((f"{prefix}_restore_{branch}", f"{prefix}_{other}_only"),)
        }
        row["joint_interaction"] = interval(
            [
                (
                    r["arms"]["patch_joint"]["delta"]
                    - r["arms"]["patch_gate_only"]["delta"]
                    - r["arms"]["patch_up_only"]["delta"]
                )
                * r["scale"]
                for r in entries
                if "patch_joint" in r["arms"] and r["target_donor_active"]
            ]
        )
        row["gap_closed_gate_minus_up"] = interval(
            [
                (
                    progress(r["arms"]["patch_gate_only"]["delta"], r["donor_e"] - r["recipient_e"])
                    - progress(r["arms"]["patch_up_only"]["delta"], r["donor_e"] - r["recipient_e"])
                )
                * r["scale"]
                for r in entries
                if "patch_joint" in r["arms"] and r["target_donor_active"]
            ]
        )
        row["same_receiver_tokens"] = sum(r["same_receiver_tokens"] for r in entries)
        row["same_receiver_position"] = sum(
            r["recipient_site"]["position"] == r["donor_site"]["position"] for r in entries
        )
        summaries["/".join(scope)] = row
    return summaries


def run(path, output):
    manifest = sealed(path, "COMPLETE")
    profiles, cases = [], []
    for file in sorted(manifest["artifacts"]):
        result = read(verified(path, manifest, file))
        if file.endswith("-profiles.json"):
            model = file.rsplit("-", 2)[-2]
            profiles.extend(dict(row, model=model) for row in result)
        elif file.endswith("-interventions.json"):
            cases.extend(result)
        else:
            raise ValueError(f"Unrecognized measurement file {file}")
    if any(
        c["zero_replay_delta"] != 0 or not math.isfinite(c["target_eager_disagreement"])
        for c in cases
    ):
        raise ValueError("Discovery replay failed no-op or precision audit")
    position, contrasts = clean_profiles(profiles)
    result = {
        "runManifestSha256": sha256_file(path / "manifest.json"),
        "families": manifest["families"],
        "counts": {
            "profile_positions": len(profiles),
            "intervention_pairs": len(cases),
            "arms": sum(len(r["arms"]) for r in cases),
        },
        "profiles": position,
        "profile_contrasts": contrasts,
        "interventions": summarize_arms(cases),
    }
    if output.exists():
        raise FileExistsError(output)
    write_json(output, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--discovery", type=Path)
    sources.add_argument("--prior-discovery", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.prior_discovery:
        if args.output.exists():
            raise FileExistsError(args.output)
        write_json(args.output, archived_branch_reads(args.prior_discovery))
    else:
        run(args.discovery, args.output)


if __name__ == "__main__":
    main()
