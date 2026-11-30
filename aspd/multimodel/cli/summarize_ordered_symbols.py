"""Summarize C2 discovery with independent-family intervals and explicit coverage."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

from aspd.multimodel.cli.audit_interval_archive import read, sealed, verified
from aspd.multimodel.cli.measure_endpoint_binding import LOCAL
from aspd.multimodel.cli.score_relational_confirmation import family_metrics
from aspd.multimodel.cli.summarize_endpoint_binding import interval
from aspd.multimodel.posthoc.artifacts import sha256_file, write_json
from aspd.multimodel.v3 import ordered_symbols as design


def within_family(rows, statistic):
    groups = defaultdict(list)
    for row in rows:
        value = statistic(row)
        if value is not None:
            groups[row.get("family_index", row["family"])].append(value)
    return {family: mean(values) for family, values in groups.items()}


def group_interval(rows, statistic):
    return interval(list(within_family(rows, statistic).values()))


def paired_interval(left, right):
    return interval([left[k] - right[k] for k in sorted(left.keys() & right.keys())])


def summarize_behavior(rows):
    primary = [r for r in rows if r["condition"].startswith(("a0-", "a1-"))]
    samples = defaultdict(list, {"factorial": primary})
    for row in rows:
        samples[row["condition"]].append(row)
    return {
        group: {
            "prompts": len(subset),
            **{
                name: group_interval(subset, lambda r, name=name: r[name])
                for name in ("exact", "direction", "reverse_margin")
            },
        }
        for group, subset in sorted(samples.items())
    }


def summarize_profiles(rows):
    samples = defaultdict(list)
    for row in rows:
        samples[row["domain"], row["condition"], row["role"]].append(row)
    return {
        "/".join(cell): {
            "anchors": len(rows),
            "active": sum(v["terms"]["down"]["active"] for v in rows),
            "terms": {
                term: {
                    name: group_interval(
                        rows, lambda r, term=term, name=name: r["terms"][term][name]
                    )
                    for name in ("gate", "ungated_projection", "signed_normalized", "normalized")
                }
                for term in ("gate", "up", "down", "o")
            },
        }
        for cell, rows in sorted(samples.items())
    }


def summarize_contrasts(measured, profiles):
    samples = defaultdict(list)
    indexed = {r["example"]: r for r in profiles if r["role"] == "second_endpoint"}
    for row in measured:
        samples[row["domain"], row["contrast"]].append(row)
    summaries = {}
    for cell, rows in sorted(samples.items()):
        key = "/".join(cell)
        comparable = [
            row
            for row in rows
            if row["same_receiver_tokens"]
            and row["recipient_site"]["position"] == row["donor_site"]["position"]
        ]
        active = [r for r in comparable if r["target_clean_active"] and r["target_donor_active"]]
        joint = [v for row in comparable if (v := family_metrics(row, "patch_joint")) is not None]
        control_eligible = {
            name: len(within_family(joint, lambda r, name=name: r[name]))
            for name in ("learned_difference", "norm_difference")
        }
        summaries[key] = {
            "population_pairs": len(rows),
            "same_tokens_and_position": len(comparable),
            "coactive_exact_pairs": len(active),
            "coactive_independent_families": len(within_family(active, lambda _: 1.0)),
            "ungated_movement_exact_pairs": {
                term: group_interval(
                    comparable,
                    lambda r, term=term: abs(
                        indexed[r["donor"]]["terms"][term]["ungated_projection"]
                        - indexed[r["recipient"]]["terms"][term]["ungated_projection"]
                    ),
                )
                for term in ("gate", "up", "down")
            },
            "assigned_signed_direction_exact_pairs": {
                term: group_interval(
                    comparable,
                    lambda r, term=term: (
                        (
                            indexed[r["recipient"]]["terms"][term]["ungated_projection"]
                            - indexed[r["donor"]]["terms"][term]["ungated_projection"]
                        )
                        * (1 if indexed[r["recipient"]]["rank_delta"] > 0 else -1)
                    ),
                )
                for term in ("gate", "up", "down")
            }
            if cell == ("assigned", "direction")
            else {},
            "population_donor_inactive": sum(not r["target_donor_active"] for r in rows),
            "population_recipient_inactive": sum(not r["target_clean_active"] for r in rows),
            "patch_joint_eligible_pairs": len(joint),
            "patch_joint_independent_control_families": control_eligible,
            "patch_joint_resolved_donor_directed_pairs": sum(
                r["above_floor"] and r["gap_closed"] > 0 for r in joint
            ),
            "patch_joint": {
                name: group_interval(joint, lambda r, name=name: r[name])
                for name in ("gap_closed", "natural_gap", "floor", "w", *control_eligible)
            },
            "patch_restoration_parity": {
                restored: sum(
                    r["arms"]["patch_restore_" + restored]["delta"]
                    == r["arms"]["patch_" + other + "_only"]["delta"]
                    for r in active
                )
                for restored, other in (("gate", "up"), ("up", "gate"))
            },
            "candidate_removal_population_w": {
                arm: group_interval(rows, lambda r, arm=arm: r["arms"][arm]["w"])
                for arm in ("remove_gate_only", "remove_up_only", "remove_joint")
            },
            "candidate_removal_active_signed_w": {
                arm: group_interval(
                    [r for r in rows if r["target_clean_active"]],
                    lambda r, arm=arm: r["arms"][arm]["signed_w"],
                )
                for arm in ("remove_gate_only", "remove_up_only", "remove_joint")
            },
        }
    return summaries


def alternate_candidates(rows, behavior):
    by_family = defaultdict(dict)
    by_condition = {r["example"]: r for r in behavior}
    for row in rows:
        by_family[row["family"]][row["condition"]] = row
    result = defaultdict(lambda: defaultdict(list))
    for family, conditions in by_family.items():
        for original, flipped, label in design.CONTEXT_PAIRS:
            if original not in conditions or flipped not in conditions:
                continue
            left, right = conditions[original], conditions[flipped]
            if left["site"]["token_ids"] != right["site"]["token_ids"] or (
                left["site"]["position"] != right["site"]["position"]
            ):
                continue
            if left["components"] != right["components"]:
                raise ValueError("Alternate component inventory varies within the assigned pair")
            sign = 1 if by_condition[left["example"]]["rank_delta"] > 0 else -1
            for k, comp in enumerate(left["components"]):
                if not left["active"][k] or not right["active"][k]:
                    continue
                if comp.endswith("/4089"):
                    continue
                change = left["signed_normalized"][k] - right["signed_normalized"][k]
                result[comp][label].append({"family": family, "effect": change * sign})
    nominees = []
    for component, stats in result.items():
        direction = within_family(stats["direction"], lambda x: x["effect"])
        if len(direction) < 6:
            continue
        nuisance = {
            key: paired_interval(
                {f: abs(v) for f, v in direction.items()},
                within_family(stats[key], lambda x: abs(x["effect"])),
            )
            for key in ("listed_order", "irrelevant_order", "rank_translation", "paraphrase")
        }
        directional = interval(list(direction.values()))
        sign_stable = directional["ci95"][0] > 0 or directional["ci95"][1] < 0
        control_positive = all(stat["n"] >= 6 and stat["ci95"][0] > 0 for stat in nuisance.values())
        nominees.append(
            {
                "component": component,
                "direction_sign_oriented": directional,
                "direction_abs_minus_control": nuisance,
                "exploratory_screen_pass": sign_stable and control_positive,
            }
        )
    return sorted(
        nominees,
        key=lambda item: (
            not item["exploratory_screen_pass"],
            -item["direction_sign_oriented"]["n"],
            -abs(item["direction_sign_oriented"]["mean"]),
            item["component"],
        ),
    )[:20]


def run(args):
    manifest = sealed(args.run, "COMPLETE")
    if manifest["dataset"] != design.DATASET or manifest["split"] != "discovery":
        raise ValueError("Expected sealed C2 discovery")
    out = {}
    for model in LOCAL:
        merged = defaultdict(list)
        for index in manifest["pools"]:
            block = read(verified(args.run, manifest, f"pool-{index}-{model}.json"))
            for name, values in block.items():
                merged[name].extend(values)
        out[model] = {
            "behavior": summarize_behavior(merged["behavior"]),
            "profiles": summarize_profiles(merged["profiles"]),
            "contrasts": summarize_contrasts(merged["interventions"], merged["profiles"]),
            "alternative_down_screen": alternate_candidates(
                merged["alternative_down_reads"], merged["behavior"]
            ),
            "counts": {name: len(values) for name, values in merged.items()},
        }
    if args.output.exists():
        raise FileExistsError(args.output)
    write_json(args.output, {"runSha256": sha256_file(args.run / "manifest.json"), **out})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
