"""Analyze sealed discovery measurements using the numerical family as the sampling unit."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

from aspd.multimodel.cli.audit_interval_archive import read, sealed, stats, verified
from aspd.multimodel.posthoc.artifacts import sha256_file, write_json

DOMAIN_CONTRASTS = {
    "change_first": ("first_changed", "reference"),
    "change_second": ("second_changed", "reference"),
    "fixed_width_translation": ("translated", "reference"),
    "reverse_at_fixed_absolute_width": ("reversed", "reference"),
    "equal_at_fixed_second": ("equal", "reference"),
    "different_wording": ("between", "reference"),
    "list_control": ("mentions", "reference"),
    "product_control": ("product_ids", "reference"),
    "single_value": ("single", "reference"),
    "swap_firsts_at_fixed_seconds": ("multi_swapped_first", "multi_reference"),
}


def interval(values):
    result = stats(values)
    if len(values) < 2:
        result["ci95"] = None
    return result


def profile_summary(rows):
    values = defaultdict(list)
    contrasts = defaultdict(list)
    for r in rows:
        values[r["model"], r["component"], r["domain"], r["condition"], r["role"]].append(r)
        if r["role"] == "second_endpoint":
            contrasts[r["model"], r["component"], r["domain"], r["family"]].append(r)
    position = []
    for key, entries in sorted(values.items()):
        position.append(
            {
                **dict(
                    zip(("model", "component", "domain", "condition", "role"), key, strict=True)
                ),
                "families": len(entries),
                "active": sum(r["active"] for r in entries),
                "mean_continuous_support": interval([r["gate"] for r in entries]),
                "normalized_contribution": interval([r["normalized"] for r in entries]),
            }
        )

    crossed = defaultdict(list)
    for key, entries in contrasts.items():
        by_case = {r["condition"]: r for r in entries}
        for contrast, (a, b) in DOMAIN_CONTRASTS.items():
            if a not in by_case or b not in by_case:
                continue
            x, y = by_case[a], by_case[b]
            crossed[*key[:-1], contrast].append(
                {
                    "family": key[-1],
                    "same_native_position": x["position"] == y["position"],
                    "same_native_tokens": x["token_ids"] == y["token_ids"],
                    "both_active": x["active"] and y["active"],
                    "support_changed": x["active"] != y["active"],
                    "signed_difference": x["e"] - y["e"],
                    "normalized_difference": x["normalized"] - y["normalized"],
                }
            )
    changes = []
    for key, entries in sorted(crossed.items()):
        aligned = [r for r in entries if r["same_native_position"] and r["same_native_tokens"]]
        active = [r for r in entries if r["both_active"]]
        changes.append(
            {
                **dict(zip(("model", "component", "domain", "contrast"), key, strict=True)),
                "families": len(entries),
                "native_position_and_token_ids_match": len(aligned),
                "support_changed": sum(r["support_changed"] for r in entries),
                "jointly_active": len(active),
                "unconditional_normalized_difference": interval(
                    [r["normalized_difference"] for r in entries]
                ),
                "jointly_active_signed_difference": interval(
                    [r["signed_difference"] for r in active]
                ),
                "examples": entries,
            }
        )
    return position, changes


def transport_metrics(row):
    result = {
        "source_active": row["source_active"],
        "receiver_active": row["receiver_active"],
        "o": row["normalized_o_delta"],
        "o_signed": row["signed_o_delta"],
        "floor_o": row["o_backend_disagreement"],
    }
    if "receiver_arms" in row:
        stages = row["receiver_arms"]
        default = stages["mediated"]
        d = default["receivers"]["down"]
        result.update(
            {
                "applied_o": default["applied_o_write_norm"],
                "up": default["receivers"]["up"]["normalized_delta"],
                "up_active": default["receivers"]["up"]["active"],
                "gate": default["receivers"]["gate"]["normalized_delta"],
                "down": d["normalized_delta"],
                "down_signed": d["delta"],
                "down_active": d["active"],
                "floor_down": row["mlp_backend_disagreement"][d["component"]],
                "restore_o": stages["restore_O"]["receivers"]["down"]["normalized_delta"],
                "restore_up": stages["restore_Up"]["receivers"]["down"]["normalized_delta"],
                "matched_norm": stages["matched_norm_O"]["receivers"]["down"]["normalized_delta"],
                "matched_applied_o": stages["matched_norm_O"]["applied_o_write_norm"],
            }
        )
    return result


def summarize_transport(cases):
    responses = defaultdict(list)
    zero_rows, inactive = 0, 0
    for case in cases:
        example = case["example"]
        d, condition = (example["metadata"][k] for k in ("domain", "condition"))
        arms = {
            x["arm"]: x
            for x in case["attention_arms"]
            if x["status"] == "measured" and x["strength"] == 1
        }
        for arm in case["attention_arms"]:
            if arm["status"] != "measured":
                inactive += 1
                continue
            row = transport_metrics(arm)
            if arm["strength"] == 0:
                zero_rows += 1
                if any(
                    row.get(label, 0) != 0
                    for label in ("o", "up", "gate", "down", "restore_o", "restore_up")
                ):
                    raise ValueError("A zero-strength checkpoint arm changed a receiver")
            if row.get("restore_o", 0) != 0:
                raise ValueError("The isolated restoration arm failed clean reproduction")
        for name, arm in arms.items():
            row = transport_metrics(arm)
            row["family"] = example["group_id"]
            if name == "remove_message" and "exploratory_active_V" in arms:
                control = transport_metrics(arms["exploratory_active_V"])
                row["active_v_control"] = control["o"]
                if "down" in row:
                    row["v_control_down"] = control["down"]
            responses[case["model"], d, condition, name].append(row)

    output = []
    for key, rows in sorted(responses.items()):
        if len({r["family"] for r in rows}) != len(rows):
            raise ValueError("Transport rows contain repeated independent units")
        active = [r for r in rows if r["source_active"] and r["receiver_active"]]
        selected = [r for r in active if r.get("up_active") and r.get("down_active")]
        output.append(
            {
                **dict(zip(("model", "domain", "condition", "arm"), key, strict=True)),
                "families": len(rows),
                "o_jointly_active": len(active),
                "down_jointly_active": len(selected),
                "o_unconditional": interval([r["o"] for r in rows]),
                "o_signed_active": interval([r["o_signed"] for r in active]),
                "o_active": interval([r["o"] for r in active]),
                "o_backend_floor": interval([r["floor_o"] for r in active]),
                "o_clears_floor": sum(r["o"] > r["floor_o"] for r in active),
                "o_minus_active_v_control": interval(
                    [r["o"] - r["active_v_control"] for r in active if "active_v_control" in r]
                ),
                "down_unconditional": interval([r["down"] for r in rows if "down" in r]),
                "down_active": interval([r["down"] for r in selected]),
                "down_signed_active": interval([r["down_signed"] for r in selected]),
                "down_clears_both_floors": sum(
                    r["down"] > r["floor_down"] and r["o"] > r["floor_o"] and r["applied_o"] > 0
                    for r in selected
                ),
                "down_minus_matched_norm": interval(
                    [r["down"] - r["matched_norm"] for r in selected]
                ),
                "down_minus_active_v_control": interval(
                    [r["down"] - r["v_control_down"] for r in selected if "v_control_down" in r]
                ),
                "down_reduction_after_up_restore": interval(
                    [r["down"] - r["restore_up"] for r in selected]
                ),
                "examples": rows,
            }
        )
    return output, zero_rows, inactive


def donor_tracking(cases, profiles):
    """Assess whether a patched receiver moves in the donor's measured direction."""
    by_anchor = {(r["component"], r["anchor"]): r for r in profiles}
    by_example = {
        (r["example"], r["component"]): r for r in profiles if r["role"] == "second_endpoint"
    }
    outputs = defaultdict(list)
    for case in cases:
        example = case["example"]
        for arm in case["attention_arms"]:
            if arm["status"] != "measured" or arm["donor_anchor"] is None:
                continue
            v = by_anchor[arm["sender"], arm["donor_anchor"]]
            o = by_example[v["example"], arm["receiver"]]
            observed = arm["signed_o_delta"]
            expected = o["e"] - arm["clean_o_e"]
            same_target = (
                o["position"] == arm["target"]["position"]
                and o["token_ids"] == arm["target"]["token_ids"]
            )
            entries = {
                "family": example["group_id"],
                "recipient": example["example_id"],
                "donor": v["example"],
                "same_native_target": same_target,
                "donor_o_active": o["active"],
                "recipient_o_active": arm["receiver_active"],
                "expected_o_displacement": expected,
                "observed_o_displacement": observed,
                "moves_toward_donor_o": observed * expected > 0,
                "o_clears_floor": arm["normalized_o_delta"] > arm["o_backend_disagreement"],
            }
            if "receiver_arms" in arm:
                r = arm["receiver_arms"]["mediated"]["receivers"]["down"]
                donor_d = by_example[v["example"], r["component"]]["e"]
                expected_d = donor_d - r["clean_e"]
                entries["expected_down_displacement"] = expected_d
                entries["observed_down_displacement"] = r["delta"]
                entries["moves_toward_donor_down"] = r["delta"] * expected_d > 0
                entries["down_clears_floor"] = (
                    r["normalized_delta"] > arm["mlp_backend_disagreement"][r["component"]]
                )
            m = example["metadata"]
            outputs[case["model"], m["domain"], m["condition"], arm["arm"]].append(entries)
    return [
        {
            **dict(zip(("model", "domain", "condition", "donor_condition"), key, strict=True)),
            "eligible_donor_replays": len(rows),
            "same_target_and_o_active": sum(
                r["same_native_target"] and r["donor_o_active"] and r["recipient_o_active"]
                for r in rows
            ),
            "same_target_o_above_floor_and_toward_donor": sum(
                r["same_native_target"]
                and r["donor_o_active"]
                and r["recipient_o_active"]
                and r["o_clears_floor"]
                and r["moves_toward_donor_o"]
                for r in rows
            ),
            "examples": rows,
        }
        for key, rows in sorted(outputs.items())
    ]


def summarize_local(cases, profiles):
    features = {
        (r["example"], r["component"]): r["normalized"]
        for r in profiles
        if r["role"] == "second_endpoint"
    }
    groups = defaultdict(list)
    for case in cases:
        example = case["example"]
        (arm,) = (x for x in case["local_arms"] if x["arm"] == "remove_up" and x["strength"] == 1)
        controls = [x for x in case["local_arms"] if x["arm"] == "active_up_control_inventory"]
        candidate_magnitude = features[example["example_id"], arm["source"]]
        nearest = min(
            controls,
            key=lambda x: (abs(x["source_magnitude"] - candidate_magnitude), x["source"]),
            default=None,
        )
        groups[
            case["model"], example["metadata"]["domain"], example["metadata"]["condition"]
        ].append((arm, nearest))
    result = []
    for key, entries in sorted(groups.items()):
        active = [(a, c) for a, c in entries if a["source_active"] and a["receiver_active"]]
        result.append(
            {
                **dict(zip(("model", "domain", "condition"), key, strict=True)),
                "families": len(entries),
                "both_active": len(active),
                "unconditional": interval([a["w"] for a, _ in entries]),
                "active": interval([a["w"] for a, _ in active]),
                "paired_nearest_exploratory_control": interval(
                    [a["w"] - c["w"] for a, c in active if c is not None and c["receiver_active"]]
                ),
            }
        )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--discovery", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    m = sealed(args.discovery, "COMPLETE")
    if m["dataset"] != "experiment-c-endpoint-binding-v1" or m["split"] != "discovery":
        raise ValueError("Expected sealed Experiment C discovery")
    profiles, interventions = [], []
    for name in m["artifacts"]:
        records = read(verified(args.discovery, m, name))
        (profiles if name.endswith("-profiles.json") else interventions).extend(records)
    position, contrasts = profile_summary(profiles)
    transport, noops, unavailable = summarize_transport(interventions)
    write_json(
        args.output,
        {
            "discovery_manifest_sha256": sha256_file(args.discovery / "manifest.json"),
            "family_count": m["families"],
            "profile_records": len(profiles),
            "intervention_cases": len(interventions),
            "attention_zero_replay_arms": noops,
            "unavailable_attention_arms": unavailable,
            "positions": position,
            "profile_contrasts": contrasts,
            "transport_and_restoration": transport,
            "donor_tracking": donor_tracking(interventions, profiles),
            "local_removal": summarize_local(interventions, profiles),
        },
    )


if __name__ == "__main__":
    main()
