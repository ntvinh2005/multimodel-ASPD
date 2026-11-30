"""Analyze the focused Experiment C native-message measurements by independent family."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

from aspd.multimodel.cli.audit_interval_archive import read, sealed, verified
from aspd.multimodel.cli.summarize_endpoint_binding import interval
from aspd.multimodel.posthoc.artifacts import sha256_file, write_json


def summarize(cases):
    direct, kinds = defaultdict(list), defaultdict(list)
    zero = 0
    for row in cases:
        key = row["model"], row["domain"], row["condition"]
        if row["restore_O"]["down"]["delta"] != 0 or row["restore_O"]["up"]["delta"] != 0:
            raise ValueError("Restore-O did not recover the clean MLP")
        direct[key].append(row)
        controls = {(a["kind"], a["arm"]): a for a in row["arms"]}
        for a in row["arms"]:
            d = a["downstream"]["down"]
            u = a["downstream"]["up"]
            match = a["matched_source_norm_downstream"]["down"]["normalized_delta"]
            if a["arm"] == "zero":
                zero += 1
                if a["O_delta"] or d["delta"] or u["delta"] or match:
                    raise ValueError("Zero source message changed a receiver")
            neg = controls.get((a["kind"], "second_changed"))
            record = {
                "family": row["family"],
                "jointly_active": row["O_active"] and row["down_active"] and u["active"],
                "source_patch_norm": a["source_patch_norm"],
                "O": a["normalized_O_delta"],
                "O_signed": a["O_delta"],
                "O_floor": row["O_backend_disagreement"],
                "O_active": row["O_active"],
                "Down": d["normalized_delta"],
                "Down_signed": d["delta"],
                "Down_floor": row["down_backend_disagreement"],
                "Up": u["normalized_delta"],
                "Down_with_Up_restored": a["downstream"]["down_after_restoring_up"][
                    "normalized_delta"
                ],
                "Down_norm_control": match,
                "O_norm_control": a["control_normalized_O_delta"],
                "same_native_second": a["donor_receiver_tokens_and_position_match"],
                "donor_O_difference": a["donor_O_difference"],
                "O_towards_donor": (
                    None
                    if a["donor_O_difference"] is None
                    else a["donor_O_difference"] * a["O_delta"] > 0
                ),
                "second_changed_O": None if neg is None else neg["normalized_O_delta"],
                "second_changed_Down": None
                if neg is None
                else neg["downstream"]["down"]["normalized_delta"],
            }
            kinds[*key, a["kind"], a["arm"]].append(record)

    direct_rows = []
    for key, rows in sorted(direct.items()):
        select = [r for r in rows if r["O_active"] and r["down_active"]]
        direct_rows.append(
            {
                **dict(zip(("model", "domain", "condition"), key, strict=True)),
                "families": len(rows),
                "active_O_and_Down": len(select),
                "direct_O_removal_Up": interval(
                    [r["direct_O_removal"]["up"]["normalized_delta"] for r in select]
                ),
                "direct_O_removal_Down": interval(
                    [r["direct_O_removal"]["down"]["normalized_delta"] for r in select]
                ),
                "direct_O_Down_reduction_when_Up_restored": interval(
                    [
                        r["direct_O_removal"]["down"]["normalized_delta"]
                        - r["direct_O_removal"]["down_after_restoring_up"]["normalized_delta"]
                        for r in select
                    ]
                ),
            }
        )

    outcomes = []
    for key, rows in sorted(kinds.items()):
        if len({r["family"] for r in rows}) != len(rows):
            raise ValueError("Multiple independent observations from one family")
        active = [r for r in rows if r["jointly_active"]]
        clear = [r for r in active if r["O"] > r["O_floor"] and r["Down"] > r["Down_floor"]]
        outcomes.append(
            {
                **dict(zip(("model", "domain", "condition", "kind", "arm"), key, strict=True)),
                "families": len(rows),
                "jointly_active": len(active),
                "native_second_matches": sum(r["same_native_second"] is True for r in rows),
                "O_unconditional": interval([r["O"] for r in rows]),
                "O_active": interval([r["O"] for r in rows if r["O_active"]]),
                "Down_unconditional": interval([r["Down"] for r in rows]),
                "Down_active": interval([r["Down"] for r in active]),
                "Down_minus_matched_norm": interval(
                    [r["Down"] - r["Down_norm_control"] for r in active]
                ),
                "O_minus_matched_norm": interval(
                    [r["O"] - r["O_norm_control"] for r in rows if r["O_active"]]
                ),
                "both_clear_backend_disagreement": len(clear),
                "both_clear_and_O_moves_toward_valid_donor": sum(
                    r["same_native_second"] and r["O_towards_donor"]
                    for r in clear
                    if r["same_native_second"] is not None
                ),
                "measured_families": rows,
            }
        )
    return {
        "exact_zero_replays": zero,
        "direct_O": direct_rows,
        "native_message_and_alternatives": outcomes,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--discovery", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    manifest = sealed(args.discovery, "COMPLETE")
    if (
        manifest["dataset"] != "experiment-c-endpoint-binding-v1"
        or manifest["split"] != "discovery"
    ):
        raise ValueError("Expected a sealed Experiment C discovery follow-up")
    rows = [r for n in manifest["artifacts"] for r in read(verified(args.discovery, manifest, n))]
    write_json(
        args.output,
        {
            "manifest_sha256": sha256_file(args.discovery / "manifest.json"),
            "cases": len(rows),
            **summarize(rows),
        },
    )


if __name__ == "__main__":
    main()
