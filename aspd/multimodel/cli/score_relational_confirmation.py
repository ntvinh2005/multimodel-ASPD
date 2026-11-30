"""Apply Experiment C's sealed confirmation decisions to eligible families."""

from __future__ import annotations

import argparse
from pathlib import Path

from aspd.multimodel.cli.audit_interval_archive import read, sealed
from aspd.multimodel.cli.confirm_relational_composition import case_rows
from aspd.multimodel.cli.summarize_endpoint_binding import interval
from aspd.multimodel.cli.summarize_relational_composition import progress, summarize_arms
from aspd.multimodel.posthoc.artifacts import sha256_file, write_json


def family_metrics(case, arm):
    candidate = case["arms"].get(arm)
    eligible = (
        candidate
        and case["target_clean_active"]
        and case["target_donor_active"]
        and case["same_receiver_tokens"]
        and case["recipient_site"]["position"] == case["donor_site"]["position"]
    )
    if not eligible:
        return None
    gap = case["donor_e"] - case["recipient_e"]
    amount = progress(candidate["delta"], gap) * case["scale"]
    return {
        "family": case["family"],
        "gap_closed": amount,
        "natural_gap": abs(gap) * case["scale"],
        "w": candidate["w"],
        "above_floor": candidate["over_eager_disagreement"]
        and candidate["gate_applied_norm"] > 0
        and candidate["up_applied_norm"] > 0,
        "floor": case["target_eager_disagreement"] * case["scale"],
        "norm_difference": _paired_amount(case, "norm_control_joint", gap, amount),
        "learned_difference": _paired_amount(case, "active_control_joint", gap, amount),
    }


def _paired_amount(case, control, gap, amount):
    if control not in case["arms"]:
        return None
    return amount - progress(case["arms"][control]["delta"], gap) * case["scale"]


def decision(cases, hypothesis, rules):
    values = [r for case in cases if (r := family_metrics(case, hypothesis["arm"])) is not None]
    if len({r["family"] for r in values}) != len(values):
        raise ValueError("A confirmation family was counted more than once")
    count = len(values)
    direction = sum(r["gap_closed"] > 0 and r["above_floor"] for r in values)
    paired = {
        key: interval([r[key] for r in values if r[key] is not None])
        for key in ("norm_difference", "learned_difference")
    }
    enough = count >= rules["minimum_eligible_families"] and all(
        stat["n"] >= rules["minimum_joint_control_pairs_each"] for stat in paired.values()
    )
    supported = (
        enough
        and direction / count >= rules["minimum_fraction_directional_and_resolved"]
        and all(stat["ci95"][0] > 0 for stat in paired.values())
    )
    return {
        "total": len(cases),
        "eligible": count,
        "resolved_and_directional": direction,
        "decision": "passes_frozen_criteria"
        if supported
        else ("fails_frozen_criteria" if enough else "insufficient_support"),
        "gap_closed": interval([r["gap_closed"] for r in values]),
        "natural_gap": interval([r["natural_gap"] for r in values]),
        "floor": interval([r["floor"] for r in values]),
        **paired,
        "family_records": values,
    }


def run(args):
    manifest = sealed(args.run, "COMPLETE")
    plan = read(args.freeze / "plan.json")
    plan_hash = sha256_file(args.freeze / "plan.json")
    if (
        manifest["split"] != "confirmation"
        or manifest["planSha256"] != plan_hash
        or (args.freeze / "FROZEN").read_text().strip() != plan_hash
        or plan["scorerSha256"] != sha256_file(Path(__file__))
    ):
        raise ValueError("Measurement or scoring procedure differs from the sealed plan")
    cases = list(case_rows(args.run, manifest))
    groups = {}
    for r in cases:
        if r["zero_replay_delta"] != 0:
            raise ValueError("Expected a zero null replay")
        groups.setdefault(
            (r["model"], r["domain"], r["recipient_condition"], r["donor_condition"]), []
        ).append(r)
    primary, qualifying = {}, []
    for name, hypothesis in plan["primary_hypotheses"].items():
        for model in hypothesis["models"]:
            for domain in hypothesis["domains"]:
                scope = "/".join((name, model, domain))
                key = (model, domain, *hypothesis["contrast"])
                outcome = decision(groups.get(key, []), hypothesis, plan["eligibility"])
                primary[scope] = outcome
                if outcome["decision"] == "passes_frozen_criteria":
                    qualifying.append(scope)
    if args.output.exists():
        raise FileExistsError(args.output)
    write_json(
        args.output,
        {
            "runManifestSha256": sha256_file(args.run / "manifest.json"),
            "planSha256": plan_hash,
            "families": manifest["families"],
            "cases": len(cases),
            "primary": primary,
            "qualifying": qualifying,
            "interventions": summarize_arms(cases),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("run", "freeze", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
