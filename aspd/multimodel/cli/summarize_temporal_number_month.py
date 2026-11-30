"""Summarize A2 by independent family and freeze eligible O-write candidates."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from aspd.multimodel.cli.evaluate_temporal_format import jsonl, seal, sealed
from aspd.multimodel.cli.measure_temporal_context_roles import MEMBERS
from aspd.multimodel.posthoc.artifacts import write_json

MEAN_SEED = 172651
BOOTSTRAPS = 4000
METHOD = {
    "independent_unit": "factorial family",
    "bootstrap": BOOTSTRAPS,
    "seed": MEAN_SEED,
    "discovery_min_families": 8,
    "confirmation_min_families": 16,
    "norm_relative_tol": 0.20,
    "required": [
        "both month cells: donor-directed Down effect above matched random and native floor",
        "primary pair: above matched active learned projection and all same-number wording controls",
        "exact identity and external-write parity",
    ],
}


def ci(values_by_family):
    values = np.asarray([np.mean(v) for v in values_by_family.values()], dtype=float)
    if not len(values):
        return {"families": 0, "mean": None, "ci95": None}
    rng = np.random.default_rng(MEAN_SEED)
    samples = rng.choice(values, (BOOTSTRAPS, len(values)), replace=True).mean(axis=1)
    return {
        "families": len(values),
        "mean": float(values.mean()),
        "ci95": np.quantile(samples, [0.025, 0.975]).tolist(),
    }


def compare_profiles(records):
    by = defaultdict(dict)
    for r in records:
        if r["point"] == "complete":
            by[(r["model"], r["component"], r["family"])][r["condition"]] = r
    all_pairs = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    by_condition = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for (model, component, family), rows in by.items():
        for name, row in rows.items():
            out = by_condition[model, component][name]
            for key in ("active", "continuous", "ungated_normalized", "normalized_signed"):
                out.setdefault(key, defaultdict(list))[family].append(row[key])
        for label, (left, right) in {
            "day_other_tens_m0": ("n0_m0", "n1_m0"),
            "day_other_tens_m1": ("n0_m1", "n1_m1"),
            "day_same_tens_m0": ("n0_m0", "n2_m0"),
            "day_same_tens_m1": ("n0_m1", "n2_m1"),
            "month_held_day": ("n0_m0", "n0_m1"),
            "paraphrase_same_day": ("n0_m0", "paraphrase0"),
            "code_held_surface": ("n0_m0", "code0"),
            "quantity": ("n0_m0", "quantity0"),
            "only_month": ("n0_m0", "month_only"),
            "reverse_order": ("n0_m0", "reversed"),
            "alternate_format": ("n0_m0", "ordinal_date"),
        }.items():
            a, b = rows[left], rows[right]
            out = all_pairs[model, component][label]
            for field in ("active", "continuous", "ungated_normalized", "normalized_signed"):
                out.setdefault(field, defaultdict(list))[family].append(
                    float(b[field]) - float(a[field])
                )
        # Order normalizes the polarity across alternating tens-digit contrasts.
        for month in range(2):
            a, b, c = sorted((rows[f"n{i}_m{month}"] for i in range(3)), key=lambda r: r["day"])
            first = b["ungated_normalized"] - a["ungated_normalized"]
            second = c["ungated_normalized"] - b["ungated_normalized"]
            out = all_pairs[model, component][f"ascending_day_{month}"]
            out.setdefault("ungated_same_sign", defaultdict(list))[family].append(
                float(first * second > 0)
            )
    return {
        "condition_means": {
            f"{m}/{c}": {k: {name: ci(v) for name, v in d.items()} for k, d in modes.items()}
            for (m, c), modes in by_condition.items()
        },
        "contrast_means": {
            f"{m}/{c}": {k: {name: ci(v) for name, v in d.items()} for k, d in modes.items()}
            for (m, c), modes in all_pairs.items()
        },
    }


def eligible(row):
    return row["source_joint_active"] and row["receiver_active"] and row["donor_active"]


def norms_match(row, control):
    norms = row["actual_write_l2"]
    requested = norms.get("cross_number", 0.0)
    if not requested or control not in norms:
        return False
    return abs(norms[control] / requested - 1.0) <= METHOD["norm_relative_tol"]


def compare_replays(records, minimum):
    by_receiver = defaultdict(list)
    for r in records:
        by_receiver[r["model"], r["receiver"], r.get("boundary", "rank_one")].append(r)
        if r["arms"]["identity"] or r["clamped_write_max_abs"]:
            raise ValueError("clean identity or outside-write replay changed")
    all_summary, winners = {}, {}
    for (model, receiver, boundary), rows in by_receiver.items():
        role = (
            "down"
            if receiver == MEMBERS[model][2].key
            else "terminal"
            if receiver == MEMBERS[model][3].key
            else "first"
        )
        values = defaultdict(lambda: defaultdict(list))
        for r in rows:
            family = r["family"]
            values["joint_support"][family].append(float(eligible(r)))
            gap = r["natural_gap"]
            a = r["arms"]
            cast = abs(a.get("cast_disagreement", 0.0))
            parity = max(r["clean_backend_disagreement"], cast)
            if boundary == "native_o":
                values["cast_disagreement"][family].append(cast)
            values["backend_floor"][family].append(parity)
            values["raw_cross_number"][family].append(a["cross_number"])
            if not eligible(r) or abs(gap) <= parity:
                continue
            cross = a["cross_number"]
            direct = np.sign(gap) * cross
            month = r["case"][-1]
            if r["donor_case"].startswith("n2_"):
                values[f"same_tens_donor_directed_m{month}"][family].append(direct)
                continue
            values[f"donor_directed_m{month}"][family].append(direct)
            values[f"above_floor_m{month}"][family].append(direct - parity)
            values[f"norm_valid_m{month}"][family].append(float(norms_match(r, "norm_matched")))
            if norms_match(r, "norm_matched"):
                values[f"over_norm_m{month}"][family].append(direct - abs(a["norm_matched"]))
            if r["case"] == "n0_m0" and r["donor_case"] == "n1_m0":
                for control in (
                    "same_number_paraphrase",
                    "same_number_code",
                    "code_other_number",
                    "quantity_other_number",
                    "remove_number",
                ):
                    values[control][family].append(a[control])
                    values["donor_directed_" + control][family].append(np.sign(gap) * a[control])
                for control in ("same_number_paraphrase", "same_number_code"):
                    values["over_" + control][family].append(direct - abs(a[control]))
                if norms_match(r, "learned_active_norm_matched"):
                    control = a["learned_active_norm_matched"]
                    values["over_learned"][family].append(direct - abs(control))
            if role == "terminal":
                values["restoration_attenuation"][family].append(
                    abs(cross) - abs(a["restore_down"]) - parity
                )
        summary = {key: ci(value) for key, value in values.items()}
        tests = (
            "above_floor_m0",
            "above_floor_m1",
            "over_norm_m0",
            "over_norm_m1",
            "over_same_number_paraphrase",
            "over_same_number_code",
            "over_learned",
        )
        qualified = all(
            key in summary and summary[key]["families"] >= minimum and summary[key]["ci95"][0] > 0
            for key in tests
        )
        if role == "down" and qualified and boundary == "rank_one":
            nominations = {r["source"] for r in rows}
            if len(nominations) != 1:
                raise ValueError("mixed upstream nominations within a frozen model")
            winners[model] = next(iter(nominations))
        label = f"{model}/{role}" if boundary == "rank_one" else f"{model}/{boundary}/{role}"
        all_summary[label] = {
            "receiver": receiver,
            "source": rows[0]["source"],
            "boundary": boundary,
            "families": len({r["family"] for r in rows}),
            "max_clean_backend_disagreement": max(r["clean_backend_disagreement"] for r in rows),
            "criteria": tests,
            "qualifies": qualified,
            "statistics": summary,
        }
    return all_summary, winners


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    run, digest = sealed(args.run)
    minimum = METHOD[
        "confirmation_min_families" if run["split"] == "heldout" else "discovery_min_families"
    ]
    profiles = compare_profiles(jsonl(args.run / "profiles.jsonl"))
    causal, eligible_models = compare_replays(jsonl(args.run / "causal.jsonl"), minimum)
    if run["benchmark"]:
        eligible_models = {}
    args.output.mkdir()
    write_json(args.output / "profile-summary.json", profiles)
    write_json(args.output / "causal-summary.json", causal)
    seal(
        args.output,
        {
            "measurementSha256": digest,
            "preparedSha256": run["preparedSha256"],
            "split": run["split"],
            "benchmark": run["benchmark"],
            "criteria": METHOD,
            "eligibleModels": eligible_models,
        },
        ("profile-summary.json", "causal-summary.json"),
    )
    print({"models_qualified": eligible_models, "run": run["resource"]}, flush=True)


if __name__ == "__main__":
    main()
