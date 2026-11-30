"""Summarize Experiment A by independent numerical and lexical family."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from aspd.multimodel.cli.evaluate_temporal_format import jsonl, seal, sealed
from aspd.multimodel.posthoc.artifacts import write_json
from aspd.multimodel.v3.temporal_format import paired_ci

SIGNALS = ("active", "continuous_gate", "projection", "signed_normalized", "normalized")


def summary(items, seed, resamples):
    return paired_ci([mean(v) for v in items.values() if v], seed=seed, resamples=resamples)


def aggregate_profiles(rows, seed, resamples):
    cohorts = defaultdict(dict)
    for r in rows:
        cohorts[r["component"], r["group"]][r["condition"], r["position"]] = r
    effects = defaultdict(lambda: defaultdict(list))
    roles = ("calendar", "warehouse", "document", "personal", "code")
    for (c, group), cells in cohorts.items():
        for position in ("first", "month", "complete"):
            for field in SIGNALS:
                for wording in ("plain", "paraphrase", "cue_conflict"):
                    for role in roles[1:]:
                        a = cells.get((f"calendar/{wording}/day_month", position))
                        b = cells.get((f"{role}/{wording}/day_month", position))
                        if a is None or b is None:
                            continue
                        name = f"calendar_minus_{role}/{wording}"
                        value = float(a[field]) - float(b[field])
                        effects[c, position, field, name][group].append(value)
                        if a["active"] and b["active"]:
                            effects[c, position, field, name + "/both_active"][group].append(value)
                        if wording == "plain":
                            ap = cells.get(("calendar/paraphrase/day_month", position))
                            bp = cells.get((f"{role}/paraphrase/day_month", position))
                            if ap is None or bp is None:
                                continue
                            within = (abs(float(a[field]) - float(ap[field])) +
                                      abs(float(b[field]) - float(bp[field]))) / 2
                            effects[c, position, field, name + "/absolute_minus_paraphrase_gap"][group].append(
                                abs(value) - within)
                for role in roles[:2]:
                    target = cells.get((f"{role}/plain/day_month", position))
                    for surface in ("month_day", "month_only", "number_name", "numeric_date", "changed_day"):
                        other = cells.get((f"{role}/plain/{surface}", position))
                        if target is None or other is None:
                            continue
                        name = f"day_month_minus_{surface}/{role}"
                        effects[c, position, field, name][group].append(float(target[field]) - float(other[field]))
    return [
        {"component": c, "position": p, "signal": s, "contrast": n,
         **summary(groups, seed, resamples)}
        for (c, p, s, n), groups in sorted(effects.items())
    ]


def aggregate_replay(rows, profiles, seed, resamples):
    baseline = {(r["example"], r["component"]): r for r in profiles if r["position"] == "complete"}
    counts = defaultdict(lambda: defaultdict(int))
    effects = defaultdict(lambda: defaultdict(list))
    for r in rows:
        vals = r["delta_normalized"]
        group = r["group"]
        prefix = (r["model"], r["trace"], r["receiver"], r["role"], r["wording"])
        counters = counts[prefix]
        counters["cases"] += 1
        counters["joint_active"] += int(r["source_active"] and r["receiver_active"])
        counters["both_interchanges_eligible"] += int(
            r["donor_interchange_eligible"] and r["same_role_interchange_eligible"] and r["receiver_active"])
        noop = abs(vals["no_op"])
        backend = r["clean_capture_delta_normalized"]
        effects[(*prefix, "noise/no_op")][group].append(noop)
        effects[(*prefix, "noise/clean_capture_disagreement")][group].append(backend)
        for arm, v in vals.items():
            if arm in ("clean", "no_op"):
                continue
            effects[(*prefix, f"{arm}/signed")][group].append(v)
            effects[(*prefix, f"{arm}/magnitude")][group].append(abs(v))
            counters[f"{arm}/larger_than_no_op_and_backend"] += int(abs(v) > max(noop, backend))
            if r["source_active"] and r["receiver_active"]:
                effects[(*prefix, f"{arm}/signed_joint_support")][group].append(v)
                effects[(*prefix, f"{arm}/magnitude_joint_support")][group].append(abs(v))
        if r["trace"] != "o_to_motif" or not r["receiver_active"]:
            continue
        if r["donor_interchange_eligible"]:
            cross = vals["opposite_role"]
            effects[(*prefix, "opposite_role/magnitude_minus_matched_norm")][group].append(
                abs(cross) - abs(vals["matched_norm"]))
            native_gap = (baseline[r["donor_example"], r["receiver"]]["signed_normalized"] -
                          baseline[r["example"], r["receiver"]]["signed_normalized"])
            if native_gap:
                direction = 1 if native_gap > 0 else -1
                effects[(*prefix, "opposite_role/signed_toward_natural_donor")][group].append(
                    direction * cross)
                effects[(*prefix, "opposite_role/signed_toward_donor_minus_matched_norm")][group].append(
                    direction * (cross - vals["matched_norm"]))
            if r["same_role_interchange_eligible"]:
                effects[(*prefix, "opposite_role/magnitude_minus_same_role")][group].append(
                    abs(cross) - abs(vals["same_role_paraphrase"]))
            if "opposite_role_restore_down" in vals:
                effects[(*prefix, "opposite_role/absolute_reduction_with_down_restored")][group].append(
                    abs(cross) - abs(vals["opposite_role_restore_down"]))
        if r["source_active"]:
            for i, support in enumerate(r["peer_support"]):
                if support:
                    effects[(*prefix, f"remove/magnitude_minus_peer_{i}")][group].append(
                        abs(vals["remove"]) - abs(vals[f"peer_remove_{i}"]))
    out = [
        {"model": m, "trace": t, "receiver": c, "role": r, "wording": w,
         "contrast": a, **summary(groups, seed, resamples)}
        for (m, t, c, r, w, a), groups in sorted(effects.items())
    ]
    widths = [
        {"model": m, "trace": t, "receiver": c, "role": r, "wording": w, **stats}
        for (m, t, c, r, w), stats in sorted(counts.items())
    ]
    return out, widths


def aggregate_attention(rows, seed, resamples):
    clean = {(row["model"], row["example"]): row["baseline"] for row in rows}
    observations = defaultdict(lambda: defaultdict(list))
    coverage = defaultdict(lambda: defaultdict(int))
    for row in rows:
        key = (row["model"], row["component"], row["role"], row["wording"])
        group = row["group"]
        state = coverage[key]
        state["cases"] += 1
        state["active"] += int(row["receiver_active"])
        drift = row["baseline_capture_disagreement_normalized"]
        effects = {name: arm["normalized_signed"] for name, arm in row["arms"].items()}
        observations[(*key, "noise/eager_vs_cached")][group].append(drift)
        observations[(*key, "noise/no_op")][group].append(abs(effects["no_op"]))
        for label, effect in effects.items():
            if label == "no_op":
                continue
            observations[(*key, f"{label}/signed")][group].append(effect)
            observations[(*key, f"{label}/magnitude")][group].append(abs(effect))
            state[f"{label}/exceeds_noise"] += int(abs(effect) > max(drift, abs(effects["no_op"])))
        if not row["receiver_active"]:
            continue
        cross = effects["opposite_role"]
        observations[(*key, "opposite_role/magnitude_minus_same_role")][group].append(
            abs(cross) - abs(effects["same_role_paraphrase"]))
        observations[(*key, "opposite_role/magnitude_minus_norm_control")][group].append(
            abs(cross) - abs(effects["matched_norm"]))
        donor_difference = clean[row["model"], row["donor"]] - row["baseline"]
        if donor_difference:
            toward = 1 if donor_difference > 0 else -1
            observations[(*key, "opposite_role/signed_toward_natural_donor")][group].append(toward * cross)
    stats = [
        {"model": m, "component": c, "role": r, "wording": w, "contrast": a,
         **summary(g, seed, resamples)}
        for (m, c, r, w, a), g in sorted(observations.items())
    ]
    counts = [
        {"model": m, "component": c, "role": r, "wording": w, **g}
        for (m, c, r, w), g in sorted(coverage.items())
    ]
    return stats, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--attention", type=Path)
    parser.add_argument("--seed", default=82117, type=int)
    parser.add_argument("--resamples", default=2000, type=int)
    args = parser.parse_args()
    manifest, digest = sealed(args.input)
    profiles = list(jsonl(args.input / "components.jsonl"))
    replayed = list(jsonl(args.input / "causal.jsonl"))
    obs = aggregate_profiles(profiles, args.seed, args.resamples)
    exact, coverage = aggregate_replay(replayed, profiles, args.seed, args.resamples)
    data = {"profile": obs, "internal": exact, "coverage": coverage}
    attention_digest = None
    if args.attention:
        metadata, attention_digest = sealed(args.attention)
        if metadata["profileSha256"] != digest:
            raise ValueError("attention replay and gate profile refer to different inputs")
        rows = list(jsonl(args.attention / "attention.jsonl"))
        data["attention"], data["attention_coverage"] = aggregate_attention(rows, args.seed, args.resamples)
    args.output.mkdir()
    for name, values in data.items():
        write_json(args.output / f"{name}.json", values)
    seal(args.output, {"sourceManifestSha256": digest, "attentionManifestSha256": attention_digest,
                       "split": manifest["split"],
                      "dataset": manifest["dataset"], "seed": args.seed, "resamples": args.resamples},
         tuple(f"{name}.json" for name in data))
    print(json.dumps({k: len(v) for k, v in data.items()}))


if __name__ == "__main__":
    main()
