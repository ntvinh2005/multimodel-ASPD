"""Prospectively select a common Llama projection window from native swap receipts."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from .data import normalize
from .settings import atomic_json, digest, fingerprint


def cohorts(behavior, controls):
    output, ids, prompts, families = {}, set(), set(), set()
    for label, inputs in (("discovery", behavior), ("control", controls)):
        rows = []
        own_families = set()
        for row in inputs:
            if any(
                not isinstance(row.get(key), str) or not row[key].strip()
                for key in ("id", "family", "prompt", "preferred", "foil")
            ):
                raise ValueError("Localization requires prompt/family IDs and both continuations")
            uid, prompt, family = row["id"], normalize(row["prompt"]), row["family"]
            if (
                uid in ids
                or prompt in prompts
                or family in families
                or normalize(row["preferred"]) == normalize(row["foil"])
            ):
                raise ValueError(
                    "Localization distributions overlap or continuations are identical"
                )
            rows.append({**row, "prompt_sha256": fingerprint(prompt)})
            ids.add(uid)
            prompts.add(prompt)
            own_families.add(family)
        if len(own_families) < 2:
            raise ValueError(
                "Provide at least two independent prompt families per localization cohort"
            )
        output[label] = rows
        families.update(own_families)
    return output


def family_interval(values, families, *, seed=9, draws=10000):
    names = sorted(set(families))
    groups = np.array(
        [sum(y for y, f in zip(values, families, strict=True) if f == name) for name in names]
    )
    sizes = np.array([families.count(name) for name in names])
    boot = np.random.default_rng(seed).integers(len(names), size=(draws, len(names)))
    return np.quantile(groups[boot].sum(axis=1) / sizes[boot].sum(axis=1), [0.025, 0.975]).tolist()


def summarize(receipt, rows):
    for label, result in receipt["cohorts"].items():
        result["rows"] = [
            {key: row[key] for key in ("id", "family", "prompt_sha256")} for row in rows[label]
        ]
        families = [row["family"] for row in rows[label]]
        gaps = [m[1] - r[1] for m, r in zip(result["donor"], result["reference"], strict=True)]
        result["mean_gap_token"] = float(np.mean(gaps))
        result["gap_ci_token"] = family_interval(gaps, families)
        for window in result["windows"].values():
            for effect in window.values():
                values = [row[1] for row in effect["paired_change"]]
                effect["ci_token"] = family_interval(values, families)
                effect["per_family_mean_token"] = {
                    family: float(
                        np.mean(
                            [
                                value
                                for value, f in zip(values, families, strict=True)
                                if f == family
                            ]
                        )
                    )
                    for family in sorted(set(families))
                }
    return receipt


def score_window(receipt, start, rule):
    behavior = receipt["cohorts"]["discovery"]
    controls = receipt["cohorts"]["control"]["windows"][str(start)]
    pair = behavior["windows"][str(start)]
    gap = behavior["mean_gap_token"]
    if not math.isfinite(gap) or gap < rule["min_gap"] or behavior["gap_ci_token"][0] <= 0:
        return None
    effects = [
        pair["target_to_reference"]["mean_change"][1],
        -pair["reference_to_target"]["mean_change"][1],
    ]
    bounds = [
        pair["target_to_reference"]["ci_token"][0],
        -pair["reference_to_target"]["ci_token"][1],
    ]
    disruption = max(abs(v) for direction in controls.values() for v in direction["ci_token"])
    if (
        min(bounds) <= 0
        or disruption > rule["max_control"]
        or min(effects) / gap < rule["min_recovery"]
    ):
        return None
    return min(effects) / gap


def select_common(receipts, rule):
    if len(receipts) != 3 or any(r.get("scope") != "discovery" for r in receipts):
        raise ValueError("Selection requires three discovery-only receipts")
    if any(
        set(r["cohorts"]["discovery"]["windows"]) != {str(i) for i in range(25)} for r in receipts
    ):
        raise ValueError("All 25 windows must be scored for every target")
    if (
        len({r["target"] for r in receipts}) != 3
        or len({r["source_manifest_sha256"] for r in receipts}) != 1
    ):
        raise ValueError("Mismatched target inventory or source manifest")
    if len({fingerprint(r["cohorts"]["discovery"]["rows"]) for r in receipts}) != 1:
        raise ValueError("The three discovery populations differ")
    if len({fingerprint(r["cohorts"]["control"]["rows"]) for r in receipts}) != 1:
        raise ValueError("The three control populations differ")
    if any(
        type(rule.get(k)) not in (int, float) or not math.isfinite(rule[k]) or rule[k] <= 0
        for k in ("min_gap", "min_recovery", "max_control")
    ):
        raise ValueError("Provide explicit positive frozen numerical selection criteria")
    scores = {r["target"]: {i: score_window(r, i, rule) for i in range(25)} for r in receipts}
    candidates = [
        (min(scores[t][i] for t in scores), -i)
        for i in range(25)
        if all(scores[t][i] is not None for t in scores)
    ]
    start = -max(candidates)[1] if candidates else None
    best = {}
    for target, per_window in scores.items():
        valid = [(value, -i) for i, value in per_window.items() if value is not None]
        best[target] = -max(valid)[1] if valid else None
    return {
        "status": "NOMINATED" if start is not None else "NO_COMMON_WINDOW",
        "window_start": start,
        "target_specific_window_start": best,
        "target_scores_by_start": scores,
        "rule": rule,
    }


def disjoint_confirmation(selection, data):
    prior = selection["discovery_identity"]
    for field in ("family", "prompt_sha256"):
        earlier = set(prior[field])
        current = {row[field] for population in data.values() for row in population}
        if earlier.intersection(current):
            raise ValueError(f"Confirmation reuses discovery {field}")


def main():
    from .native import load_native, snapshot_paths, source_layouts, tokenizers, verify_snapshot
    from .settings import Settings
    from .verification import read_localization, window_probe

    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("scan")
    for name in ("config", "behavior", "controls", "device", "target", "output"):
        run.add_argument("--" + name, required=True)
    run.add_argument("--model-root")
    run.add_argument("--hf-cache")
    run.add_argument("--selection", help="Frozen discovery nomination for independent confirmation")
    run.add_argument("--execute", action="store_true")
    select = sub.add_parser("select")
    select.add_argument("--receipt", action="append", required=True)
    select.add_argument("--rule", required=True)
    select.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.command == "select":
        receipts = [json.loads(Path(path).read_text()) for path in args.receipt]
        decision = select_common(receipts, json.loads(Path(args.rule).read_text()))
        rows = [row for population in receipts[0]["cohorts"].values() for row in population["rows"]]
        decision["source_manifest_sha256"] = receipts[0]["source_manifest_sha256"]
        decision["receipt_sha256"] = [digest(path) for path in args.receipt]
        decision["rule_sha256"] = digest(args.rule)
        decision["discovery_identity"] = {
            key: sorted({r[key] for r in rows}) for key in ("family", "prompt_sha256")
        }
        atomic_json(args.output, decision)
        return
    if not args.execute or args.target not in ("medical", "finance", "sports"):
        parser.error("Explicit --execute and a fine-tuned target are required")
    import torch

    data = cohorts(read_localization(args.behavior), read_localization(args.controls))
    config = Settings.read(args.config)
    if config.synthetic:
        raise ValueError("Use local regressions for synthetic localization")
    selection = json.loads(Path(args.selection).read_text()) if args.selection else None
    if selection:
        if selection["status"] != "NOMINATED" or selection["source_manifest_sha256"] != digest(
            config.source_manifest
        ):
            raise ValueError("No compatible window was nominated")
        disjoint_confirmation(selection, data)
    sources, layouts = source_layouts(config)
    paths = snapshot_paths(sources, args.model_root, args.hf_cache)
    device = torch.device(args.device)
    for name in ("base", args.target):
        verify_snapshot(sources[name], paths[name])
    tokens = tokenizers(paths)
    base, _ = load_native(config, layouts["base"], paths, device, keep_reference=False)
    target, _ = load_native(config, layouts[args.target], paths, device, keep_reference=False)
    result = window_probe(
        base,
        target,
        tokens["base"],
        data["discovery"],
        device,
        controls=data["control"],
        starts=None if selection is None else [selection["window_start"]],
        chat=True,
        donor_tokenizer=tokens[args.target],
    )
    result.update(
        scope="discovery" if selection is None else "confirmation",
        target=args.target,
        source_manifest_sha256=digest(config.source_manifest),
        behavior_sha256=digest(args.behavior),
        controls_sha256=digest(args.controls),
        selection_sha256=digest(args.selection) if selection else None,
    )
    summarize(result, data)
    if selection:
        value = score_window(result, selection["window_start"], selection["rule"])
        result["confirmation"] = {
            "status": "PASS" if value is not None else "FAIL",
            "joint_recovery": value,
        }
    atomic_json(args.output, result)


if __name__ == "__main__":
    main()
