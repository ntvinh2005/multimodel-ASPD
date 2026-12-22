"""Prospectively select a common Llama projection window from native swap receipts."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from .data import normalize
from .identity import effective_weights, execution_source, model_identity, sha256_id
from .settings import PRODUCTION, atomic_json, digest, fingerprint

TARGETS = {"medical", "finance", "sports"}
DIRECTION = "preferred_minus_foil_target_higher"
NORMALIZATION = "mean_continuation_token_log_probability_difference"


def row_identity(data, tokenizer):
    from .verification import contrastive_inputs

    return {
        label: [
            {
                **{k: row[k] for k in ("id", "family", "prompt_sha256")},
                "contrast_sha256": fingerprint([row[k] for k in ("prompt", "preferred", "foil")]),
                "scored_tokens_sha256": fingerprint(contrastive_inputs(tokenizer, row, chat=True)),
            }
            for row in items
        ]
        for label, items in data.items()
    }


def common_identity(receipt):
    return {
        key: receipt[key]
        for key in (
            "cohort_identity",
            "behavior_sha256",
            "controls_sha256",
            "protocol",
            "source_manifest_sha256",
            "models",
            "execution_sha256",
            "chat_template_sha256",
            "reference_weights_sha256",
        )
    }


def check_common(receipts, scope, rule):
    if len(receipts) != 3 or {r.get("target") for r in receipts} != TARGETS:
        raise ValueError("Evidence must contain exactly Medical, Finance and Sports")
    if any(r.get("scope") != scope for r in receipts):
        raise ValueError(f"Selection requires {scope}-only receipts")
    for receipt in receipts:
        identity = common_identity(receipt)
        if identity["protocol"].get("direction") != DIRECTION:
            raise ValueError("Unexpected behavioral contrast direction")
        if (
            identity["protocol"].get("normalization") != NORMALIZATION
            or identity["protocol"].get("rule_fingerprint") != fingerprint(rule)
            or not identity["protocol"].get("proxy_definition")
        ):
            raise ValueError("Incompatible localized behavior proxy or scoring rule")
        populations = identity["cohort_identity"]
        if set(populations) != {"discovery", "control"} or set(receipt["cohorts"]) != set(
            populations
        ):
            raise ValueError("Missing or unexpected localization population")
        for field in ("id", "family", "prompt_sha256"):
            if {x[field] for x in populations["control"]}.intersection(
                x[field] for x in populations["discovery"]
            ):
                raise ValueError("Overlapping localization controls")
        for label, rows in populations.items():
            if (
                len({row["family"] for row in rows}) < 2
                or len({row["id"] for row in rows}) != len(rows)
                or any(
                    not sha256_id(row.get(k))
                    for row in rows
                    for k in ("contrast_sha256", "prompt_sha256", "scored_tokens_sha256")
                )
                or receipt["cohorts"][label]["rows"]
                != [{k: row[k] for k in ("id", "family", "prompt_sha256")} for row in rows]
            ):
                raise ValueError("Incomplete canonical contrast or prompt family identity")
    if any(common_identity(r) != common_identity(receipts[0]) for r in receipts[1:]):
        raise ValueError(
            "Different canonical behavior, controls, protocol or model revisions across targets"
        )
    return common_identity(receipts[0])


def validate_rule(rule):
    if any(
        type(rule.get(k)) not in (int, float) or not math.isfinite(rule[k]) or rule[k] <= 0
        for k in ("min_gap", "min_recovery", "max_control")
    ):
        raise ValueError("Provide explicit positive frozen numerical selection criteria")


def reviewed_protocol(packet, rule, scope, behavior_hash, control_hash):
    validate_rule(rule)
    if (
        packet.get("status") != "APPROVED"
        or not packet.get("reviewer")
        or packet.get("direction") != DIRECTION
        or not packet.get("proxy_definition")
        or packet.get("rule_fingerprint") != fingerprint(rule)
        or not sha256_id(packet.get("semantic_review_sha256"))
        or packet.get(scope) != {"behavior": behavior_hash, "controls": control_hash}
        or not packet.get("final_circuit_registry")
    ):
        raise ValueError(
            "Localization requires frozen reviewed direction, data and semantic-leakage audit"
        )
    return {
        "direction": DIRECTION,
        "normalization": NORMALIZATION,
        "proxy_definition": packet["proxy_definition"],
        "rule_fingerprint": fingerprint(rule),
        "packet_fingerprint": fingerprint(packet),
    }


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
    if any(set(d) != {"target_to_reference", "reference_to_target"} for d in (controls, pair)):
        raise ValueError("Both swap directions required")
    effects = [
        pair["target_to_reference"]["mean_change"][1],
        -pair["reference_to_target"]["mean_change"][1],
    ]
    bounds = [
        pair["target_to_reference"]["ci_token"][0],
        -pair["reference_to_target"]["ci_token"][1],
    ]
    for d in (controls, pair):
        for item in d.values():
            lo, hi = item["ci_token"]
            if not all(map(math.isfinite, [lo, hi, *item["mean_change"]])) or lo > hi:
                raise ValueError("Invalid swap summary or bound")
    control_bounds = [v for direction in controls.values() for v in direction["ci_token"]]
    if not all(
        map(math.isfinite, [gap, *behavior["gap_ci_token"], *effects, *bounds, *control_bounds])
    ):
        return None
    disruption = max(map(abs, control_bounds))
    if (
        min(bounds) <= 0
        or disruption > rule["max_control"]
        or min(effects) / gap < rule["min_recovery"]
    ):
        return None
    return min(effects) / gap


def verify_measurements(record, packet, rule):
    """Recompute published statistics from the underlying paired token margins."""
    from copy import deepcopy

    from .verification import margin_effect

    if record["protocol"] != reviewed_protocol(
        packet, rule, record["scope"], record["behavior_sha256"], record["controls_sha256"]
    ):
        raise ValueError("Localization packet differs from reviewed datasets")
    if (
        record["window_width"] != 8
        or record["layer_count"] != 32
        or record["margin_order"]
        != ["sequence_log_probability_margin", "mean_token_log_probability_margin"]
    ):
        raise ValueError("Localization geometry or measurement axis mismatch")
    replay = deepcopy(record)
    for group in replay["cohorts"].values():
        n = len(group["rows"])

        def validate(values, n=n):
            if np.shape(values) != (n, 2) or not np.isfinite(values).all():
                raise ValueError("Missing or nonfinite paired margins")

        validate(group["reference"])
        validate(group["donor"])
        for window in group["windows"].values():
            for direction, baseline in [
                ("target_to_reference", "reference"),
                ("reference_to_target", "donor"),
            ]:
                values = window[direction]["margins"]
                validate(values)
                window[direction].update(margin_effect(values, group[baseline]))
    summarize(replay, record["cohort_identity"])
    if replay != record:
        raise ValueError("Localization summary differs from paired observations")


def select_common(receipts, rule):
    validate_rule(rule)
    common = check_common(receipts, "discovery", rule)
    if any(
        set(r["cohorts"][cohort]["windows"]) != {str(i) for i in range(25)}
        for r in receipts
        for cohort in ("discovery", "control")
    ):
        raise ValueError("All 25 windows must be scored for every target and control")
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
        "common": common,
        "cohort_identity": common["cohort_identity"],
        "discovery_identity": {
            key: sorted({row[key] for rows in common["cohort_identity"].values() for row in rows})
            for key in ("family", "prompt_sha256", "id")
        },
    }


def disjoint_confirmation(selection, data):
    prior = selection["discovery_identity"]
    for field in ("family", "prompt_sha256", "id"):
        if not prior.get(field):
            raise ValueError("Missing frozen discovery inventory")
        earlier = set(prior[field])
        current = {row[field] for population in data.values() for row in population}
        if earlier.intersection(current):
            raise ValueError(f"Confirmation reuses discovery {field}")


def confirm_common(receipts, selection, selection_sha):
    rule = selection["rule"]
    common = check_common(receipts, "confirmation", rule)
    if selection["status"] != "NOMINATED" or any(
        common[k] != selection["common"][k]
        for k in (
            "protocol",
            "source_manifest_sha256",
            "models",
            "execution_sha256",
            "chat_template_sha256",
            "reference_weights_sha256",
        )
    ):
        raise ValueError("Independent confirmation differs from the nominated protocol")
    disjoint_confirmation(selection, common["cohort_identity"])
    start = selection["window_start"]
    for receipt in receipts:
        target = receipt["target"]
        if (
            receipt.get("selection_sha256") != selection_sha
            or any(set(c["windows"]) != {str(start)} for c in receipt["cohorts"].values())
            or score_window(receipt, start, rule) is None
        ):
            raise ValueError(f"Nominated window failed independent confirmation for {target}")
    return common


def main():
    from .native import load_native, snapshot_paths, source_layouts, tokenizers, verify_snapshot
    from .settings import Settings
    from .verification import read_localization, window_probe

    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("scan")
    for name in (
        "config",
        "behavior",
        "controls",
        "protocol",
        "rule",
        "device",
        "target",
        "output",
    ):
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
            key: sorted({r[key] for r in rows}) for key in ("family", "prompt_sha256", "id")
        }
        atomic_json(args.output, decision)
        return
    if not args.execute or args.target not in ("medical", "finance", "sports"):
        parser.error("Explicit --execute and a fine-tuned target are required")
    import torch

    data = cohorts(read_localization(args.behavior), read_localization(args.controls))
    config = Settings.read(args.config)
    config.require(PRODUCTION)
    if config.synthetic:
        raise ValueError("Use local regressions for synthetic localization")
    selection = json.loads(Path(args.selection).read_text()) if args.selection else None
    scope = "discovery" if selection is None else "confirmation"
    packet = json.loads(Path(args.protocol).read_text())
    rule = json.loads(Path(args.rule).read_text())
    protocol = reviewed_protocol(packet, rule, scope, digest(args.behavior), digest(args.controls))
    protected = packet["final_circuit_registry"]
    for field in ("family", "prompt_sha256", "id"):
        if not protected.get(field) or set(protected[field]).intersection(
            row[field] for rows in data.values() for row in rows
        ):
            raise ValueError("Final circuit cohort missing or overlaps localization")
    if selection:
        if selection["rule"] != rule:
            raise ValueError("Confirmation cannot change the frozen window rule")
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
        scope=scope,
        cohort_identity=row_identity(data, tokens["base"]),
        execution_sha256=execution_source(),
        models=model_identity(config),
        reference_weights_sha256=effective_weights(base),
        target_weights_sha256=effective_weights(target),
        chat_template_sha256=fingerprint(tokens["base"].chat_template),
        protocol=protocol,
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
