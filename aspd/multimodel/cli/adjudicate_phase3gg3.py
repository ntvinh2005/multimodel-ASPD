"""Freeze discovery results and apply family-level GG3 causal decisions."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from aspd.multimodel.cli.evaluate_temporal_format import jsonl, seal, sealed
from aspd.multimodel.posthoc.artifacts import sha256_file, write_json
from aspd.multimodel.v3.phase3gg3 import positive, summarize

RULE = Path("configs/multimodel/aspd_v3/phase3gg3_rules.json")


def response(rows, family_min):
    out = {
        "population": len(rows),
        "families": len({r["family"] for r in rows}),
        "resolved": sum(
            abs(r["effect"]) > 10 * r["floor"] and r["effect"] * r["reference"] > 0 for r in rows
        ),
    }
    stats = {
        "signed": lambda r: r["effect"],
        "absolute": lambda r: abs(r["effect"]),
        "floor": lambda r: r["floor"],
        "learned": lambda r: r["learned"],
        "norm": lambda r: r["norm"],
        "learned_advantage": lambda r: abs(r["effect"]) - abs(r["learned"]),
        "norm_advantage": lambda r: abs(r["effect"]) - abs(r["norm"]),
    }
    for name, f in stats.items():
        out[name] = summarize(rows, f)
    out["qualified"] = (
        out["families"] >= family_min
        and out["resolved"] >= 0.9 * out["population"]
        and all(positive(out[k]) for k in ("learned_advantage", "norm_advantage"))
    )
    return out


def content(rows, n):
    by = defaultdict(list)
    for r in rows:
        if r.get("o_learned_peer") is None:
            continue
        for d in r.get("readouts", []):
            by[(d["matrix"], d["id"])].append({"family": r["family"], **d})
    out = {}
    for (matrix, id_), block in by.items():
        x = response(block, n)
        restore = summarize(block, lambda row: row["attenuation"])
        out[f"{matrix}/{id_}"] = {
            **x,
            "attenuation": restore,
            "qualified": x["qualified"] and positive(restore),
            "matrix": matrix,
            "id": id_,
            "identity_exact": all(row["identity"] == 0 for row in block),
        }
    return out


def convergence(rows, n):
    by = defaultdict(list)
    for r in rows:
        for value in r.get("receivers", []):
            by[(value["id"], r["selected"])].append({"family": r["family"], **value})
    out = {}
    for (id_, selected), block in by.items():
        x = {}
        for arm in ("q", "v"):
            shaped = [
                {
                    "family": b["family"],
                    "effect": b["arms"][arm],
                    "reference": b[f"{arm}_reference"],
                    "floor": b[f"{arm}_floor"],
                    "learned": b["arms"][f"learned_{arm}"],
                    "norm": b["arms"][f"norm_{arm}"],
                }
                for b in block
            ]
            x[arm] = response(shaped, n)
        x["joint"] = summarize(block, lambda r: r["arms"]["joint"])
        x["interaction"] = summarize(block, lambda r: r["interaction"])
        x["restore_parity"] = all(
            r["arms"]["q"] == r["arms"]["v_restored"] and r["arms"]["v"] == r["arms"]["q_restored"]
            for r in block
        )
        d = defaultdict(list)
        for b in block:
            for c in b["down"]:
                d[str(c["id"])].append({"family": b["family"], **c})
        x["down_restoration"] = {
            key: summarize(
                z, lambda r: math.copysign(1.0, r["joint"]) * (r["joint"] - r["with_o_restored"])
            )
            for key, z in d.items()
        }
        x["selected"] = selected
        x["qualified"] = all(x[k]["qualified"] for k in ("q", "v")) and x["restore_parity"]
        out[f"{id_}:{'selected' if selected else 'alternate'}"] = x
    return out


def staged(rows, n):
    out = {}
    parents = [r for r in rows if r.get("peer_parent") is not None]
    shaped = [
        {
            "family": r["family"],
            "effect": r["v_effect"],
            "reference": r["v_effect"],
            "floor": r["v_floor"],
            "learned": r["v_learned"],
            "norm": r["v_norm"],
        }
        for r in parents
    ]
    out["upstream"] = response(shaped, n)
    by = defaultdict(list)
    for r in parents:
        for o in r.get("o", []):
            by[o["id"]].append({"family": r["family"], **o})
    for k, block in by.items():
        x = response(block, n)
        x["zero_restoration"] = all(r["restored"] == 0 for r in block)
        x["qualified"] = x["qualified"] and x["zero_restoration"] and out["upstream"]["qualified"]
        out[str(k)] = x
    return out


def functional(rows, n):
    by = defaultdict(list)
    for r in rows:
        by[r["contrast"]].append(r)
    out = {}
    for k, rs in by.items():
        tested = [r for r in rs if "o_effect" in r]
        resolved = [
            r for r in tested if r["fraction"] is not None and r["learned_fraction"] is not None
        ]
        cell = {
            "population": len(rs),
            "tested": len(tested),
            "resolved": len(resolved),
            "formats": {
                f: sum(r["format"] == f for r in resolved) for f in ("day_first", "month_first")
            },
        }
        for key in (
            "v_delta",
            "o_effect",
            "full_effect",
            "floor",
            "full_floor",
            "attention_mass",
            "absolute_rate",
        ):
            cell[key] = summarize(tested, lambda r, key=key: r[key])
        for key, read in {
            "fraction": lambda r: r["fraction"],
            "learned_fraction": lambda r: r["learned_fraction"],
            "norm_fraction": lambda r: r["norm_fraction"],
            "learned_advantage": lambda r: r["fraction"] - r["learned_fraction"],
            "norm_advantage": lambda r: r["fraction"] - r["norm_fraction"],
        }.items():
            cell[key] = summarize(resolved, read)
        cell["coactive_families"] = len({r["family"] for r in tested})
        cell["qualified"] = (
            cell["fraction"]["n"] >= n
            and len(resolved) >= 0.9 * len(tested)
            and all(
                positive(cell[key]) for key in ("fraction", "learned_advantage", "norm_advantage")
            )
        )
        out[k] = cell
    return out


def pair_g8(a, b, stats):
    def eligible_by_anchor(rows):
        return {
            (r["family"], r["id"], r["source_anchor"], r["receiver_anchor"]): r["fraction"]
            for r in rows
            if r["contrast"] == "month"
            and r.get("fraction") is not None
            and r.get("learned_fraction") is not None
        }

    x, y = eligible_by_anchor(a), eligible_by_anchor(b)
    conditions = [
        {"family": key[0], "difference": x[key] - y[key]} for key in sorted(set(x) & set(y))
    ]
    e = summarize(conditions, lambda r: r["difference"])
    margin = json.loads(RULE.read_text())["g8"]["equivalence_fraction_margin"]
    return {
        "difference": e,
        "exact_paired_prompts": len(conditions),
        "equivalence_margin": margin,
        "both_qualified": all(stats[f]["month"]["qualified"] for f in ("gemma", "granite")),
        "equivalent": e["n"] >= 12
        and all(stats[f]["month"]["qualified"] for f in ("gemma", "granite"))
        and e["ci95"][0] > -margin
        and e["ci95"][1] < margin,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--confirmation", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--freeze", action="store_true")
    p.add_argument("--plan", type=Path)
    a = p.parse_args()
    _, psha = sealed(a.confirmation)
    summary = {}
    targets = {}
    seals = {}
    plansha = None
    if a.plan:
        _, plansha = sealed(a.plan)
    raw_function = {}
    split = "discovery" if a.freeze else "confirmation"
    for model in ("gemma", "granite"):
        for mode, compute in (
            ("convergence", convergence),
            ("downstream", content),
            ("staged", staged),
            ("functional", functional),
        ):
            path = a.runs / f"{mode}-{model}-{split}"
            if not (path / "COMPLETE").is_file():
                continue
            m, msha = sealed(path)
            if m["split"] != ("gg_discovery" if a.freeze else "gg3_confirmation") or m[
                "ruleSha256"
            ] != sha256_file(RULE):
                raise ValueError("run split or protocol mismatch")
            if (
                not a.freeze
                and mode in ("convergence", "downstream")
                and m["planSha256"] != plansha
            ):
                raise ValueError("new target ran without its nomination seal")
            key = f"{model}:{mode}"
            seals[key] = msha
            readings = list(jsonl(path / "records.jsonl"))
            table = compute(readings, 4 if a.freeze else 12)
            summary[key] = table
            if mode == "functional":
                raw_function[model] = readings
            if a.freeze and mode == "convergence":
                targets[key] = [
                    int(k.split(":")[0])
                    for k, v in table.items()
                    if k.endswith(":alternate") and v["qualified"]
                ]
            if a.freeze and mode == "downstream":
                candidates = {}
                for matrix in ("mlp_gate", "mlp_up", "mlp_down"):
                    subset = [v for v in table.values() if v["qualified"] and v["matrix"] == matrix]
                    candidates[matrix] = (
                        [max(subset, key=lambda r: r["absolute"]["mean"])["id"]] if subset else []
                    )
                targets[key] = candidates
    if set(raw_function) == {"gemma", "granite"}:
        summary["g8_pair"] = pair_g8(
            raw_function["gemma"],
            raw_function["granite"],
            {model: summary[f"{model}:functional"] for model in raw_function},
        )
    a.output.mkdir(exist_ok=False)
    write_json(a.output / "summary.json", summary)
    seal(
        a.output,
        {
            "kind": split,
            "confirmationSha256": psha,
            "ruleSha256": sha256_file(RULE),
            "sources": seals,
            "targets": targets,
        },
        ["summary.json"],
    )
    print(json.dumps(targets))


if __name__ == "__main__":
    main()
