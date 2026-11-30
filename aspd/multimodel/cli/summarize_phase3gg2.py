"""Summarize paired ASPD edge controls and freeze downstream measurements."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from aspd.multimodel.cli.evaluate_temporal_format import jsonl, seal, sealed
from aspd.multimodel.posthoc.artifacts import write_json
from aspd.multimodel.v3.deep_temporal import paired_bootstrap

MODELS = ("gemma", "granite")


def by_fam(rows, fn):
    return paired_bootstrap((r["family"], fn(r)) for r in rows)


def positive(data):
    return data["ci95"] is not None and data["ci95"][0] > 0


def v_edge(rows):
    rows = [r for r in rows if r["selected"] and r["learned"] is not None]
    out = {"cases": len(rows), "resolved": sum(r["resolved"] for r in rows)}
    for name, fn in {
        "signed": lambda r: r["o_native"],
        "abs": lambda r: abs(r["o_native"]),
        "learned": lambda r: abs(r["learned"]),
        "norm": lambda r: abs(r["norm_control"]),
        "floor": lambda r: r["floor"],
        "between_shape_floor": lambda r: r["different_shape_floor"],
        "learned_advantage": lambda r: abs(r["o_native"]) - abs(r["learned"]),
        "norm_advantage": lambda r: abs(r["o_native"]) - abs(r["norm_control"]),
    }.items():
        out[name] = by_fam(rows, fn)
    return out


def down_edges(rows):
    out = defaultdict(list)
    for r in rows:
        if not r["selected"] or r["o_learned"] is None:
            continue
        for d in r["down"]:
            out[d["id"]].append({"family": r["family"], **d})
    result = {}
    for key, rs in out.items():
        x = {
            "cases": len(rs),
            "resolved": sum(abs(r["o_only"]) > 10 * r["same_shape_floor"] for r in rs),
        }
        for name, fn in {
            "signed": lambda r: r["o_only"],
            "abs": lambda r: abs(r["o_only"]),
            "learned_advantage": lambda r: abs(r["o_only"]) - abs(r["learned"]),
            "norm_advantage": lambda r: abs(r["o_only"]) - abs(r["norm"]),
            "attenuation": lambda r: (
                math.copysign(1.0, r["o_only"]) * (r["native_total"] - r["with_o_restored"])
            ),
            "floor": lambda r: r["same_shape_floor"],
        }.items():
            x[name] = by_fam(rs, fn)
        result[key] = x
    return result


def qualified(stats, families):
    return (
        stats["abs"]["n"] >= families
        and stats["resolved"] >= 0.9 * stats["cases"]
        and positive(stats["learned_advantage"])
        and positive(stats["norm_advantage"])
    )


def arms_by_case(path, k):
    aliases = {}
    for r in jsonl(path / "records.jsonl"):
        aliases.setdefault(r["record"], {})[r["arm"]] = r
    a, learned_key, n = (f"top{k}", f"learned{k}", f"norm{k}")
    eligible = [case for case in aliases.values() if all(m in case for m in (a, learned_key, n))]
    result = {"cases": len(eligible), "resolved": sum(x[a]["resolved"] for x in eligible)}
    for key, f in {
        "route": lambda x: x[a]["route_native"],
        "recovery": lambda x: x[a]["recovery"] or 0.0,
        "learned_advantage": lambda x: x[a]["route_native"] - x[learned_key]["route_native"],
        "norm_advantage": lambda x: x[a]["route_native"] - x[n]["route_native"],
    }.items():
        result[key] = paired_bootstrap(
            (x[a]["family"], f(x))
            for x in eligible
            if key != "recovery" or x[a]["recovery"] is not None
        )
    result["qualified"] = (
        result["route"]["n"] >= 12
        and result["resolved"] >= 0.9 * result["cases"]
        and positive(result["learned_advantage"])
        and positive(result["norm_advantage"])
    )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--freeze", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--lock-down", action="store_true")
    p.add_argument("--down-lock", type=Path)
    args = p.parse_args()
    lock, sha = sealed(args.freeze)
    down_lock = {}
    if args.down_lock:
        dl, _ = sealed(args.down_lock)
        down_lock = dl["targets"]
    result = {}
    for model in MODELS:
        result[model] = {}
        vpath = args.runs / f"v-{model}-{'geometry' if args.lock_down else 'confirmation'}"
        if (vpath / "COMPLETE").is_file():
            _, _ = sealed(vpath)
            raw = list(jsonl(vpath / "records.jsonl"))
            for o in lock["targets"][model]["v"]:
                tested = [r for r in raw if r.get("o_id") == o]
                edge = v_edge(tested)
                downstream = down_edges(tested)
                if args.lock_down:
                    candidates = [
                        f
                        for f, x in downstream.items()
                        if qualified(x, 4) and positive(x["attenuation"])
                    ]
                    result[model][str(o)] = sorted(
                        candidates, key=lambda f: -downstream[f]["abs"]["mean"]
                    )[:1]
                else:
                    result[model][str(o)] = {
                        "v_to_o": edge,
                        "v_qualified": qualified(edge, 12),
                        "qualified_downstream": {
                            str(f): {
                                **downstream[f],
                                "qualified": qualified(downstream[f], 12)
                                and positive(downstream[f]["attenuation"]),
                            }
                            for f in down_lock.get(model, {}).get(str(o), [])
                            if f in downstream
                        },
                    }
        if not args.lock_down and lock["targets"][model]["q"]:
            q = args.runs / f"q-{model}-confirmation"
            if (q / "COMPLETE").exists():
                _, _ = sealed(q)
                result[model]["q"] = arms_by_case(q, len(lock["targets"][model]["q"]))
    args.output.mkdir(exist_ok=False)
    write_json(args.output / "summary.json", result)
    md = {
        "freezeSha256": sha,
        "mode": "down-nominations" if args.lock_down else "confirmation-adjudication",
    }
    if args.lock_down:
        md["targets"] = result
    seal(args.output, md, ["summary.json"])
    print(json.dumps(result))


if __name__ == "__main__":
    main()
