"""Print a compact provenance-preserving readback of the measured quantities."""

import argparse
import json
from pathlib import Path

from export_gender_diff import OWNERS, read


def label(node):
    stage=node[0].split(".")
    return f"L{stage[2]} {stage[-1].replace('_proj','').upper()} {node[1]} @{node[2]}"


def number(x):
    return "unmeasured" if x is None else f"{x:+.6f}"


def table(data):
    run=data["downstream"]
    for owner, rows in run.get("transport",{}).items():
        for row in rows:
            print(owner,label(row["receiver"]),number(row["exact_e_difference"]))
            for h in sorted(row["heads"],key=lambda h:-abs(h["receiver_read_on_observed_delta"]))[:5]:
                print("  ","head",h["query_head"],"kv",h["kv_head"],
                      "attention",number(h["clean_probability_at_key"]),number(h["ablated_probability_at_key"]),
                      "read",number(h["receiver_read_on_observed_delta"]))
    for row in run.get("eq27",[]):
        print("Eq27",row["split"],row["axis"],row["anchor"],row["owner"],number(row["eq27"]),
              [sum(y["g"] for y in row[k]) for k in ("positive","negative")])
    for key, scope in data["scopes"].items():
        if "downstream_walks" not in scope:
            continue
        print(key)
        for name, path in scope["downstream_walks"].items():
            print(name, " → ".join(label(n) for n in path))
        for e in scope["edges"]:
            if e["job"]!=run["job"] or "exact_total_dependency" not in e:
                continue
            print(label(e["from"]), "→", label(e["to"]),
                  [e["owners"].get(m,{}).get("rank") for m in OWNERS],
                  [number(e["owners"].get(m,{}).get("E")) for m in OWNERS],
                  [number(e["exact_total_dependency"].get(m,{}).get("exact_e_difference")) for m in OWNERS])
        if scope["fixed_path_checks"]:
            print("mediation")
            for name,row in scope["fixed_path_checks"].items():
                for model,e in row["cancellation"].items():
                    print(name,model,*(number(e[k]) for k in ("native","source_swap","group_cancelled")))
    for key,case in run["generation"].items():
        print(key)
        print("counts", {m:sum(len(k["responses"]) for k in a.values()) for m,a in case["owners"].items()})
        print("fixed",json.dumps({m:{n:(v["fixed"] or {}).get("mean_margin_clean_minus_ablated")
                                   for n,v in a.items() if isinstance(v["fixed"],dict)}
                                  for m,a in case["owners"].items()}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("evidence",type=Path)
    table(read(p.parse_args().evidence))
