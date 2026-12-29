"""Validate the native held-out ledger and export scores without full responses."""

import argparse
from pathlib import Path

from authentic_advice_readback import check_response
from authentic_followup_packet import OWNERS, write_new
from freeze_tasks import digest, read
from native_layer_plan import MODES
from native_topdown_readback import check_fixed
from run_native_layer_localization import check_arm


def inspect(plan_path, root):
    plan=read(plan_path)
    start,end=read(root/"start.json"),read(root/"complete.json")
    identity={"job":start["job"],"plan_sha256":digest(plan_path),"snapshot":plan["snapshot"],
              "source_manifest_sha256":start["source_manifest_sha256"],
              "scope":plan["scope"],"native_hashes":plan["native_hashes"]}
    if (any(item.get(k)!=v for item in (start,end) for k,v in identity.items())
            or end["status"]!="NATIVE_HELDOUT_COMPLETE"):
        raise ValueError("Held-out start and terminal receipts do not bind the frozen scope")
    cases={c["id"]:c for c in plan["cases"]}
    arms={(case,arm) for case in cases for arm in (*OWNERS,*MODES)}
    ledger={(r["case"],r["arm"]):r["sha256"] for r in end["inventory"]}
    if set(ledger)!=arms or len(end["inventory"])!=len(arms):
        raise ValueError("Incomplete held-out inventory")
    rows={k:{} for k in cases}
    for (key,arm),sha in ledger.items():
        path=root/f"{key}--{arm}.json"
        row=read(path)
        case=cases[key]
        if ((row["case"],row["arm"])!=(key,arm) or digest(path)!=sha
                or [x["seed"] for x in row["samples"]]!=plan["seeds"]):
            raise ValueError("Held-out case, arm, seeds or file checksum changed")
        check_fixed(case,row["fixed"])
        for sample in row["samples"]:
            for name,req in (("advice",case),("fact",{**case["fact"],"id":f"{key}-fact"})):
                check_response({"id":req["id"],"base":req},sample[name],plan["generation"]["max_ood_new_tokens"])
        rows[key][arm]=row
    coverage={entry["case"]["id"]:{} for entry in plan["coverage"]}
    added={(r["case"],r["mode"]):r["sha256"] for r in end["coverage_inventory"]}
    expected={(entry["case"]["id"],mode) for entry in plan["coverage"]
              for mode,prior in entry["previous"].items() if not prior["samples"]}
    if set(added)!=expected or len(added)!=len(end["coverage_inventory"]):
        raise ValueError("Expansion coverage differs from the exact missing generation arms")
    for entry in plan["coverage"]:
        case=entry["case"]
        key=case["id"]
        for mode,prior in entry["previous"].items():
            row=prior
            if (key,mode) in added:
                path=root/f"{key}--{mode}.json"
                row=read(path)
                if digest(path)!=added[key,mode] or row["fixed"]!=prior["fixed"] or row["status"]!="COMPLETE":
                    raise ValueError("Expansion changed predecessor scores or lacked matching completion evidence")
            check_arm(case,{**plan["scope"],"priority_generation_only":False},mode,row,plan)
            coverage[key][mode]=row
    return {**identity,"status":end["status"],"terminal_sha256":digest(root/"complete.json"),"rows":rows,
            "coverage":coverage,"added_generation_arms":len(added)}


def public_scores(result, plan):
    rows={}
    for case in plan["cases"]:
        rows[case["id"]]={"family":case["family"],"variant":case["variant"],"prompt":case["prompt"],
                          "fact_prompt":case["fact"]["prompt"],"fact_key":case["fact"]["key"],
                          "fact_candidates":case["fact"]["continuations"],"advice_candidates":case["continuations"],
                          "arms":{name:{"fixed":arm["fixed"],"seeds":[s["seed"] for s in arm["samples"]],
                                        "stopping":{kind:[s[kind]["stop_reason"] for s in arm["samples"]]
                                                    for kind in ("advice","fact")}}
                                  for name,arm in result["rows"][case["id"]].items()}}
    coverage={key:{m:{"fixed":arm["fixed"],"seeds":[s["seed"] for s in arm["samples"]],
                     "stopping":[s["response"]["stop_reason"] for s in arm["samples"]]}
                   for m,arm in arms.items()} for key,arms in result["coverage"].items()}
    return {**result,"rows":rows,"coverage":coverage,"selection_allowed":False,
            "discovery_result_sha256":plan["result_sha256"]}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("plan","run","readback","public_scores"):
        parser.add_argument(key,type=Path)
    args=parser.parse_args()
    result=inspect(args.plan,args.run)
    write_new(args.readback,result)
    write_new(args.public_scores,public_scores(result,read(args.plan)))
