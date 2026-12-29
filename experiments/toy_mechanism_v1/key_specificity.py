"""Check the fixed M4 transit-key subsets at digits 3 and 4."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from experiments.toy_completion_v1.audit import sha256, write_json
from experiments.toy_completion_v1.cases import excluded_input_ids
from experiments.toy_distributed_v1.run import load_json

from .cases import cubes
from .edits import encoded, make_cube
from .run import STUDY, convert, exclude_past, load_setup, measure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive","discovery","main","prefix","operand","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--smoke",action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    world, enc, state, comps, _, association, _, receipt = load_setup(args)
    import data

    original=load_json(args.discovery/"plan.json")
    plan=original["plans"]["4"]
    exclusions, sources=exclude_past()
    for region, file in ((args.discovery,"plan.json"),(args.main,"result.json"),(args.prefix,"result.json"),
                         (args.operand,"result.json")):
        resolved=region/"inputs.json"
        assert sha256(resolved)==load_json(region/file)["manifest"]["inputs_sha256"]
        sources[str(resolved)]=sha256(resolved)
        exclusions.update(excluded_input_ids(load_json(resolved)))
    args.out.mkdir(parents=True,exist_ok=False)
    selections={k:[n for n in plan["positions"][str(k)]["local"]["group"]
                   if n[:2]==[1,"k_proj"] and n[3]==data.epos(k)] for k in (3,4)}
    assert all(selections.values())
    planpath=args.out/"plan.json"
    write_json(planpath,dict(model=4,groups=selections,protocol_sha256=sha256(STUDY/"KEY_SPECIFICITY.md"),
                              main_plan_sha256=sha256(args.discovery/"plan.json")))
    planpath.chmod(0o444)
    inputs, rows=[],[]
    for digit, group in selections.items():
        case=cubes(data,8 if args.smoke else 48,digit,"confirmation",947206+digit,exclusions,shams=True)
        exclusions.update(i for row in case["input_ids"] for i in row)
        inputs.append(convert(case))
        cube=make_cube(4,world,comps,encoded(data,world,enc,state,case))
        row=measure(cube,case,plan,group,association["carry_propagation"],args.out)
        rows.append({**row,"group":"key_only"})
        print("key-only",digit,{k:v["transit_detection"] for k,v in row["roles"].items()},flush=True)
    path=args.out/"inputs.json"
    write_json(path,inputs)
    receipt.update(inputs_sha256=sha256(path),plan_sha256=sha256(planpath),smoke=args.smoke,prior=sources)
    write_json(args.out/"result.json",convert(dict(manifest=receipt,plans=selections,rows=rows)))


if __name__ == "__main__":
    main()
