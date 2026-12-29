"""Fresh test of the first-layer D-key dependency into M4 transit keys."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from experiments.toy_completion_v1.audit import sha256, write_json
from experiments.toy_completion_v1.cases import excluded_input_ids
from experiments.toy_distributed_v1.run import load_json
from experiments.toy_shared_v1.edits import clean_coeff, run_edit, unit_random
from experiments.toy_shared_v1.run import bank, direction_controls

from .cases import CELLS, cubes
from .edits import bank_group, contrast, encoded, make_cube, view
from .run import STUDY, convert, exclude_past, load_setup
from .stats import draws, summary


def measure(cube, earlier, transit, association, bootstrap):
    per_cell, candidates = {}, {}
    for key in CELLS:
        arm = view(cube,key)
        source = bank_group(arm,earlier)[0]
        receiver = bank_group(arm,transit)[0]
        clean_b = clean_coeff(arm,receiver)
        baseline = arm.score(arm.clean["ER"])
        lesion, change = run_edit(arm,lesion=(bank(source),),capture=receiver)
        rescue, _ = run_edit(arm,lesion=(bank(source),),clamp=(bank(receiver,clean_b),))
        norm_r, _ = run_edit(arm,lesion=(bank(source),),
                             clamp=(bank(receiver,clean_b,unit_random(receiver,199025)),))
        replay, _ = run_edit(arm,clamp=(bank(receiver,change),))
        irrelevant, learned, receipt = direction_controls(source,arm,association,
                                                           [tuple(n[:3]) for n in (*earlier,*transit)])
        rand, _ = run_edit(arm,lesion=(bank(source,direction=unit_random(source,199038)),))
        low, _ = run_edit(arm,lesion=(bank(source,direction=irrelevant),))
        random_learned, _ = run_edit(arm,lesion=(bank(source,direction=learned[0]),))
        candidates[key]=receipt
        per_cell[key]=dict(native=baseline,lesion=lesion,rescue=rescue,replay=replay,
                           random=rand,irrelevant=low,learned=random_learned,norm_rescue=norm_r)
    result = {}
    for off in (8,10):
        cells = ("c0s9","c1s9",f"c0s{off}",f"c1s{off}")
        interaction = {k:contrast([per_cell[x][k] for x in cells],1) for k in per_cell[cells[0]]}
        loss = interaction["native"]-interaction["lesion"]
        restored = interaction["rescue"]-interaction["lesion"]
        rules = dict(loss=loss-.10*interaction["native"], norm=interaction["random"]-interaction["lesion"],
                     irrelevant=interaction["irrelevant"]-interaction["lesion"],
                     random_learned=interaction["learned"]-interaction["lesion"],
                     rescue=restored-.20*loss, norm_rescue=interaction["rescue"]-interaction["norm_rescue"],
                     replay=interaction["native"]-interaction["replay"])
        intervals={k:summary(v,bootstrap) for k,v in rules.items()}
        result[off]=dict(confirmed=all(v["ci95"][0]>0 for v in intervals.values()),checks=intervals,
                         effects={k:summary(v,bootstrap) for k,v in
                                  (interaction | {"loss":loss,"restored":restored}).items()})
    return dict(confirmation=result, per_cell=per_cell, controls=candidates)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("archive","discovery","main","prefix","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    torch.set_num_threads(2)
    world,enc,state,comps,_,association,_,manifest=load_setup(a)
    import data

    main_result=load_json(a.main/"result.json")
    plan_path=a.discovery/"plan.json"
    assert sha256(plan_path)==main_result["manifest"]["plan_sha256"]
    assert not main_result["manifest"]["smoke"]
    plan=load_json(plan_path)["plans"]["4"]
    excluded,sources=exclude_past()
    for region,outcome in ((a.discovery,load_json(plan_path)),(a.main,main_result),
                           (a.prefix, load_json(a.prefix/"result.json"))):
        receipt=region/"inputs.json"
        assert sha256(receipt)==outcome["manifest"]["inputs_sha256"]
        excluded.update(excluded_input_ids(load_json(receipt)))
        sources[str(receipt)]=sha256(receipt)
    a.out.mkdir(parents=True,exist_ok=False)
    plans={}
    for digit in (2,5):
        assert any(r["model"]==4 and r["digit"]==digit and r["group"]=="local" and
                   all(v["transit_detection"] for v in r["roles"].values()) for r in main_result["rows"])
        targets=[n for n in plan["positions"][str(digit)]["local"]["group"] if n[:2]==[1,"k_proj"]]
        assert targets
        plans[digit]=dict(earlier=[[0,"k_proj",182,data.dpos(digit)]],transit=targets)
    path=a.out/"plan.json"
    write_json(path,dict(plans=plans,protocol_sha256=sha256(STUDY/"OPERAND_MEDIATION.md"),
                         sealed_main_sha256=sha256(plan_path),model=4))
    path.chmod(0o444)
    inputs, output = [], []
    for digit, targets in plans.items():
        case = cubes(data,8 if a.smoke else 48,digit,"confirmation",819633+digit,excluded,shams=False)
        excluded.update(i for row in case["input_ids"] for i in row)
        inputs.append(convert(case))
        native=make_cube(4,world,comps,encoded(data,world,enc,state,case))
        result=measure(native,**targets,association=association["carry_propagation"],
                       bootstrap=draws(case["source_changed_d"].numpy()))
        file=a.out/f"digit{digit}.json"
        write_json(file,convert(result))
        output.append(dict(model=4,digit=digit,roles=result["confirmation"],raw_file=file.name,raw_sha256=sha256(file)))
        print("operand mediation",digit,{k:v["confirmed"] for k,v in result["confirmation"].items()},flush=True)
    write_json(a.out/"inputs.json",inputs)
    manifest.update(smoke=a.smoke,plan_sha256=sha256(path),inputs_sha256=sha256(a.out/"inputs.json"),prior=sources)
    write_json(a.out/"result.json",convert(dict(manifest=manifest,rows=output,plans=plans)))


if __name__=="__main__":
    main()
