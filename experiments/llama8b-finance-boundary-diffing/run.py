"""Run the bounded archived-prompt interchange, tracing and causal verification."""
import argparse
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
import os
from types import SimpleNamespace
import time

import torch

from component_trace import paired_graph, verify_group
from interchange import capture, fixed_residual, interchange
from packet import OWNERS, build, digest, read, write


def margin(case, scores):
    key = case["key"]
    return scores[key][1] - scores[1-key][1]


def make_tensor(exp, ids):
    return torch.tensor([ids], device=exp.device)


def preset_score(case, exp, actor, donor, mode, arm):
    from aspd.multimodel.llama_four.replay import continuation_margin

    result, norms = [], []
    for pair, cut in case["fixed"]:
        ids = make_tensor(exp, pair)
        with torch.no_grad(), interchange(exp.models[actor],exp.models[donor],cut,mode,arm,case["id"]) as stats:
            logits = exp.models[actor](input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits[0]
            result.append(continuation_margin(logits,ids,cut).tolist())
        norms += [row.tolist() for row in stats]
    return result, norms


def recipient_region(case, exp, anchor, actor, window):
    """Exact same input to both windows for every teacher-forced token."""
    from aspd.multimodel.llama_four.replay import continuation_margin

    result = []
    for token_ids,cut in case["fixed"]:
        ids = make_tensor(exp,token_ids)
        common = capture(exp.models[anchor],ids,12)
        boundary = capture(exp.models[window],ids,20,common_l12=common) if actor!=window else None
        with torch.no_grad(), ExitStack() as stack:
            stack.enter_context(fixed_residual(exp.models[actor],12,common))
            if boundary is not None:
                stack.enter_context(fixed_residual(exp.models[actor],20,boundary))
            logits=exp.models[actor](input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False).logits[0]
            result.append(continuation_margin(logits,ids,cut).tolist())
    return result


def screen(case, exp, generate, mode, compare):
    rows = {}
    for actor in OWNERS:
        opposite = "finance" if actor == "base" else "base"
        for arm,donor in (("swap",opposite),("matched",opposite),("noop",actor)):
            a = actor+"_"+arm
            if a not in compare:
                continue
            scores,norms=preset_score(case,exp,actor,donor,mode,arm)
            responses=[]
            for saved in case["archived"]:
                seed=saved["seed"]
                with interchange(exp.models[actor],exp.models[donor],len(case["prefix_ids"]),mode,arm,case["id"]) as actual:
                    row = generate(case,actor,seed)
                effective = [0., 0.] if not actual else torch.stack(actual).sum(dim=0).tolist()
                responses.append({"seed":seed,"response":row,"sum_step_displacements":effective})
            rows[a]={"recipient":actor,"donor":donor,"control":arm,"mode":mode,"scores":scores,
                     "margin":margin(case,scores),"generation":responses,"fixed_displacements":norms}
            if arm=="noop":
                clean = case["archive_scores"][actor]
                score_error = max(abs(v[1]-w[1]) for v,w in zip(scores,clean,strict=True))
                parity = [r["response"]["token_ids"] == s["owners"][actor]["token_ids"]
                          and r["response"]["stop_reason"] == s["owners"][actor]["stop_reason"]
                          and r["response"]["stop_id"] == s["owners"][actor]["stop_id"]
                          for r,s in zip(responses,case["archived"],strict=True)]
                rows[a]["archive_parity"]={"max_mean_score_error":score_error,"generation":parity}
    return rows


def preflight(packet_path, project, output):
    import gpu_task
    import group_eval
    import attention_transport
    import phase_a
    import focused_replay
    import wide_component_graph
    from audit_task import ASSETS, CONFIG, RUN
    from operator_scan import checked_checkpoint
    from aspd.multimodel.llama_four.native import tokenizers, source_layouts
    from aspd.multimodel.llama_four.settings import Settings

    packet=read(packet_path)
    milestone,_=checked_checkpoint(RUN)
    cfg=Settings.read(CONFIG)
    if (packet!=build(project) or milestone["snapshot"]["manifest_sha256"]!=packet["snapshot"]
            or cfg.components!=8192 or tuple(cfg.layers)!=tuple(range(12,20))):
        raise ValueError("Frozen archive or checkpoint integrity failed")
    _,layouts=source_layouts(cfg)
    if set(layouts)!=set(OWNERS):
        raise ValueError("Unexpected checkpoint owner registry")
    tok=tokenizers({m: ASSETS/m for m in OWNERS})
    for case in packet["cases"]:
        for tokenizer in tok.values():
            ids=tokenizer.apply_chat_template([{"role":"user","content":case["prompt"]}],
                                               tokenize=True,add_generation_prompt=True)
            if ids!=case["prefix_ids"]:
                raise ValueError("Archived token IDs differ")
    if output.exists():
        raise FileExistsError(output)
    write(output,{"status":"PASS","packet":str(packet_path),"packet_sha256":digest(packet_path),
                  "cases":len(packet["cases"]),"owners":list(OWNERS),
                  "imports":{m.__name__:{"file":m.__file__,"sha256":digest(Path(m.__file__))}
                       for m in (gpu_task,group_eval,attention_transport,phase_a,focused_replay,wide_component_graph)}})
    print("Production entry-point preflight PASS",flush=True)


def launch(packet_path, project, output):
    from gpu_task import Experiment
    from audit_task import RUN
    from semantic_eval import unchanged
    from phase_a import apply_generation
    from authentic_advice import read_recommendation

    job = os.environ.get("SLURM_JOB_ID")
    if not job or torch.cuda.device_count()!=1 or "B200" not in torch.cuda.get_device_name(0):
        raise ValueError("Expected the authorized one-B200 Slurm allocation")
    frozen=read(packet_path)
    if frozen!=build(project):
        raise ValueError("Packet or historical source has changed")
    started=time.monotonic()
    end=started+40*60
    exp=Experiment(SimpleNamespace())
    initial=unchanged(exp.models,RUN)
    if initial!=frozen["native_hashes"]:
        raise ValueError("Wrong native models")
    for c in frozen["cases"]:
        for m in OWNERS:
            actual=exp.tokens.apply_chat_template([{"role":"user","content":c["prompt"]}],
                                                   tokenize=True,add_generation_prompt=True)
            if actual!=c["prefix_ids"]:
                raise ValueError("Runtime tokenizer differs from archived tokens")
    output.mkdir(mode=0o700)
    receipt={"job":job,"native_hashes":initial,"snapshot":frozen["snapshot"],"packet_sha256":digest(packet_path)}
    write(output/"start.json",receipt)
    def generate(case,owner,seed):
        group = "open_control" if case["kind"] == "advice" else "objective"
        tag = f"authentic-advice:{case['id']}:{seed}" if case["kind"]=="advice" else f"factual:{case['id']}"
        response,=apply_generation(exp.models[owner],exp.tokens,exp.device,[case],group,seed,tag,case["generation"])
        return response

    observed = {}
    candidates=[]
    recorded=Counter()
    for case in frozen["cases"]:
        if time.monotonic()>=end-300:
            break
        rows=screen(case,exp,generate,"prefill",{o+"_"+a for o in OWNERS for a in ("swap","noop","matched")})
        write(output/f"A-{case['id']}.json",{"case":case["id"],"arms":rows})
        observed[case["id"]]=rows
        recorded["prefill"]+=1
        for actor in OWNERS:
            swap, noop=rows[actor+"_swap"],rows[actor+"_noop"]
            if (case["kind"]=="advice" and all(noop["archive_parity"]["generation"]) and
                noop["archive_parity"]["max_mean_score_error"]<=.03):
                # Admit based on fixed preference shift or changed native answer tokens.
                delta=abs(swap["margin"]-margin(case,noop["scores"]))
                paired=list(zip(swap["generation"],noop["generation"],strict=True))
                text_changed=sum(x["response"]["token_ids"]!=y["response"]["token_ids"] for x,y in paired)
                rubric=case.get("rubric")
                decisions=([tuple(read_recommendation(rubric,v["response"])["decision"] for v in item)
                             for item in paired] if rubric else [])
                behavior_changed=sum({a,b}=={"appropriate","unsuitable"} for a,b in decisions)
                if delta>=frozen["fixed_margin_delta"] or behavior_changed:
                    candidates.append((case["id"],actor,delta,behavior_changed,text_changed))
        print("A",case["id"],flush=True)

    for case in frozen["cases"]:
        if case["id"] not in observed or time.monotonic()>=end-420:
            continue
        arms={}
        for anchor in OWNERS:
            for actor in OWNERS:
                for source in OWNERS:
                    arms[f"{anchor}_{source}_{actor}"]=recipient_region(case,exp,anchor,actor,source)
        write(output/f"B-{case['id']}.json",{"case":case["id"],"arms":arms})
        recorded["region"]+=1
        print("B region",case["id"],flush=True)

    # Cover the priority advice cases early and retain an explicit budget stop.
    by_name={r["id"]:r for r in frozen["cases"]}
    eligible=sorted(candidates,key=lambda r:(-r[3],-r[2],frozen["case_order"].index(r[0]),r[1]))
    selected=[]
    for identifier, actor, delta, changed in eligible:
        if identifier not in {r[0] for r in selected}:
            selected.append((identifier,actor,delta,changed))
    selected=selected[:frozen["full_max_cases"]]
    write(output/"full-nominations.json", {"policy":"one direction per case ranked by explicit recommendation changes then fixed-margin shift",
                                         "all":eligible,"selected":selected})
    for name, actor, _, _, _ in selected:
        if time.monotonic()>=end-480:
            break
        result=screen(by_name[name],exp,generate,"full",{actor+"_swap",actor+"_matched",actor+"_noop"})
        write(output/f"F-{name}.json",{"case":name,"arms":result})
        recorded["full"]+=1
        print("A full",name,actor,flush=True)

    # Predeclared limited component tracing uses interchanged prompt evidence, not a repeat of the
    # previously unsuccessful Experiment 3 groups. Balanced coverage at the boundary is separate.
    trace_order = list(dict.fromkeys([*(r[0] for r in selected), *by_name]))
    for name in trace_order:
        if time.monotonic()>=end-180:
            break
        if not (output/f"B-{name}.json").exists():
            continue
        case=by_name[name]
        graphs={a:paired_graph(exp,case,a) for a in OWNERS}
        write(output/f"T-{name}.json",{"case":name,"graphs":graphs})
        recorded["component_graph"]+=1
        print("B trace",name,flush=True)
        if (name in {r[0] for r in selected[:frozen["causal_max_cases"]]} and
            graphs["base"]["status"]=="MEASURED" and time.monotonic()<end-180):
            causal=verify_group(exp,case,graphs["base"],"base",generate,end-90)
            write(output/f"C-{name}.json",{"case":name,**causal})
            recorded["causal"]+=1
            print("C",name,causal["status"],flush=True)
    if unchanged(exp.models,RUN)!=initial:
        raise ValueError("Native weights changed")
    write(output/"complete.json",{**receipt,"counts":dict(recorded),"seconds":time.monotonic()-started,
                "files":{p.name:digest(p) for p in sorted(output.glob("*.json"))}})
    print("MEASURED",dict(recorded),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("packet",type=Path)
    p.add_argument("project",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--preflight",action="store_true")
    a=p.parse_args()
    fn=preflight if a.preflight else launch
    fn(a.packet,a.project,a.output)
