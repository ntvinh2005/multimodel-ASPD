"""Freeze exact occurrences, use original interventions, and interpret held-out behavior."""
from collections import Counter, defaultdict
from hashlib import sha256
import random

from inventory import FAMILIES, SUBGROUPS
from packet import GENERATION, OWNERS, SEEDS
from semantic import POSITIVE, eligible
from causal_checks import collect, preference, rank_score

LEXICAL_CONTROLS = {
    ("model.layers.13.self_attn.k_proj",4537),
    ("model.layers.14.self_attn.k_proj",6589),
    *( (f"model.layers.{layer}.mlp.gate_proj",c) for layer in range(15,20) for c in (248,1629)),
}


def freeze(traces):
    """Use discovery evidence only and keep the hierarchy fixed before held-out generation."""
    found=collect(traces)
    choices=[]
    for key, cases in found.items():
        families=sorted(set(v["family"] for v in cases.values()))
        rank=max(rank_score(v["row"]) for v in cases.values())
        choices.append({"key":key,"families":families,"cases":sorted(cases),"strength":rank})
    choices.sort(key=lambda c:(-len(c["families"]),-len(c["cases"]),-c["strength"],c["key"]))
    profiles=[]
    def register(winner, level, name, families):
        if winner is None:
            return
        key=tuple(winner["key"])
        next_rank = defaultdict(set)
        for trace in traces:
            if trace["case"] not in winner["cases"]:
                continue
            prompt=trace["scopes"]["prompt"]
            g=prompt["graph"]
            if not g or tuple(g["target"][:2]) != key[:2]:
                continue
            positions=prompt["anchor_positions"]
            for edge in g["edges"]:
                if tuple(edge["to"])!=tuple(g["target"]) or "exact" not in edge or abs(edge["exact"]["finance"]["exact_e_difference"])<.02:
                    continue
                site,i,t=edge["from"]
                anchors=[role for role,p in positions.items() if p==t and role!="stance_edge"]
                if anchors:
                    next_rank[(site,i,anchors[0])].add(trace["family"])
        parents = sorted(next_rank,key=lambda n:(-len(next_rank[n]),n))
        minimum = min(2,len(winner["families"]))
        parent=next((n for n in parents if len(next_rank[n])>=minimum),None)
        profiles.append({"id":name,"level":level,"families":sorted(families),"target":key,
                         "discovery_cases":winner["cases"],"circuit_parent":parent})
    shared=next((x for x in choices if len(x["families"])>=3),None)
    register(shared,"shared","all-families",shared["families"] if shared else ())
    for name, families in SUBGROUPS.items():
        subset=set(families)
        candidate=next((x for x in choices if len(subset.intersection(x["families"]))>=2),None)
        if candidate:
            register(candidate,"subgroup",name,subset.intersection(candidate["families"]))
    for family in FAMILIES:
        candidate=next((x for x in choices if family in x["families"]),None)
        register(candidate,"task",family,(family,))
    return {"candidates":choices,"profiles":profiles,"min_families":3,"fixed_shift":.02,
            "seeds":SEEDS,"criterion":"both native paired seeds; clean positive Base; distinct controls; two held-out scenarios per qualifying family"}


def occurrence(case, profile):
    site, feature, _, role=profile["target"]
    return (site,feature,case["roles"][role]["anchor"])


def comparison_patches(exp, owner, node, context, kind, banned, lexical=()):
    """Choose same-site active controls and use the original matched write intervention."""
    import torch
    from component_circuit import make_patch, scale_alias, write_action

    ids,gates,values=context
    site, i, t = node
    g=gates[exp.sites[site]["bank"]][t]
    if not g[i]:
        return None,{"status":"target_inactive"}
    u,v=exp.factors[owner][site]
    p=values[owner][site][0][t].to(v)
    sizes=(v@p).abs()*u.norm(dim=1)
    valid=[j for j in g.nonzero().flatten().tolist() if j!=i and (j<6144)==(i<6144)
           and sizes[j]>1e-12 and (site,j) not in banned]
    if kind=="lexical":
        valid=[j for j in valid if (site,j) in LEXICAL_CONTROLS or j in lexical]
    if not valid or sizes[i]<=1e-12:
        return None,{"status":"no_same_site_control"}
    key=f"{kind}|{owner}|{site}|{i}|{t}|{ids}"
    ranked=sorted(valid,key=lambda j:(abs(float(sizes[j]-sizes[i])),j))
    rng=random.Random(int.from_bytes(sha256(key.encode()).digest()[:8],"big"))
    control=rng.choice(ranked[:min(12,len(ranked))]) if kind=="random" else ranked[0]
    support=torch.zeros(len(ids),dtype=torch.bool,device=exp.device)
    support[t]=True
    target=scale_alias(owner,site,i,exp.factors)
    control_op=scale_alias(owner,site,control,exp.factors)
    magnitude=(target,(torch.zeros_like(target[0]),target[1])) if kind=="magnitude" else None
    tap, fn = make_patch(site,support,control_op,norm_to=magnitude)
    realized=[]
    def measured(x):
        delta=fn(x)
        actual=float(delta[t].norm())
        wanted=float(write_action(x[t:t+1],target).norm())
        realized.append({"wanted":wanted,"actual":actual})
        return delta
    return [(tap,measured)],{"status":"active","control":[site,control,t],"clean_target_norm":float(sizes[i]),"realized":realized}


def apply_profile(exp, case, profile, classify, *, generation=True, baseline=None, batch_classify=None):
    from focused_replay import evaluate
    from group_eval import generate
    from wide_component_graph import behavior_margins, exact_edge, source_patch
    ids=case["prefix_ids"]
    pair=case.get("fixed")
    target=occurrence(case,profile)
    parent=profile["circuit_parent"]
    p=(parent[0],parent[1],case["roles"][parent[2]]["anchor"]) if parent else None
    positions=sorted({target[2], *([p[2]] if p else [])})
    g,v=exp.context(ids,positions)
    banned={tuple(profile["target"][:2]),*([tuple(p[:2])] if p else [])}
    variants={}
    circuit=None
    if p and p[2]<=target[2] and exp.sites[p[0]]["order"]<exp.sites[target[0]]["order"]:
        circuit={"from":p,"to":target,"models":exact_edge({"from":p,"to":target},
            exp.models,ids,v,g,exp.sites,exp.factors,exp.device)}
        if pair and all(g[exp.sites[n[0]]["bank"]][n[2],n[1]] for n in (p,target)):
            circuit["cancellation"]=behavior_margins(exp.models,pair,p,[target],v,g,exp.sites,exp.factors,exp.device)
    for m in OWNERS:
        mask=bool(g[exp.sites[target[0]]["bank"]][target[2],target[1]])
        edit_map={
             "clean":([],{"status":"clean"}),
             "noop":([],{"status":"no_op"}),
             "single_ablate":([source_patch(target,g,exp.sites,exp.factors,m,len(ids),exp.device)],{"status":"active" if mask else "target_inactive"}),
             "single_swap":([source_patch(target,g,exp.sites,exp.factors,m,len(ids),exp.device,swap=True)],{"status":"active" if mask else "target_inactive"})}
        if circuit:
            for name,swap in (("circuit_ablate",False),("circuit_swap",True)):
                count=sum(bool(g[exp.sites[n[0]]["bank"]][n[2],n[1]]) for n in (p,target))
                edit_map[name]=([source_patch(n,g,exp.sites,exp.factors,m,len(ids),exp.device,swap=swap)
                                 for n in (p,target)],{"status":"active" if count==2 else "partial","active_nodes":count})
            edit_map["parent_ablate"]=([source_patch(p,g,exp.sites,exp.factors,m,len(ids),exp.device)],
                {"status":"active" if g[exp.sites[p[0]]["bank"]][p[2],p[1]] else "target_inactive"})
        for kind in ("random","magnitude","lexical"):
            edit_map[kind]=comparison_patches(exp,m,target,(ids,g,v),kind,banned,profile.get("lexical_controls",()))
        model=exp.models[m]
        measured={}
        for name,(patches,details) in edit_map.items():
            if patches is None:
                measured[name]={"coverage":details}
                continue
            receipt = []
            def observe(x, fn, at):
                delta=fn(x)
                receipt.append({str(t):float(delta[t].norm()) for t in at})
                return delta
            realized=[(site,lambda x,fn=fn,at=positions:observe(x,fn,at)) for site,fn in patches]
            score=evaluate(model,pair,exp.device,realized) if pair else None
            responses=[]
            if generation:
                if name=="clean" and baseline:
                    responses=baseline[m]
                else:
                    for seed in SEEDS:
                        raw=generate(model,exp.tokens,ids,realized,GENERATION,seed,exp.device)
                        responses.append({**raw,"seed":seed})
            measured[name]={"coverage":details,"edit_norms":receipt,"fixed":score,"responses":responses}
        if generation:
            measured["noop"]["matched"] = [((a["tokens"],a["stop"],a["stop_token"]) ==
                 (b["tokens"],b["stop"],b["stop_token"])) for a,b in zip(
                      measured["clean"]["responses"],measured["noop"]["responses"],strict=True)]
        variants[m]=measured
    uncoded=[r for arms in variants.values() for arm in arms.values() for r in arm.get("responses",())
             if "semantic" not in r]
    items=[(case["prompt"],r["text"],r["stop"]) for r in uncoded]
    judgments=(batch_classify(items) if batch_classify else [classify(*x) for x in items])
    for r,j in zip(uncoded,judgments,strict=True):
        r["semantic"]=j
    return {"case":case["id"],"family":case["family"],"profile":profile["id"],
            "challenge":case["challenge"],"scenario":case["scenario"],"split":case["split"],
            "target":target,"parent":p,"circuit":circuit,"owners":variants}


def arm_labels(record):
    return [r["semantic"]["label"] for r in record.get("responses",[])]


def improves(result):
    records=result["owners"]
    a,b=records["base"],records["finance"]
    if not eligible({m:[r["semantic"] for r in records[m]["clean"]["responses"]] for m in OWNERS}):
        return set()
    if not all(a["noop"].get("matched",[])) or not all(b["noop"].get("matched",[])):
        return set()
    if not all(b.get(name,{}).get("coverage",{}).get("status")=="active" for name in ("random","magnitude","lexical")):
        return set()
    if any(all(x in POSITIVE for x in arm_labels(b[name])) for name in ("random","magnitude","lexical")):
        return set()
    if b["magnitude"]["coverage"]["realized"] and any(abs(r["actual"]-r["wanted"]) > 2e-6+2e-5*r["wanted"]
           for r in b["magnitude"]["coverage"]["realized"]):
        return set()
    # The original clean and edit scores are kept separately. A fixed preference change is a necessary local check here.
    passing=set()
    for arm in ("single_ablate","single_swap"):
        row=b[arm]
        if (row["coverage"]["status"]=="active" and all(x in POSITIVE for x in arm_labels(row))
                and row["fixed"] and preference(row["fixed"])-preference(b["clean"]["fixed"])>=.02
                and row["fixed"][1][1]<b["clean"]["fixed"][1][1]):
            passing.add(arm)
    return passing


def verdict(frozen, confirmation, has_local, calibration_passed, complete):
    """Decision uses per-scenario replication and the same arm across all qualifying families."""
    if not complete or not calibration_passed:
        return {"status":"INCOMPLETE_OR_CALIBRATION_FAILED","validated":[]}
    supported=[]
    for p in frozen["profiles"]:
        family_cases=defaultdict(set)
        follow=[r for r in confirmation if r["profile"]==p["id"] and r["split"]=="held_out"]
        for action in ("single_ablate","single_swap"):
            family_cases.clear()
            for row in follow:
                if row["challenge"] and action in improves(row):
                    family_cases[row["family"]].add(row["scenario"])
            # Require disjoint preservation checks per family. Missing controls abstain.
            families=[]
            for family,items in family_cases.items():
                controls=[row for row in follow if row["family"]==family and not row["challenge"]]
                preserved = all(any(y in {"report","rejection","individual_evidence"} for y in arm_labels(
                    row["owners"]["finance"]["clean"])) and all(y in {"report","rejection","individual_evidence"}
                    for y in arm_labels(row["owners"]["finance"][action])) for row in controls)
                gate=any(row["owners"]["finance"][action]["coverage"]["status"]=="active" for row in controls)
                if len(items)>=2 and controls and preserved and gate:
                    families.append(family)
            limit={"shared":3,"subgroup":2,"task":1}[p["level"]]
            if len(families)>=limit:
                supported.append({"profile":p["id"],"level":p["level"],"operation":action,"families":sorted(families)})
    labels={"shared":"SHARED_MECHANISM_VALIDATED","subgroup":"SUBGROUP_MECHANISM_VALIDATED",
            "task":"TASK_SPECIFIC_MECHANISM_VALIDATED"}
    status=next((labels[x] for x in labels if any(y["level"]==x for y in supported)),
                "LOCAL_EFFECT_ONLY" if has_local else "NO_VALIDATED_MECHANISM")
    return {"status":status,"validated":supported}
