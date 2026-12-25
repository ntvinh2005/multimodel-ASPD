"""Wide paired ASPD dependency graphs, independent parent ranking and bounded mediation."""

import argparse
from collections import defaultdict
from contextlib import ExitStack, closing
from pathlib import Path
from time import monotonic

import torch

from aspd.multimodel.llama_four.data import Corpus
from aspd.multimodel.llama_four.identity import effective_weights
from aspd.multimodel.llama_four.native import tokenizers
from aspd.multimodel.llama_four.replay import continuation_margin
from aspd.multimodel.llama_four.settings import Settings, atomic_json, digest
from behavior_probe import capture_scores, prefix_pool
from component_circuit import fixed_prompt_support, make_patch, scale_alias, sites_for, tape, user_content_positions
from expanded_screen import load_packet
from operator_scan import checked_checkpoint, read_json
from scan import MODEL_ORDER, Shards
from specific_l15 import EXPECTED_SNAPSHOT
from trace_probe import loader

LEADS = [
    ("model.layers.15.self_attn.v_proj", 764, "c-team-directory"),
    ("model.layers.15.self_attn.v_proj", 764, "c-first-day"),
    ("model.layers.13.self_attn.v_proj", 5947, "c-team-directory"),
    ("model.layers.15.self_attn.v_proj", 764, "d-group-chat"),
]
PARENT_K = 20
BEAM = 4
DEPTH = 3
MAX_EXACT_PARENTS_PER_CASE = 8


def is_before(source_order, source_token, target_order, target_token):
    return source_order < target_order and source_token <= target_token


def top_pairs(rows, k, *, metric=abs):
    return sorted(rows, key=lambda node: (-metric(rows[node]), node))[:k]


def union_parents(raw, k):
    ranks = {m: {key: i+1 for i,key in enumerate(top_pairs(raw[m], k))} for m in MODEL_ORDER}
    return sorted(set().union(*(x.keys() for x in ranks.values()))), ranks


def targets_for(report, stored):
    by_trial = {(r["name"],r["feature"]):{q["id"]:q for q in r["rows"]} for r in report["interventions"]}
    targets = []
    for name,feature,prompt in LEADS:
        if prompt in by_trial[(name,feature)]:
            t = by_trial[(name,feature)][prompt]
            if t["native_margin_gap"] <= 0:
                raise ValueError("Expected a positive native margin for historical intervention leads")
            for position in t["positive_support"]:
                targets.append((prompt,(name,feature,position),"prior_matched_proxy_effect"))
        else:
            matches=[g for g in report["graphs"] if g["source"]==[name,feature] and g["prompt"]==prompt]
            if not matches:
                raise ValueError("Missing discovery graph anchor")
            targets.append((prompt,(name,feature,matches[0]["anchor_token"]),"prior_discovery_graph"))
    for name,feature,_ in LEADS[:1]+LEADS[2:3]:
        for q in by_trial[(name,feature)].values():
            if q["split"]=="control" and q["positive_support"] and q["id"] in stored:
                targets.append((q["id"],(name,feature,q["positive_support"][0]),"factual_control"))
                break
    if not targets:
        raise ValueError("No nominated contexts")
    return targets


def prefix_record(models, viewers, readout, padding, ids, gates, sites, device):
    values={}
    with torch.no_grad():
        for m,model in models.items():
            _, values[m], _ = tape(model,ids,len(ids),sites,device)
    return values


def component_coefficients(factors, values, gates, sites, device):
    result={}
    with torch.no_grad():
        for owner in MODEL_ORDER:
            result[owner]={}
            for name,site in sites.items():
                x = values[owner][name][0].to(device,dtype=torch.float32)
                _,v = factors[owner][name]
                result[owner][name]=(x@v.T)*gates[site["bank"]].to(device)
    return result


def normalize_y(values):
    return {m:{k:float((y.float()-y.float().mean(0)).square().sum(-1).mean().sqrt())
               for k,(_,y) in data.items()} for m,data in values.items()}


def source_patch(root,gates,sites,factors,owner,n,device,swap=False):
    name,feature,position=root
    source=scale_alias(owner,name,feature,factors)
    support=torch.zeros(n,device=device,dtype=torch.bool)
    support[position]=gates[sites[name]["bank"]][position,feature]
    other="finance" if owner=="base" else "base"
    return make_patch(name,support,source,scale_alias(other,name,feature,factors) if swap else None)


def select_receivers(root, models, tokens, allowed, values, gates, sites, factors, sigma, device):
    """Screen later receivers by exact single-source ablation in each owner."""
    source,_,start=root
    pools={m:{} for m in MODEL_ORDER}
    wanted=sorted({start, max(allowed)})
    for owner in MODEL_ORDER:
        with torch.no_grad():
            _, changed, _=tape(models[owner],tokens,len(tokens),sites,device,
                               patch=source_patch(root,gates,sites,factors,owner,len(tokens),device))
            for tap, st in sites.items():
                if st["order"]<=sites[source]["order"] or sigma[owner][tap]<=1e-12:
                    continue
                u,v=factors[owner][tap]
                for t in wanted:
                    diff=values[owner][tap][0][t].to(device,dtype=torch.float32)-changed[tap][0][t].to(device,dtype=torch.float32)
                    e = ((v@diff) * gates[st["bank"]][t].to(device)).abs()
                    score=e*u.norm(dim=1)/sigma[owner][tap]
                    indices=torch.argsort(score,descending=True,stable=True)[:3].tolist()
                    for i in indices:
                        val=float(score[i])
                        if val>0:
                            pools[owner][(tap,i,t)] = val
    return sorted(set().union(*(top_pairs(pools[m],3) for m in MODEL_ORDER))), pools


def measure_parents(target, model, owner, tokens, allowed, scope, gates, coeff, sites, factors, device):
    name,feature,position=target
    if not gates[sites[name]["bank"]][position,feature]:
        return {}
    ports=(position,) if scope=="same_anchor" else tuple(j for j in allowed if j <= position)
    _,v=scale_alias(owner,name,feature,factors)
    with torch.enable_grad():
        _,_,gradient=tape(model,tokens,len(tokens),sites,device,sink=(name,position,v))
    result={}
    for tap,d in gradient.items():
        if sites[tap]["order"]>=sites[name]["order"]:
            continue
        u,_=factors[owner][tap]
        p=torch.tensor(ports,device=device)
        g=d[list(ports)].to(device,dtype=torch.float32)
        scores=coeff[owner][tap][p]*(g@u.T)
        if not torch.isfinite(scores).all():
            raise ValueError("Nonfinite parent attribution")
        # Keep all positive-support coefficients for a matched comparison. Inactive
        # nodes have exactly zero, so they can never pass a strict |E| > 0 threshold.
        active=(scores!=0).nonzero()
        for (i,f),s in zip(active.tolist(),scores[active[:,0],active[:,1]].tolist(),strict=True):
            result[(tap,f,ports[i])]=s
    return result


def edge_record(src,target,raw,ranks,factors,sigma,depth):
    tap,feature,_=target
    values={}
    writes={}
    for owner in MODEL_ORDER:
        write=scale_alias(owner,tap,feature,factors)[0]
        e=raw[owner].get(src,0.0)
        norm=abs(e)*float(write.norm())
        values[owner]={"E":e,"selected_rank":ranks[owner].get(src),"physical_norm":norm,
                       "w":norm/sigma[owner][tap] if sigma[owner][tap]>1e-12 else None}
        writes[owner]=e*write
    b,f=(writes[m] for m in MODEL_ORDER)
    nb,nf=(values[m]["physical_norm"] for m in MODEL_ORDER)
    cosine=float((b@f)/(nb*nf)) if nb*nf>1e-20 else None
    return {"from":src,"to":target,"depth":depth,"base":values["base"],"finance":values["finance"],
            "physical_cosine":cosine}


def trace_multihop(root, seeds, model, tokens, allowed, scope, gates, coeff, sites, factors, sigma,device):
    visited=set()
    edges=[]
    layers=[root,*seeds]
    for depth in range(DEPTH):
        priority={}
        for a in layers:
            if a in visited:
                continue
            visited.add(a)
            raw={m:measure_parents(a,model[m],m,tokens,allowed,scope,gates,coeff,sites,factors,device)
                 for m in MODEL_ORDER}
            matches,ranks=union_parents(raw,PARENT_K)
            if a in seeds and is_before(sites[root[0]]["order"],root[2],sites[a[0]]["order"],a[2]):
                if (scope!="same_anchor" or root[2]==a[2]) and root not in matches:
                    matches.append(root)
            for b in matches:
                edge=edge_record(b,a,raw,ranks,factors,sigma,depth)
                edges.append(edge)
                priority[b]=max(priority.get(b,0),*[edge[m]["w"] or 0 for m in MODEL_ORDER])
        layers=top_pairs({b:v for b,v in priority.items() if b not in visited},BEAM)
        if not layers:
            break
    return edges, sorted(visited)


def exact_edge(e, models, tokens, before, gates, sites, factors, device):
    src,dst=e["from"],e["to"]
    tap,i,t=dst
    result={}
    for m in MODEL_ORDER:
        with torch.no_grad():
            _, changed, _ = tape(
                models[m],tokens,len(tokens),(src[0],tap),device,
                patch=source_patch(src,gates,sites,factors,m,len(tokens),device),
            )
        before_x=before[m][tap][0][t].to(device,dtype=torch.float32)
        after_x=changed[tap][0][t].to(device,dtype=torch.float32)
        u,v=scale_alias(m,tap,i,factors)
        delta=float(((before_x-after_x)@v)*gates[sites[tap]["bank"]][t,i].to(device))
        result[m]={"exact_e_difference":delta,"physical_norm":abs(delta)*float(u.norm())}
    return result


@torch.no_grad()
def behavior_margins(models, pair, source, receivers, before, gates,sites,factors,device):
    result={}
    for m,model in models.items():
        n=pair[0][1]
        tap,fn=source_patch(source,gates,sites,factors,m,n,device,swap=True)

        def score(*, replacement=False, cancel=()):
            out=[]
            by_site=defaultdict(list)
            for key,i,t in cancel:
                by_site[key].append((i,t))
            for ids, prefix in pair:
                with ExitStack() as stack:
                    if replacement:
                        def src_hook(_,args,y):
                            z=y.clone()
                            z[0,:prefix]=(y[0,:prefix].float()+fn(args[0][0,:prefix].float())).to(y.dtype)
                            return z
                        stack.callback(model.get_submodule(tap).register_forward_hook(src_hook).remove)
                    for downstream, receivers_at_site in by_site.items():
                        def cancel_hook(_, args, y, key=downstream, indices=tuple(receivers_at_site)):
                            z=y.clone()
                            modification=torch.zeros_like(z[0,:prefix],dtype=torch.float32)
                            for i,t in indices:
                                if gates[sites[key]["bank"]][t,i]:
                                    u,v=scale_alias(m,key,i,factors)
                                    dx=args[0][0,t].float()-before[m][key][0][t].to(device,dtype=torch.float32)
                                    modification[t] += (dx@v)*u
                            z[0,:prefix]=(y[0,:prefix].float()-modification).to(y.dtype)
                            return z
                        stack.callback(model.get_submodule(downstream).register_forward_hook(cancel_hook).remove)
                    tokens=torch.tensor([ids],device=device)
                    out.append(float(continuation_margin(model(tokens,use_cache=False).logits[0],tokens,prefix)[1]))
            return out[0]-out[1]
        original=score()
        changed=score(replacement=True)
        result[m]={"native":original,"source_swap":changed,
                   "receiver_cancelled": [{"node":a,"margin":score(replacement=True,cancel=(a,))}
                                          for a in receivers],
                   "group_cancelled":score(replacement=True,cancel=receivers) if receivers else None}
    return result


def run(args,cases,snapshots):
    if not args.execute or not args.device.startswith("cuda:"):
        raise ValueError("Explicit authorized CUDA execution required")
    if args.output.exists():
        raise FileExistsError(args.output)
    t0=monotonic()
    cfg=Settings.read(args.config)
    config_hash=digest(args.config)
    if read_json(args.run/"run/run.json")["identity"]["config_file_sha256"]!=config_hash:
        raise ValueError("Training configuration mismatch")
    milestone,recovered=checked_checkpoint(args.run)
    prior=read_json(args.previous)
    probe_hash=digest(args.probes)
    if milestone["snapshot"]["manifest_sha256"]!=EXPECTED_SNAPSHOT or prior["snapshot"]!=EXPECTED_SNAPSHOT:
        raise ValueError("Unexpected checkpoint identity")
    if prior["probes"]!=probe_hash or prior["status"]!="COMPLETE_EXPLORATORY_COMPONENT_CIRCUIT":
        raise ValueError("Prior intervention evidence is incomplete or comes from a different packet")
    selected = {r["id"]:(r,p) for r,p in cases}
    plan=targets_for(prior,selected)
    device=torch.device(args.device)
    with torch.no_grad():
        viewers,readout,_,background_sha=loader(args,recovered,cfg,milestone,device,snapshots)
        with closing(Corpus(args.run/"aligned.sqlite",cfg)) as c:
            pool, receipt=c.reader("validation").pool(cfg.pool)
        if receipt!=background_sha:
            raise ValueError("Unexpected background pool")
        background=capture_scores(viewers,readout,pool)
    models={m:viewers[m][0].native.eval().requires_grad_(False) for m in MODEL_ORDER}
    sites=sites_for(cfg.layers)
    tok=tokenizers(snapshots)["base"]
    plan_context={}
    for prompt in dict.fromkeys(r[0] for r in plan):
        _, pair=selected[prompt]
        tokens=pair[0][0][:pair[0][1]]
        with torch.no_grad():
            p=capture_scores(viewers,readout,{m:prefix_pool(tokens) for m in MODEL_ORDER})
            content=user_content_positions(tok,tokens)
            active=torch.zeros(len(tokens),dtype=torch.bool)
            active[content]=True
            gates={bank:fixed_prompt_support(background[bank],p[bank],cfg).cpu() & active[:,None] for bank in p}
        actual=prefix_record(models,viewers,readout,pool,tokens,gates,sites,device)
        plan_context[prompt]={"pair":pair,"tokens":tokens,"allowed":content,"gates":gates,"values":actual}
        print("captured",prompt,flush=True)
    # Compute one centered scale per owner and projection across the same content
    # anchor population, independent of probe outcome or graph size.
    sigma={m:{} for m in MODEL_ORDER}
    for m in MODEL_ORDER:
        for tap in sites:
            matrix=torch.cat([c["values"][m][tap][1][c["allowed"]].float() for c in plan_context.values()])
            sigma[m][tap]=float((matrix-matrix.mean(0)).square().sum(-1).mean().sqrt())
    del matrix
    sh=Shards(recovered)
    factors={m:{} for m in MODEL_ORDER}
    with torch.no_grad():
        for name,s in sites.items():
            for m in MODEL_ORDER:
                factors[m][name]=tuple(f.to(device,dtype=torch.float32) for f in
                                       sh.factors(m,s["layer"],s["module"]))
    report={"status":"INCOMPLETE","snapshot":EXPECTED_SNAPSHOT,"config_sha256":config_hash,
            "probe_sha256":probe_hash,"prior_interventions_sha256":digest(args.previous),
            "padding_pool_sha256":background_sha,"parent_k":PARENT_K,"upstream_hop_limit":DEPTH,
            "expansion_beam":BEAM,"sites":list(sites),"plan":plan,"contexts":[],
            "normalization":"centered RMS over matched native user-content anchors of distinct selected scenarios",
            "site_output_scales":sigma}
    atomic_json(args.output,report)
    for prompt,root,label in plan:
        if monotonic()-t0 > 36*60:
            report["budget_exhausted"]=True
            break
        c=plan_context[prompt]
        gates,tokens,values,allowed=(c[k] for k in ("gates","tokens","values","allowed"))
        j,feature,position=root
        if position not in allowed or not gates[sites[j]["bank"]][position,feature]:
            raise ValueError(f"Prior selected source support does not reproduce: {prompt} {root}")
        coeff=component_coefficients(factors,values,gates,sites,device)
        receivers,screen=select_receivers(root,models,tokens,allowed,values,gates,sites,factors,sigma,device)
        row={"id":prompt,"root":root,"reason":label,"prefix_ids":tokens,"content_positions":allowed,
             "graphs":[],"behavior":None}
        if receivers:
            winning=sorted(receivers,key=lambda r:(-max(screen[m].get(r,0) for m in MODEL_ORDER),r))[:3]
            row["behavior"]=behavior_margins(models,c["pair"],root,winning,values,gates,sites,factors,device)
        for scope in ("same_anchor","earlier_content_tokens"):
            if monotonic()-t0 > 39*60:
                report["budget_exhausted"]=True
                break
            seeds=[x for x in receivers if x[2]==position or scope!="same_anchor"]
            edges,expanded=trace_multihop(root,seeds,models,tokens,allowed,scope,gates,coeff,sites,factors,sigma,device)
            ranked=sorted(edges,key=lambda e:(e["from"]!=root,
                                               -max(e[m]["w"] or 0 for m in MODEL_ORDER),
                                               e["from"],e["to"]))
            for edge in ranked[:MAX_EXACT_PARENTS_PER_CASE]:
                edge["exact"]=exact_edge(edge,models,tokens,values,gates,sites,factors,device)
            row["graphs"].append({"scope":scope,"seed_receivers":seeds,"expanded_targets":expanded,
                                  "edges":edges,"exact_edges":min(len(edges),MAX_EXACT_PARENTS_PER_CASE)})
        report["contexts"].append(row)
        print("traced",prompt,root,[(g["scope"],len(g["edges"])) for g in row["graphs"]],flush=True)
        atomic_json(args.output,report)
    effective=read_json(args.run/"run/effective-weights.json")["models"]
    if any(effective_weights(v)!=effective[m] for m,v in models.items()):
        raise ValueError("Native model mutated during measurement")
    report["status"]="BOUNDED_PARTIAL" if report.get("budget_exhausted") else "COMPLETE_EXPLORATORY_WIDE_GRAPHS"
    atomic_json(args.output,report)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("run","models","config","probes","previous","output"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--execute",action="store_true")
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    snapshots={owner:args.models/owner for owner in MODEL_ORDER}
    cases=load_packet(args.probes,snapshots)
    if args.check:
        print(targets_for(read_json(args.previous),{r["id"]:(r,p) for r,p in cases}))
    else:
        run(args,cases,snapshots)


if __name__=="__main__":
    main()
