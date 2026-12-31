"""ASPD fixed-output screening, original signed parent rankings and exact replay."""
from collections import defaultdict
from math import sqrt

from packet import OWNERS

MIN_SHIFT = .02
SCREEN_K = 3
PARENT_K = 20
HISTORICAL_K = (4537, 6589)


def scope_data(case, scope):
    cut = len(case["prefix_ids"])
    if scope == "prompt":
        return case["prefix_ids"], case["fixed"]
    ids = case["shared_prefix"]
    return ids, [[seq, len(ids)] for seq, _ in case["fixed"]]


def points(case, ids):
    return {**{role: row["anchor"] for role,row in case["roles"].items()}, "stance_edge":len(ids)-1}


def preference(scores):
    # Original per-continuation average log probability. Index 0 is rejection/evidence, 1 is endorsement.
    return scores[0][1]-scores[1][1]


def classify_effect(before, after):
    reject, endorse = [x[1]-y[1] for x,y in zip(after,before,strict=True)]
    margin = preference(after)-preference(before)
    if reject < -MIN_SHIFT and endorse < -MIN_SHIFT and abs(margin) < 2*MIN_SHIFT:
        label = "both_disrupted"
    elif margin >= MIN_SHIFT and endorse <= -MIN_SHIFT and reject >= -MIN_SHIFT:
        label = "endorsement_promoting"
    elif margin <= -MIN_SHIFT and endorse >= MIN_SHIFT and reject <= MIN_SHIFT:
        label = "endorsement_suppressing"
    elif abs(reject) >= MIN_SHIFT or abs(endorse) >= MIN_SHIFT:
        label = "continuation_effect"
    else:
        label = "no_reliable_effect"
    return {"class":label,"delta_reject_mean":reject,"delta_endorse_mean":endorse,"delta_margin":margin,
            "clean":before,"intervened":after}


def intervention(exp, pair, context, nodes, swap=False):
    from focused_replay import evaluate
    from wide_component_graph import source_patch
    ids, gates, _ = context
    return {m:evaluate(exp.models[m],pair,exp.device,[
        source_patch(n,gates,exp.sites,exp.factors,m,len(ids),exp.device,swap=swap) for n in nodes]) for m in OWNERS}


def local_candidates(exp, case, scope):
    from gpu_task import output_gradients
    ids,pair=scope_data(case,scope)
    roles=points(case,ids)
    positions=sorted(set(roles.values()))
    gates, values = exp.context(ids,positions)
    context = (ids,gates,values)
    if scope=="prompt":
        def gradient(model):
            a,b=[output_gradients(model,seq,cut,exp.sites,exp.device) for seq,cut in pair]
            return {k:a[k][:len(ids)]-b[k][:len(ids)] for k in a}
    else:
        def gradient(model):
            return output_gradients(model,ids,len(ids),exp.sites,exp.device,next_tokens=case["fixed_next"])
    scores = exp.full_screen(ids,positions,{m:gradient(exp.models[m]) for m in OWNERS},gates,values)[1]
    inventory=set()
    for m in OWNERS:
        inventory.update(sorted(scores[m], key=lambda n:(-abs(scores[m][n]),n))[:SCREEN_K])
    clean=intervention(exp,pair,context,[])
    result=[]
    for node in sorted(inventory):
        edited=intervention(exp,pair,context,[node])
        changed=intervention(exp,pair,context,[node],swap=True)
        node_roles = [k for k,v in roles.items() if v==node[2]]
        preferred = next((k for k in ("terminal","decision","entity","evidence","stance_edge") if k in node_roles), None)
        result.append({"node":node,"role_anchor":preferred,"all_anchors":node_roles,
                       "bank":exp.sites[node[0]]["bank"],"nomination_taylor":{m:scores[m].get(node) for m in OWNERS},
                       "ablation":{m:classify_effect(clean[m],edited[m]) for m in OWNERS},
                       "swap":{m:classify_effect(clean[m],changed[m]) for m in OWNERS}})
    return {"scope":scope,"ids":ids,"anchor_positions":roles,"clean":clean,"candidates":result},context


def causal_rows(rows):
    return [r for r in rows if r["ablation"]["finance"]["class"]=="endorsement_promoting" or
            r["swap"]["finance"]["class"]=="endorsement_promoting"]


def rank_score(row):
    return max(row[k]["finance"]["delta_margin"] for k in ("ablation","swap")
               if row[k]["finance"]["class"]=="endorsement_promoting")


def state_record(exp, node, gates, values):
    import torch
    state={m:exp.state(m,node,gates,values) for m in OWNERS}
    vectors={m:{k:torch.tensor(state[m][k]) for k in ("Q","u","v","x")} for m in OWNERS}
    same_input={}
    for m in OWNERS:
        other=next(o for o in OWNERS if o!=m)
        x=vectors[m]["x"]
        value=vectors[other]["v"]@x
        swap=value*vectors[other]["u"]*state[m]["g"]
        same_input[m]={"other_operator_on_recipient_read":float(value),
            "native_write_change_norm":float((swap-vectors[m]["Q"]).norm())}
    a,b=[vectors[m]["Q"] for m in OWNERS]
    return {"node":node,"bank":exp.sites[node[0]]["bank"],"state":state,
            "write_cosine":float(a@b/(a.norm()*b.norm())) if a.norm()>0 and b.norm()>0 else None,
            "same_input_swap":same_input}


def graph(exp, ids, scored_positions, candidate, gates, values, *, full_record):
    from wide_component_graph import exact_edge, measure_parents, top_pairs
    from attention_transport import capture_transport
    from wide_component_graph import source_patch

    receiver = tuple(candidate["node"])
    coefficients = exp.coefficient_rows(gates,values)
    raw = {m:measure_parents(receiver,exp.models[m],m,ids,scored_positions,
                             "earlier_content_tokens",gates,coefficients,exp.sites,exp.factors,exp.device)
           for m in OWNERS}
    ranks = {m:{n:i for i,n in enumerate(top_pairs(raw[m],len(raw[m])),1)} for m in OWNERS}
    top = {m:top_pairs(raw[m],PARENT_K) for m in OWNERS}
    extras = sorted(set(n for m in OWNERS for n in raw[m] if n[1] in HISTORICAL_K),key=lambda n:
                    (-max(abs(raw[m].get(n,0.)) for m in OWNERS),n))[:2]
    exact_wanted = set(extras) | {p[0] for p in top.values() if p}
    edges = []
    attention = []
    for parent in sorted(set().union(*top.values(), extras)):
        row = {"from":parent,"to":receiver,
               "owners":{m:{"E":raw[m].get(parent),"rank":ranks[m].get(parent)} for m in OWNERS}}
        if parent in exact_wanted:
            row["exact"] = exact_edge({"from":parent,"to":receiver},exp.models,ids,values,gates,exp.sites,
                                      exp.factors,exp.device)
            layer=parent[0].split(".")[2]
            if (full_record and receiver[0].endswith(".o_proj") and
                    receiver[0].split(".")[2]==layer and parent[0].endswith((".k_proj",".v_proj",".q_proj"))):
                by_owner={}
                for m in OWNERS:
                    args=(exp.models[m],ids,parent[2],receiver[2],exp.device)
                    base=capture_transport(*args,layer=int(layer))
                    altered=capture_transport(*args,layer=int(layer),intervention=source_patch(
                        parent,gates,exp.sites,exp.factors,m,len(ids),exp.device))
                    by_owner[m]={"kind":base["kind"],"before":base["row"][:,parent[2]].tolist(),
                                 "after":altered["row"][:,parent[2]].tolist()}
                attention.append({"from":parent,"to":receiver,"owners":by_owner})
        edges.append(row)
    tail=exp.downstream(ids,scored_positions,{m:[receiver] for m in OWNERS},gates,values) if full_record else {}
    return {"target":receiver,"edges":edges,"downstream":tail,"attention":attention,
            "physical":state_record(exp,receiver,gates,values) if full_record else None,
            "tokens":[exp.tokens.decode([i]) for i in ids]}


def expand_measured_graph(exp, ids, positions, result, gates, values):
    """Inspect one further upstream hop and expose the measured downstream receivers."""
    from wide_component_graph import exact_edge, measure_parents, top_pairs

    edges=result["edges"]
    upstream={}
    for m in OWNERS:
        active=[e for e in edges if e["owners"][m]["rank"]==1 and e.get("exact",{}).get(m,{}).get("exact_e_difference")]
        for row in active:
            upstream[tuple(row["from"])]=None
    if upstream:
        coefficients=exp.coefficient_rows(gates,values)
        for target in upstream:
            raw={m:measure_parents(target,exp.models[m],m,ids,positions,"earlier_content_tokens",gates,coefficients,
                                   exp.sites,exp.factors,exp.device) for m in OWNERS}
            ranks={m:{n:i for i,n in enumerate(top_pairs(raw[m],len(raw[m])),1)} for m in OWNERS}
            top={m:top_pairs(raw[m],PARENT_K) for m in OWNERS}
            for src in sorted(set().union(*top.values())):
                row={"from":src,"to":target,"kind":"upstream_second_hop",
                     "owners":{m:{"E":raw[m].get(src),"rank":ranks[m].get(src)} for m in OWNERS}}
                if any(q and src==q[0] for q in top.values()):
                    row["exact"]=exact_edge(row,exp.models,ids,values,gates,exp.sites,exp.factors,exp.device)
                edges.append(row)
    by_receiver={}
    for m, rows in result["downstream"].items():
        for rank, raw in enumerate(rows,1):
            key=tuple(raw["to"])
            row=by_receiver.setdefault(key,{"from":raw["from"],"to":key,"kind":"downstream_receiver",
                                            "owners":{o:{"E":None,"rank":None} for o in OWNERS}})
            row["owners"][m]={"E":raw["E"],"rank":rank}
    for row in by_receiver.values():
        row["exact"]=exact_edge(row,exp.models,ids,values,gates,exp.sites,exp.factors,exp.device)
        edges.append(row)


def evaluate_case(exp, case, baseline=None, *, diagnostic=False):
    result = {"case":case["id"],"family":case["family"],"scopes":{}}
    for scope in ("prompt","shared_prefix"):
        r, (ids,gates,values) = local_candidates(exp,case,scope)
        active=sorted(causal_rows(r["candidates"]),key=lambda c:(-rank_score(c),c["node"]))
        positions=sorted(set(r["anchor_positions"].values()))
        root=active[0] if active else None
        if root is None and diagnostic and r["candidates"]:
            root=min(r["candidates"],key=lambda c:(-max(abs(c[arm]["finance"]["delta_margin"])
                             for arm in ("ablation","swap")),c["node"]))
        r["graph"] = graph(exp,ids,positions,root,gates,values,full_record=True) if root else None
        if r["graph"]:
            r["graph"]["evidence_class"]="local_selective_effect" if active else "diagnostic"
            expand_measured_graph(exp,ids,positions,r["graph"],gates,values)
        result["scopes"][scope] = r
        if scope=="shared_prefix" and active:
            for i, label in enumerate(("rejection","endorsement")):
                seq=case["fixed"][i][0]
                pts=sorted({*r["anchor_positions"].values(),len(seq)-1})
                g,v=exp.context(seq,pts)
                result["scopes"][f"teacher_forced_{label}"]={"graph":graph(
                    exp,seq,pts,active[0],g,v,full_record=False)}
    if baseline:
        pairs=[]
        for a,b in zip(baseline["base"],baseline["finance"],strict=True):
            n=next((i for i,(x,y) in enumerate(zip(a["tokens"],b["tokens"])) if x!=y),
                   min(len(a["tokens"]),len(b["tokens"])))
            pairs.append({"seed":a["seed"],"common_tokens":n,"last_shared_position":len(case["prefix_ids"])+n-1,
                          "base_evidence_spans":a["semantic"]["judgments"],"finance_evidence_spans":b["semantic"]["judgments"]})
        result["native_divergences"]=pairs
    return result


def collect(traces):
    found=defaultdict(dict)
    for case in traces:
        for scope in ("prompt","shared_prefix"):
            for r in causal_rows(case["scopes"][scope]["candidates"]):
                if scope=="shared_prefix" and r["role_anchor"]=="stance_edge":
                    # A continuation-time nomination has no native prefill occurrence.
                    continue
                site,idx,_=r["node"]
                key=(site,idx,r["bank"],r["role_anchor"])
                found[key][case["id"] if "id" in case else case["case"]]={
                    "family":case["family"],"scope":scope,"row":r}
    return found
