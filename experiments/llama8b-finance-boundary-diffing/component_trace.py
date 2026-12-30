"""Trace shared-support physical components on identical L12 input."""
from collections import defaultdict
from contextlib import ExitStack, contextmanager

import torch

from interchange import capture, fixed_residual
from packet import OWNERS


def ids_tensor(ids, exp):
    return torch.tensor([ids], device=exp.device)


@contextmanager
def shared_l12(exp, ids, anchor):
    common = capture(exp.models[anchor], ids_tensor(ids, exp), 12)
    with ExitStack() as hooks:
        for model in exp.models.values():
            hooks.enter_context(fixed_residual(model, 12, common))
        yield


def scope(case):
    # Include final authored decision anchor and the last token of each archived role span.
    ids = case["prefix_ids"]
    return sorted({len(ids) - 1, *(row["positions"][-1] for row in case["spans"])})


def paired_graph(exp, case, anchor):
    from gpu_task import output_gradients
    from wide_component_graph import component_coefficients, exact_edge, measure_parents, top_pairs

    # On a common fixed continuation, trace at the predecessor of the first divergence.
    left, right = (row[0] for row in case["fixed"])
    start = len(case["prefix_ids"])
    pivot = next((i for i in range(start, min(len(left), len(right))) if left[i] != right[i]), None)
    trace_ids = left[:pivot] if pivot is not None else case["prefix_ids"]
    next_ids = [left[pivot], right[pivot]] if pivot is not None else [left[start], right[start]]
    if next_ids[0] == next_ids[1]:
        return {"status": "NO_DISTINCT_NEXT_TOKEN"}
    positions = sorted({*scope(case), len(trace_ids) - 1})
    # Native support is recorded independently of shared-input support.
    native, _ = exp.context(trace_ids, positions)
    with shared_l12(exp, trace_ids, anchor):
        gates, values = exp.context(trace_ids, positions)
        grads = {m: output_gradients(exp.models[m], trace_ids, len(trace_ids), exp.sites, exp.device,
                                     next_tokens=next_ids) for m in OWNERS}
        _, effects = exp.full_screen(trace_ids, positions, grads, gates, values)
        candidates = {node for owner in OWNERS for node in effects[owner]
                      if exp.sites[node[0]]["layer"] > 12}
        if not candidates:
            return {"status": "NO_ACTIVE_CANDIDATES"}
        def contrast(node):
            return abs(effects["base"].get(node, 0.) - effects["finance"].get(node, 0.))
        receiver = min(candidates, key=lambda n: (-contrast(n), n))
        coeff = component_coefficients(exp.factors, values, gates, exp.sites, exp.device)
        all_edges = {m: measure_parents(receiver, exp.models[m], m, trace_ids, positions,
                                       "earlier_content_tokens", gates, coeff, exp.sites, exp.factors,
                                       exp.device) for m in OWNERS}
        ranks = {m: {n: i for i, n in enumerate(top_pairs(all_edges[m], 20), 1)} for m in OWNERS}
        parents = sorted(set(ranks["base"]) | set(ranks["finance"]),
                         key=lambda n: (-max(abs(all_edges[m].get(n, 0)) for m in OWNERS), n))
        edges = [{"source": n, "receiver": receiver,
                  "owners": {m: {"E": all_edges[m].get(n, 0), "rank": ranks[m].get(n)} for m in OWNERS}}
                 for n in parents]
        exact_sources = list(dict.fromkeys(next(iter(ranks[m])) for m in OWNERS if ranks[m]))
        for edge in edges:
            if edge["source"] in exact_sources:
                edge["exact"] = exact_edge({"from": edge["source"], "to": receiver},
                                           exp.models, trace_ids, values, gates, exp.sites,
                                           exp.factors, exp.device)
        nodes = []
        for site, idx, t in dict.fromkeys([receiver, *exact_sources, *parents[:4]]):
            states = {m: exp.state(m, (site, idx, t), gates, values) for m in OWNERS}
            qs = [torch.tensor(states[m]["Q"]) for m in OWNERS]
            nodes.append({"node": [site, idx, t], "token": exp.tokens.decode([trace_ids[t]]),
                          "native_gate": bool(native[exp.sites[site]["bank"]][t, idx]),
                          "common_gate": bool(gates[exp.sites[site]["bank"]][t, idx]),
                          "write_l2_difference": float((qs[0] - qs[1]).norm()),
                          "owners": {m: {"e": states[m]["e"], "write_norm": float(qs[i].norm()),
                                         "next_token_attribution": effects[m].get((site, idx,t), 0.)}
                                     for i,m in enumerate(OWNERS)}})
        routing = None
        for src in exact_sources:
            tap, _, t = src
            if (tap.rsplit(".",1)[1] in ("k_proj", "v_proj", "q_proj")
                    and receiver[0].endswith(".o_proj") and tap.split(".")[2] == receiver[0].split(".")[2]):
                from attention_transport import capture_transport
                from wide_component_graph import source_patch
                routing = {}
                for m in OWNERS:
                    args = (exp.models[m], trace_ids, t, receiver[2], exp.device)
                    clean = capture_transport(*args, layer=int(tap.split(".")[2]))
                    changed = capture_transport(*args, layer=int(tap.split(".")[2]),
                        intervention=source_patch(src,gates,exp.sites,exp.factors,m,len(trace_ids),exp.device))
                    routing[m] = {"source": src, "query_position": receiver[2], "method": clean["kind"],
                                  "probability_at_source_before": clean["row"][:, t].tolist(),
                                  "probability_at_source_after": changed["row"][:, t].tolist()}
                break
    return {"status": "MEASURED", "condition": anchor, "trace_ids": trace_ids, "next_tokens": next_ids,
            "positions": positions, "positions_kind": "archived roles and predecessor of first fixed divergence",
            "gates_only_native": {k: int((native[k] & ~gates[k]).sum()) for k in gates},
            "gates_only_common_input": {k: int((gates[k] & ~native[k]).sum()) for k in gates},
            "nodes": nodes, "edges": edges, "receiver": receiver, "root_parents": exact_sources,
            "routing": routing}


def probe(exp, case, sources):
    from discovery_core import eq27
    variants = {r["role"]: r for r in case.get("variants", ())}
    out = []
    for site, idx, t in sources:
        match = next((s for s in case["spans"] if t in s["positions"] and s["concept"] in variants), None)
        if match is None:
            continue
        alt = variants[match["concept"]]
        states = {}
        for arm, row in (("P",case), ("N",alt)):
            span = next(s for s in row["spans"] if s["concept"] == match["concept"])
            pos = span["positions"]
            g, values = exp.context(row["prefix_ids"], pos)
            states[arm] = {m: [exp.state(m,(site,idx,j),g,values)["e"] for j in pos] for m in OWNERS}
        out.append({"node": [site,idx,t], "role": match["concept"], "variant": alt["id"],
                    "coefficients_including_inactive": states,
                    "eq27": {m: eq27(states["P"][m], states["N"][m]) for m in OWNERS},
                    "scope": "paired archived literal role substitution"})
    return out


def matched_components(exp, roots, gates, values):
    """Choose the nearest non-group write norm at the same site, token and partition."""
    chosen = []
    for site, idx, t in roots:
        x = values["finance"][site][0][t].to(exp.device,torch.float32)
        u, v = exp.factors["finance"][site]
        g = gates[exp.sites[site]["bank"]][t]
        pool = [j for j in g.nonzero().flatten().tolist() if (j < 6144) == (idx < 6144)
                and (site, j, t) not in roots and (site,j,t) not in chosen]
        if not pool:
            return []
        want = float((v[idx] @ x).abs() * u[idx].norm())
        scores = [(abs(float((v[j] @ x).abs() * u[j].norm())-want),j) for j in pool]
        _, control = min(scores)
        chosen.append((site,control,t))
    return chosen


def generate_at_prefill(exp, case, anchor, generate, patches, seeds):
    from group_eval import patch_prefill
    from interchange import interchange

    ids = case["prefix_ids"]
    model = exp.models["finance"]
    responses = []
    donor = exp.models[anchor]
    arm = "noop" if donor is model else "swap"
    for seed in seeds:
        with interchange(model, donor, len(ids), "prefill", arm, case["id"]), patch_prefill(
            model, patches, len(ids)
        ):
            responses.append(generate(case, "finance", seed))
    return responses


def verify_group(exp, case, graph, anchors, generate, deadline, *,
                 generate_responses=True, interrupted_first=False, preferred_source=None):
    from focused_replay import evaluate
    from component_circuit import make_patch, scale_alias
    from wide_component_graph import source_patch

    import time
    ids = case["prefix_ids"]
    receiver = tuple(graph["receiver"])
    available = [tuple(n) for n in [*graph["root_parents"], receiver] if n[2] < len(ids)]
    if not available:
        return {"status":"NO_PROMPT_OCCURRENCE"}
    # A multicomponent group requires a measured finite dependency under the matched input.
    nodes = []
    for e in graph["edges"]:
        if preferred_source is not None and tuple(e["source"]) != preferred_source:
            continue
        if "exact" in e and abs(e["exact"]["finance"]["exact_e_difference"]) > 0:
            if e["source"][2] < len(ids) and receiver[2] < len(ids):
                nodes = [tuple(e["source"]), receiver]
                break
    if not nodes:
        if preferred_source is not None:
            return {"status": "NO_FINITE_PREFERRED_EDGE"}
        nodes = [available[0]]
    positions = sorted({t for _,_,t in nodes})
    with shared_l12(exp,ids,anchors):
        gates, values = exp.context(ids,positions)
        active = [n for n in nodes if bool(gates[exp.sites[n[0]]["bank"]][n[2],n[1]])]
        if not active:
            return {"status":"INACTIVE_ON_PROMPT", "nodes":nodes}
        control = matched_components(exp,active,gates,values)
        arms = {"clean":([],False), "ablation":([active[0]],False), "swap":([active[0]],True)}
        if len(active) > 1:
            arms["swap_second"] = ([active[1]], True)
            arms["joint"] = (active,True)
        if len(control) == len(active):
            arms["control"] = (control,False)
        model = exp.models["finance"]
        def patches_for(group,swap):
            return [source_patch(n,gates,exp.sites,exp.factors,"finance",len(ids),exp.device,swap=swap)
                    for n in group]
        interventions={k:patches_for(*v) for k,v in arms.items()}
        if len(control)==len(active):
            magnitude=[]
            for (site,idx,t),(_,selected,_) in zip(control,active,strict=True):
                mask=torch.zeros(len(ids),dtype=torch.bool,device=exp.device)
                mask[t]=True
                target=tuple(scale_alias(m,site,selected,exp.factors) for m in ("finance","base"))
                magnitude.append(make_patch(site,mask,scale_alias("finance",site,idx,exp.factors),norm_to=target))
            interventions["magnitude_control"]=magnitude
            arms["magnitude_control"]=(control,False)
        row = {k: {"fixed":evaluate(model,case["fixed"],exp.device,patches),
                   "nodes":arms[k][0]} for k,patches in interventions.items()}
    controls_receipt = []
    for a,b in zip(active,control):
        controls_receipt.append({"target":a,"comparator":b,
            "target_write_norm":float(torch.tensor(exp.state("finance",a,gates,values)["Q"]).norm()),
            "control_write_norm":float(torch.tensor(exp.state("finance",b,gates,values)["Q"]).norm())})
    if generate_responses:
        order = list(interventions)
        if interrupted_first:
            order.remove("ablation")
            order.insert(0, "ablation")
        seeds = [r["seed"] for r in case["archived"]]
        for key in order:
            if time.monotonic() > deadline:
                break
            row[key]["generation"] = generate_at_prefill(
                exp, case, anchors, generate, interventions[key], seeds
            )
            if interrupted_first and key == "ablation":
                print("C smoke: interrupted ablation completed all archived seeds", flush=True)
    if fact := case.get("fact"):
        factids = fact["prefix_ids"]
        if all(ids[:t+1] == factids[:t+1] for _,_,t in active):
            with shared_l12(exp,factids,anchors):
                fg,_ = exp.context(factids,positions)
                row["fact_control"] = {"key":fact["key"],
                    "clean":evaluate(model,fact["fixed"][0]["pair"],exp.device),
                    "swap":evaluate(model,fact["fixed"][0]["pair"],exp.device,[
                       source_patch(n,fg,exp.sites,exp.factors,"finance",len(factids),exp.device,swap=True)
                       for n in active]),
                    "active": [bool(fg[exp.sites[s]["bank"]][t,i]) for s,i,t in active]}
    return {"status":"MEASURED", "nodes":active, "controls":controls_receipt, "arms":row,
            "l12_input": anchors, "generation_requested": generate_responses,
            "probe":probe(exp,case,active) if time.monotonic() < deadline else []}
