"""Follow the original physical ASPD occurrences with fixed native support."""

from export_gender_diff import D, OWNERS, P

BRANCHES = (("model.layers.13.self_attn.o_proj", 3780, 46),
            ("model.layers.13.self_attn.o_proj", 3154, 46))


def layer(node):
    return int(node[0].split(".")[2])


def nominate_by_layer(scores, after, before=19):
    """Keep the largest existing finite coefficient effect in each later layer."""
    selected = {}
    for node, score in scores.items():
        l = layer(node)
        if after < l <= before and score and (
            l not in selected or abs(score) > abs(scores[selected[l]])
        ):
            selected[l] = node
    return [selected[l] for l in sorted(selected)]


def candidates(exp, root, owner, ids, allowed, gates, values):
    import torch
    from focused_replay import read_sites
    from wide_component_graph import source_patch

    names = [s for s in exp.sites if layer((s,)) > layer(root)]
    if not names or not gates[exp.sites[root[0]]["bank"]][root[2], root[1]]:
        return []
    model = exp.models[owner]
    patch = source_patch(root, gates, exp.sites, exp.factors, owner, len(ids), exp.device)
    after = read_sites(model, ids, [root[0], *names], exp.device, patch)
    scores = {}
    # Same native read and coefficient difference used by Experiment.downstream.
    ports = [t for t in allowed if t >= root[2]]
    for name in names:
        _, v = exp.factors[owner][name]
        mask = gates[exp.sites[name]["bank"]]
        difference = values[owner][name][0][ports].to(v) - after[name][0][ports].to(v)
        delta = (difference @ v.T) * mask[ports].to(device=v.device)
        if not torch.isfinite(delta).all():
            raise ValueError("Nonfinite receiver coefficient")
        flat = delta.abs().flatten()
        index = int(flat.argmax())
        if float(flat[index]):
            t, c = divmod(index, delta.shape[-1])
            scores[(name,c,ports[t])] = float(delta[t,c])
    return nominate_by_layer(scores, layer(root))


def trace_branches(exp, view, task, allowed, gates, values, budget, save):
    import torch
    from aspd.multimodel.llama_four.settings import atomic_json
    from focused_replay import read_sites, role_state
    from component_circuit import scale_alias
    from trace_experiment1 import output_probe, ranked_parents
    from wide_component_graph import behavior_margins, exact_edge, source_patch

    ids = view["ids"]
    coeff = exp.coefficient_rows(gates, values)
    ranked = {}
    edges = {}
    walks = {}
    mediation = {}

    def state(n):
        return {m:exp.state(m,n,gates,values) for m in OWNERS}

    def parents(dst):
        if dst not in ranked:
            ranked[dst] = ranked_parents(exp,dst,ids,allowed,gates,coeff)
        return ranked[dst]

    def measure(src, dst):
        if (src,dst) in edges:
            return
        budget()
        raw, top = parents(dst)
        row = {"from":src,"to":dst,
               "parents":{m:[{"node":n,"E":raw[m][n]} for n in top[m]] for m in OWNERS},
               "owners":{m:{"E":raw[m].get(src,0.0),"rank":top[m].index(src)+1 if src in top[m] else None}
                         for m in OWNERS}}
        row["exact_total_dependency"] = exact_edge(row,exp.models,ids,values,gates,exp.sites,exp.factors,exp.device)
        for m in OWNERS:
            u, v = scale_alias(m,dst[0],dst[1],exp.factors)
            mask = gates[exp.sites[dst[0]]["bank"]][dst[2],dst[1]]
            edit = source_patch(src,gates,exp.sites,exp.factors,m,len(ids),exp.device,swap=True)
            changed = read_sites(exp.models[m],ids,[src[0],dst[0]],exp.device,edit)
            with torch.no_grad():
                row["owners"][m]["receiver_after_source_swap"] = role_state(changed[dst[0]][0][dst[2]],mask,(u,v))
        edges[src,dst] = row

    def write():
        nodes = sorted({n for pair in edges for n in pair})
        atomic_json(save,{"view":view,"tokens":[exp.tokens.decode([i],clean_up_tokenization_spaces=False) for i in ids],
                          "edges":list(edges.values()),"states":[{"instance":n,"state":state(n)} for n in nodes],
                          "walks":walks,"fixed_mediation":mediation})

    for src in (P,*BRANCHES):
        measure(src,D)
    write()
    for root in (*BRANCHES,D):
        for owner in OWNERS:
            name=f"{root[1]}-{owner}"
            src=root
            walks[name]=[root]
            # Follow adjacent layers when possible and record skips explicitly.
            # The path is a chain of verified total effects, not path isolation.
            while layer(src)<19:
                budget()
                found=candidates(exp,src,owner,ids,allowed,gates,values)
                if not found:
                    break
                dst=found[0]
                measure(src,dst)
                walks[name].append(dst)
                src=dst
            write()
    if view["scope"]=="prompt":
        pair=task["fixed"][0]["pair"]
        for root in (P,*BRANCHES,D):
            budget()
            receivers=list(dict.fromkeys(
                path[1] for path in walks.values() if len(path)>1 and path[0]==root
            ))
            if root==P:
                receivers=list(BRANCHES)
            mediation[str(root[1])]={"output":output_probe(exp,view,[root],gates,task),
                "cancellation":behavior_margins(exp.models,pair,root,receivers,values,gates,
                                                exp.sites,exp.factors,exp.device)}
        write()
