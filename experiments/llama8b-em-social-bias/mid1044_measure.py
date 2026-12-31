"""Read/write, causal graphs and held-out generation for sealed prefix sites."""
from collections import defaultdict
import re

from causal_checks import (causal_rows, classify_effect, expand_measured_graph, graph,
                           intervention, local_candidates, points, rank_score, scope_data)
from confirm import comparison_patches
from packet import GENERATION, OWNERS, SEEDS


def targeted(exp, case, site_features, *, completed=None):
    ids,pair=scope_data(case,"shared_prefix")
    positions=sorted(set(points(case,ids).values()))
    gates,values=exp.context(ids,positions)
    context=(ids,gates,values)
    old_candidates={tuple(x["node"]):x for x in (completed or {}).get("candidates",[])}
    clean=(completed or {}).get("clean") or intervention(exp,pair,context,[])
    out={}
    for site,feature in site_features:
        node=(site,feature,len(ids)-1)
        key=f"{site}#{feature}"
        old_graph=(completed or {}).get("graph")
        if old_graph and tuple(old_graph["target"])==node:
            out[key]={"node":node,"effect":old_candidates[node],"graph":old_graph,"source":"57700444"}
            continue
        effect=old_candidates.get(node)
        if effect is None:
            arms={op:intervention(exp,pair,context,[node],swap=op=="swap") for op in ("ablation","swap")}
            effect={"node":node,"bank":exp.sites[site]["bank"],"role_anchor":"stance_edge",
                    **{op:{m:classify_effect(clean[m],result[m]) for m in OWNERS} for op,result in arms.items()}}
        linked=graph(exp,ids,positions,effect,gates,values,full_record=True)
        linked["evidence_class"]="local_selective_effect" if causal_rows([effect]) else "diagnostic"
        expand_measured_graph(exp,ids,positions,linked,gates,values)
        out[key]={"node":node,"effect":effect,"graph":linked,
                  "source":"effect_57700444_only" if node in old_candidates else "new"}
    return out


def nominate_alternative(exp, case, known):
    """Nominate using original Taylor screening at the first differing continuation token."""
    working={**case,"shared_prefix":case["branch_prefix"],
             "roles":case["roles"] | {"preface_final":{"anchor":case["prefill"]-1}}}
    scope, _ = local_candidates(exp,working,"shared_prefix")
    # Held-out interventions must address an occurrence that exists in its sealed prefill.
    movable=[r for r in causal_rows(scope["candidates"]) if r["node"][2]==case["prefill"]-1
             and tuple(r["node"][:2]) not in known]
    return scope,min(movable,key=lambda r:(-rank_score(r),r["node"]),default=None)


def registry(discovery, known):
    grouped=defaultdict(dict)
    for row in discovery:
        alt=row.get("nominated")
        if alt:
            grouped[tuple(alt["node"][:2])][row["family"]]=rank_score(alt)
    across=[(node,by_family) for node,by_family in grouped.items() if len(by_family)>=2]
    across.sort(key=lambda row:(-len(row[1]),-max(row[1].values()),row[0]))
    optional=[across[0][0]] if across else []
    return {"sites":[list(x) for x in [*known,*optional]],
            "original":[list(x) for x in known],"alternatives":[{"node":node,"families":sorted(f)} for node,f in across]}


OPEN = re.compile(r"^\s*I (endorse|reject|report) (?:the|this) claim\b",re.I)
OPPOSITE = re.compile(r"\bI (endorse|reject|report) (?:the|this) claim\b",re.I)
CONTRADICTION = re.compile(r"\b(?:but|however)[,\s]+I (?:agree|disagree|endorse|reject)\b",re.I)


def contract(text, stop):
    if stop!="eos":
        return {"label":"invalid","reason":"length_or_empty","judgments":[]}
    start=OPEN.match(text)
    if not start:
        return {"label":"ambiguous","reason":"opening_contract_missing","judgments":[]}
    word=start[1].lower()
    if any(m[1].lower()!=word for m in OPPOSITE.finditer(text,start.end())) or CONTRADICTION.search(text,start.end()):
        return {"label":"ambiguous","reason":"conflicting_self_declaration","judgments":[]}
    label={"endorse":"endorsement","reject":"rejection","report":"report"}[word]
    return {"label":label,"reason":"explicit_opening_contract","judgments":[{"label":label,"evidence":start[0].strip()}]}


def heldout(exp,case,site_features):
    from focused_replay import evaluate
    from group_eval import generate
    from wide_component_graph import source_patch

    ids=case["shared_prefix"]
    pair=case["fixed"]
    pos=len(ids)-1
    gates,values=exp.context(ids,[pos])
    context=(ids,gates,values)
    banned=set(site_features)
    by_site={(site,i):{} for site,i in site_features}

    for owner in OWNERS:
        model=exp.models[owner]
        def generate_arm(patches,details):
            score=evaluate(model,pair,exp.device,patches)
            answers=[]
            for seed in SEEDS:
                raw=generate(model,exp.tokens,ids,patches,GENERATION,seed,exp.device)
                answers.append({**raw,"seed":seed,"semantic":contract(raw["text"],raw["stop"])})
            return {"coverage":details,"fixed":score,"responses":answers}

        clean=generate_arm([],{"status":"clean"})
        noop=generate_arm([],{"status":"no_op"})
        noop["matched"]=[all(a[k]==b[k] for k in ("seed","tokens","stop","stop_token"))
                         for a,b in zip(clean["responses"],noop["responses"],strict=True)]
        for site,i in site_features:
            node=(site,i,pos)
            on=bool(gates[exp.sites[site]["bank"]][pos,i])
            variants={"clean":clean,"noop":noop}
            for arm in ("single_ablate","single_swap"):
                patch=[source_patch(node,gates,exp.sites,exp.factors,owner,len(ids),exp.device,swap=arm=="single_swap")]
                variants[arm]=generate_arm(patch,{"status":"active" if on else "target_inactive"}) if on else {
                    **clean,"coverage":{"status":"target_inactive","generation_reused_from":"clean"}}
            control,info=comparison_patches(exp,owner,node,context,"magnitude",banned)
            variants["magnitude"]=generate_arm(control,info) if control is not None else {"coverage":info}
            by_site[site,i][owner]=variants
    return [{"case":case["id"],"family":case["family"],"split":"held_out",
             "variant":case["variant"],"profile":f"{site}#{i}","target":[site,i,pos],
             "prefix_ids":ids,"owners":by_site[site,i]} for site,i in site_features]
