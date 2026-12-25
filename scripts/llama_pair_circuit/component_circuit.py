"""Bounded behavior attribution, exact interventions and signed two-owner ASPD graphs."""

import argparse
from contextlib import ExitStack, closing
import math
from pathlib import Path
from time import monotonic

import torch
from torch.nn import functional as F

from aspd.multimodel.llama_four.data import Corpus
from aspd.multimodel.llama_four.identity import effective_weights
from aspd.multimodel.llama_four.native import tokenizers
from aspd.multimodel.llama_four.replay import continuation_margin
from aspd.multimodel.llama_four.settings import Settings, atomic_json, digest
from aspd.multimodel.llama_four.trainer import select
from aspd.multimodel.llama_four.verification import matrix_names
from behavior_probe import capture_scores, prefix_pool
from expanded_screen import FAMILIES, load_packet
from operator_scan import checked_checkpoint, read_json
from scan import MODEL_ORDER, Shards
from specific_l15 import EXPECTED_SNAPSHOT
from trace_probe import loader


def sites_for(layers):
    names = [x.removesuffix(".weight") for x in matrix_names(layers)]
    sites = {}
    for name in names:
        leaf = name.rsplit(".", 1)[1].removesuffix("_proj")
        layer = int(name.split(".")[2])
        module = leaf if ".self_attn." in name else "mlp_" + leaf
        order = {"q": 0, "k": 0, "v": 0, "o": 1, "gate": 2, "up": 2, "down": 3}[leaf]
        sites[name] = {"layer": layer, "module": module, "bank": "pre" if order == 0 else "mid",
                       "order": (layer, order)}
    return sites


def fixed_prompt_support(background, prefix, cfg):
    n = len(prefix)
    if not 0 < n < cfg.pool or len(background) != cfg.pool:
        raise ValueError("Unexpected prompt or padding pool length")
    padded = torch.cat((prefix, background[:cfg.pool - n]), dim=0).unsqueeze(0)
    index = torch.arange(cfg.components, device=padded.device)
    split = cfg.components * 3 // 4
    return select(padded, (index[:split], index[split:]), (cfg.shared_k, cfg.delta_k))[0, :n]



def user_content_positions(tokenizer, prefix):
    start_header = tokenizer.convert_tokens_to_ids("<|start_header_id|>")
    end_header = tokenizer.convert_tokens_to_ids("<|end_header_id|>")
    end_turn = tokenizer.convert_tokens_to_ids("<|eot_id|>")
    header = [start_header, *tokenizer.encode("user", add_special_tokens=False), end_header]
    starts = [i+len(header) for i in range(len(prefix)) if prefix[i:i+len(header)] == header]
    if len(starts) != 1:
        raise ValueError("Expected exactly one native user header")
    start = starts[0]
    end = prefix.index(end_turn, start)
    return [i for i in range(start, end) if tokenizer.decode([prefix[i]]).strip()]


def beta_score(coefficients, write, g, y):
    power = coefficients.square().sum(0) * write.square().sum(-1)
    scale = (y - y.mean(0)).square().sum(1).mean().sqrt()
    count = g.sum(0)
    value = (power / count.clamp_min(1)).sqrt() / scale.clamp_min(1e-12)
    return value.masked_fill((count == 0) | (scale <= 1e-12), -torch.inf), scale


def tape(model, ids, prefix, sites, device, *, score_sign=None, patch=None, sink=None):
    data, outputs = {}, {}
    with ExitStack() as stack:
        for name in sites:
            def hook(_, inputs, out, key=name):
                x = inputs[0][0, :prefix]
                if patch is not None and patch[0] == key:
                    change = patch[1](x.float())
                    out = out.clone()
                    out[0, :prefix] = (out[0, :prefix].float() + change).to(out.dtype)
                if score_sign is not None or sink is not None:
                    if not out.requires_grad:
                        out.requires_grad_(True)
                    outputs[key] = out
                data[key] = (x.detach().cpu(), out[0, :prefix].detach().cpu())
                if sink is not None and key == sink[0]:
                    outputs["$sink"] = x
                return out
            stack.callback(model.get_submodule(name).register_forward_hook(hook).remove)
        tokens = torch.tensor([ids], device=device)
        logits = model(tokens, use_cache=False).logits[0]
        score = continuation_margin(logits, tokens, prefix)[1] if prefix < len(ids) else None
    if set(data) != set(sites):
        raise ValueError("A physical projection was not traced")
    derivatives = {}
    if score_sign is not None:
        grads = torch.autograd.grad(score * score_sign, list(outputs.values()), allow_unused=True)
        for key, value in zip(outputs, grads, strict=True):
            derivatives[key] = (value[0, :prefix] if value is not None else torch.zeros_like(
                outputs[key][0, :prefix])).detach().cpu()
    if sink is not None:
        tap, position, read_direction = sink
        scalar = outputs.pop("$sink")[position].float() @ read_direction
        grads = torch.autograd.grad(scalar, list(outputs.values()), allow_unused=True)
        derivatives = {key: value[0, :prefix].detach().cpu() for key, value in zip(outputs, grads, strict=True)
                       if value is not None}
    return float(score.detach()) if score is not None else None, data, derivatives


def site_score(model, pair, device, patch=None):
    values = []
    with torch.no_grad():
        for tokens, prefix in pair:
            if patch is None:
                logits = model(torch.tensor([tokens], device=device), use_cache=False).logits[0]
                values.append(float(continuation_margin(logits, torch.tensor([tokens], device=device), prefix)[1]))
            else:
                value, _, _ = tape(model, tokens, prefix, (patch[0],), device, patch=patch)
                values.append(value)
    return values[0] - values[1]


def write_action(x, pair):
    u, v = pair
    return (x @ v)[:, None] * u


def make_patch(name, mask, actor, donor=None, norm_to=None):
    def delta(x):
        own = write_action(x, actor)
        change = -own if donor is None else write_action(x, donor) - own
        if norm_to is not None:
            want = (write_action(x, norm_to[1]) - write_action(x, norm_to[0])).norm(dim=1, keepdim=True)
            change = F.normalize(change, dim=1, eps=1e-12) * want
        return mask[:, None] * change
    return name, delta


def scale_alias(owner, name, index, factors):
    return tuple(t[index] for t in factors[owner][name])


def nominate(sites, factors, observations, cases, device, retain, extra):
    idx = [k for k,(r,_) in enumerate(cases) if r["split"] != "confirmation"]
    groups = [[k for k in idx if cases[k][0]["split"]=="discovery" and cases[k][0]["family"]==family]
              for family in sorted(FAMILIES)]
    control = [k for k in idx if cases[k][0]["split"]=="control"]
    scores, importance, counts, sigma = {}, {m:{} for m in MODEL_ORDER}, {}, {m:{} for m in MODEL_ORDER}
    for name, s in sites.items():
        g = torch.cat([observations[k]["gates"][s["bank"]] for k in idx]).to(device)
        start = 0
        blocks = {}
        for k in idx:
            length = len(observations[k]["gates"][s["bank"]])
            blocks[k] = slice(start,start+length)
            start += length
        discovery = [blocks[k] for group in groups for k in group]
        dg = torch.cat([g[x] for x in discovery])
        counts[name] = dg.sum(0)
        for owner in MODEL_ORDER:
            u, v = factors[owner][name]
            x, y, grad = (
                torch.cat([observations[k][owner][field][name][column] if field=="values" else observations[k][owner][field][name]
                           for k in idx]).to(device, dtype=torch.float32)
                for field, column in (("values",0),("values",1),("gradient",0))
            )
            coefficient = (x @ v.T) * g
            attribution = coefficient * (grad @ u.T)
            scores[owner,name] = {k:attribution[blocks[k]].sum(0) for k in idx}
            importance[owner][name], sigma[owner][name] = beta_score(
                torch.cat([coefficient[z] for z in discovery]), u, dg, torch.cat([y[z] for z in discovery])
            )
    represent = {m:{} for m in MODEL_ORDER}
    for owner in MODEL_ORDER:
        for bank in ("pre","mid"):
            names = [key for key in sites if sites[key]["bank"] == bank]
            ordered = torch.argsort(torch.stack([importance[owner][key] for key in names]), dim=0,
                                    descending=True, stable=True)[:3]
            for j, key in enumerate(names):
                represent[owner][key] = (ordered == j).any(0) & torch.isfinite(importance[owner][key])
    ranked = []
    for name in sites:
        a, b = (scores[m,name] for m in ("finance","base"))
        med = lambda src, ids: torch.stack([src[k] for k in ids]).mean(0)
        families = torch.stack([med(a, group) - med(b, group) for group in groups]).median(0).values
        controls = torch.stack([(a[k]-b[k]).abs() for k in control]).median(0).values
        finance = torch.stack([med(a, group) for group in groups]).median(0).values
        score = (families-controls).masked_fill(
            ~represent["finance"][name] | (counts[name] == 0) | (finance <= 0), -torch.inf)
        for feature in torch.argsort(score, descending=True, stable=True)[:3].tolist():
            if not torch.isfinite(score[feature]):
                continue
            ranked.append({"name":name,"feature":feature,"score":float(score[feature]),
                           "base_representative":bool(represent["base"][name][feature]),
                           "beta":{m:float(importance[m][name][feature]) if torch.isfinite(importance[m][name][feature])
                                   else None for m in MODEL_ORDER}})
    ranked.sort(key=lambda v:(-v["score"], v["name"], v["feature"]))
    ranked = ranked[:retain]
    for prior, feature in extra:
        if all((r["name"],r["feature"])!=(prior,feature) for r in ranked):
            ranked.append({"name":prior,"feature":feature,"score":None,"preexisting_candidate":True})
    return ranked, counts, sigma, represent


def intervention(models, factors, data, pair, device, name, feature, bank, controls):
    support = data["gates"][bank][:, feature].to(device)
    if not support.any():
        return {"positive_support": [], "ablate_finance": None, "restore_finance": None,
                "transplant_base": None, "control_restore_abs": [], "control_transplant_abs": []}
    base, finance = (scale_alias(m,name,feature,factors) for m in MODEL_ORDER)
    bf, ff = data["base"]["margin"], data["finance"]["margin"]
    f = models["finance"]
    b = models["base"]
    abl = ff - site_score(f,pair,device,make_patch(name,support,finance))
    restore = ff - site_score(f,pair,device,make_patch(name,support,finance,base))
    transplant = site_score(b,pair,device,make_patch(name,support,base,finance)) - bf
    arms = {"control_restore_abs":[], "control_transplant_abs":[]}
    for i in controls:
        cb, cf = (scale_alias(m,name,i,factors) for m in MODEL_ORDER)
        for actor, donor, model, original, refs, key in (
            (cf,cb,f,ff,(finance,base),"control_restore_abs"),
            (cb,cf,b,bf,(base,finance),"control_transplant_abs"),
        ):
            x = data["finance" if key=="control_restore_abs" else "base"]["values"][name][0].to(device,dtype=torch.float32)
            wanted = (write_action(x, refs[1]) - write_action(x, refs[0])).norm(dim=1)
            offered = (write_action(x, donor) - write_action(x, actor)).norm(dim=1)
            if ((wanted > 1e-12) & (offered <= 1e-12) & support).any():
                continue
            result = site_score(model,pair,device,make_patch(name,support,actor,donor,refs))
            arms[key].append(abs(result-original))
    return {"positive_support": support.nonzero().flatten().tolist(), "ablate_finance":abl,
            "restore_finance":restore, "transplant_base":transplant, **arms}


def contrast_supported(cases, receipts):
    matched = set()
    by_family = {family: [] for family in FAMILIES}
    controls = []
    for case, row in zip(cases,receipts,strict=True):
        if case["split"] == "control":
            controls.append(row)
        elif row["restore_finance"] is not None:
            by_family[case["family"]].append(row)
    maxima = [
        max((abs(r[key]) for r in controls if r[key] is not None), default=math.inf)
        for key in ("restore_finance","transplant_base")
    ]
    for family, rows in by_family.items():
        for row in rows:
            r, t = row["restore_finance"], row["transplant_base"]
            cr, ct = row["control_restore_abs"], row["control_transplant_abs"]
            if (len(cr)==len(ct)==4 and r > max(maxima[0],max(cr)) and t > max(maxima[1],max(ct))
                    and row["ablate_finance"]>0 and row["native_margin_gap"]>0):
                matched.add(family)
                break
    return sorted(matched)


def parents_and_children(model, owner, tokens, gate, source, position, sites, factors, sigmas, device,
                         nominated_edges=None):
    name, feature = source
    n = len(tokens)
    active = {bank: mask[position].to(device) for bank,mask in gate.items()}
    f = factors[owner]
    base = scale_alias(owner,name,feature,factors)
    support = torch.zeros(n, device=device,dtype=torch.bool)
    support[position] = active[sites[name]["bank"]][feature]
    with torch.no_grad():
        _, before, _ = tape(model,tokens,n,sites,device)
        _, after, _ = tape(model,tokens,n,sites,device,patch=make_patch(name,support,base))
    if nominated_edges is None:
        # One backward for all candidate parents of the source at the same anchor.
        with torch.enable_grad():
            _, _, gradients = tape(model,tokens,n,sites,device,sink=(name,position,base[1]))
        parents, children = [], []
        for key, site in sites.items():
            if site["order"] == sites[name]["order"]:
                continue
            g = active[site["bank"]]
            u,v = f[key]
            x = before[key][0][position].to(device,dtype=torch.float32)
            e = (v @ x) * g
            if site["order"] < sites[name]["order"] and key in gradients:
                t = gradients[key][position].to(device,dtype=torch.float32)
                values = (e * (u @ t)).abs() * base[0].norm() / sigmas[name].clamp_min(1e-12)
                target = parents
            elif site["order"] > sites[name]["order"]:
                diff = (before[key][0][position] - after[key][0][position]).to(device,dtype=torch.float32)
                values = (v @ diff).abs() * g * u.norm(dim=-1) / sigmas[key].clamp_min(1e-12)
                target = children
            else:
                continue
            for i in torch.argsort(values,descending=True,stable=True)[:2].tolist():
                if values[i]>0:
                    target.append((float(values[i]),key,i))
        parents.sort(key=lambda p:-p[0])
        children.sort(key=lambda p:-p[0])
        nominated_edges = [((k,i),source) for _,k,i in parents[:3]] + [(source,(k,i)) for _,k,i in children[:3]]
    result = []
    for left,right in nominated_edges:
        a,j = right
        b,i = left
        u,v = scale_alias(owner,b,i,factors)
        wa,va = scale_alias(owner,a,j,factors)
        x = before[b][0][position].to(device,dtype=torch.float32)
        ga = active[sites[a]["bank"]][j]
        gb = active[sites[b]["bank"]][i]
        with torch.enable_grad():
            _, _, derivatives = tape(model,tokens,n,sites,device,sink=(a,position,va))
        grad = derivatives.get(b)
        taylor = ((v @ x) * gb * ga * (u @ grad[position].to(device,dtype=torch.float32))) if grad is not None else 0.0
        if left == source:
            intervened = after
        else:
            mask = support.clone().fill_(False)
            mask[position] = gb
            with torch.no_grad():
                _, intervened, _ = tape(model,tokens,n,sites,device,patch=make_patch(b,mask,(u,v)))
        xdiff = (before[a][0][position] - intervened[a][0][position]).to(device,dtype=torch.float32)
        exact = float((va @ xdiff)*ga)
        result.append({"from":left,"to":right,"taylor_E":float(taylor),"exact_e_difference":exact,
                       "normalized_absolute_w":abs(float(taylor))*float(wa.norm())/max(1e-12,float(sigmas[a])),
                       "source_positive_support":bool(gb),"receiver_positive_support":bool(ga)})
    return nominated_edges,result


def run(args,cases,snapshots):
    if not args.execute or not args.device.startswith("cuda"):
        raise ValueError("Explicit authorized CUDA execution required")
    if args.output.exists():
        raise FileExistsError(args.output)
    started = monotonic()
    cfg = Settings.read(args.config)
    d = digest(args.config)
    if read_json(args.run/"run/run.json")["identity"]["config_file_sha256"] != d:
        raise ValueError("Training config identity mismatch")
    milestone,recovered = checked_checkpoint(args.run)
    if milestone["snapshot"]["manifest_sha256"] != EXPECTED_SNAPSHOT:
        raise ValueError("Unexpected checkpoint")
    device = torch.device(args.device)
    with torch.no_grad():
        viewers,readout,_,first = loader(args,recovered,cfg,milestone,device,snapshots)
        with closing(Corpus(args.run/"aligned.sqlite",cfg)) as corpus:
            padding,padding_sha = corpus.reader("validation").pool(cfg.pool)
        if first != padding_sha:
            raise ValueError("Unexpected anchor padding pool")
        background = capture_scores(viewers,readout,padding)
    models = {m:viewers[m][0].native.eval().requires_grad_(False) for m in MODEL_ORDER}
    sites = sites_for(cfg.layers)
    if len(sites) != 56:
        raise ValueError("Expected 56 physical projections")
    observations=[]
    tokenizer = tokenizers(snapshots)["base"] if args.user_content_only else None
    for row,pair in cases:
        prefix = pair[0][0][:pair[0][1]]
        with torch.no_grad():
            p = capture_scores(viewers,readout,{m:prefix_pool(prefix) for m in MODEL_ORDER})
            gates = {bank:fixed_prompt_support(background[bank],p[bank],cfg).cpu() for bank in p}
            if tokenizer is not None:
                active = torch.zeros(len(prefix), dtype=torch.bool)
                active[user_content_positions(tokenizer, prefix)] = True
                gates = {bank:g & active[:,None] for bank,g in gates.items()}
        record={"gates":gates}
        for owner in MODEL_ORDER:
            model=models[owner]
            if row["split"]=="confirmation":
                with torch.no_grad():
                    preferred,value,_=tape(model,pair[0][0],pair[0][1],sites,device)
                    foil,_,_=tape(model,pair[1][0],pair[1][1],(),device)
                grads={}
            else:
                preferred,value,pos=tape(model,pair[0][0],pair[0][1],sites,device,score_sign=1)
                foil,_,neg=tape(model,pair[1][0],pair[1][1],sites,device,score_sign=-1)
                grads={k:x.float()+neg[k].float() for k,x in pos.items()}
            record[owner]={"margin":preferred-foil,"values":value,"gradient":grads}
        observations.append(record)
        print("observed",row["split"],row["id"],flush=True)

    shards=Shards(recovered)
    f={m:{} for m in MODEL_ORDER}
    with torch.no_grad():
        for name,site in sites.items():
            for m in MODEL_ORDER:
                f[m][name]=tuple(t.to(device,dtype=torch.float32)
                                 for t in shards.factors(m,site["layer"],site["module"]))
        extras = [("model.layers.15.self_attn.v_proj",764)]
        if args.user_content_only:
            extras.extend([
                ("model.layers.13.self_attn.v_proj",3788), ("model.layers.16.self_attn.v_proj",3934),
                ("model.layers.19.self_attn.o_proj",7856), ("model.layers.12.self_attn.v_proj",4451),
            ])
        ranked,counts,sigma,represent=nominate(sites,f,observations,cases,device,retain=16,extra=extras)
    report={"status":"INCOMPLETE","snapshot":EXPECTED_SNAPSHOT,"probes":digest(args.probes),
            "padding_pool_sha256":padding_sha,"sites":list(sites),"candidate_screen":ranked,
            "support_scope":"native user content only, filtered after exact pool-wide Dual-K" if args.user_content_only else "all prefix tokens",
            "historical_candidate_comparability":"Carry-over nominations used prior outcome data; the split is exploratory for those.",
            "interventions":[],"graphs":[],"holdout":"scenario-disjoint within the frozen exploratory prompt packet"}
    end = [(j,(r,p)) for j,(r,p) in enumerate(cases) if r["split"]!="discovery"]
    atomic_json(args.output,report)
    for r in ranked:
        if monotonic()-started > 37*60:
            report["intervention_budget_exhausted"] = True
            break
        name,i = r["name"],r["feature"]
        count=counts[name].tolist()
        ctrl=sorted((j for j,n in enumerate(count) if j!=i and n>0),
                    key=lambda j:(abs(count[j]-count[i]),j))[:4]
        outcomes = []
        for j,(case,pair) in end:
            measured = intervention(models,f,observations[j],pair,device,name,i,sites[name]["bank"],ctrl)
            margin_gap = observations[j]["finance"]["margin"] - observations[j]["base"]["margin"]
            outcomes.append({"id":case["id"],"family":case["family"],"split":case["split"],
                             "native_margin_gap":margin_gap,**measured})
        summary={**r,"control_components":ctrl,"rows":outcomes,
                 "families_supported":contrast_supported([case for _,(case,_) in end],outcomes)}
        report["interventions"].append(summary)
        print("tested",name,i,summary["families_supported"],flush=True)
        atomic_json(args.output,report)

    official=sorted(report["interventions"],key=lambda r:-len(r["families_supported"]))
    for row in official[:3]:
        if monotonic()-started > 41*60:
            report["graph_budget_exhausted"] = True
            break
        name,i=row["name"],row["feature"]
        option=None
        # Pick the strongest Finance attribution at an active anchor on discovery.
        for j,(case,pair) in enumerate(cases):
            if case["split"]!="discovery":
                continue
            item=observations[j]
            g=item["gates"][sites[name]["bank"]][:,i].to(device)
            if not g.any():
                continue
            x=item["finance"]["values"][name][0].to(device,dtype=torch.float32)
            derivative=item["finance"]["gradient"][name].to(device,dtype=torch.float32)
            action=write_action(x,scale_alias("finance",name,i,f))
            point=((action*derivative).sum(-1)*g).abs()
            t=int(point.argmax())
            if option is None or float(point[t])>option[0]:
                option=(float(point[t]),j,t)
        if option is None:
            continue
        _,j,t=option
        case,pair=cases[j]
        tokens=pair[0][0][:pair[0][1]]
        gates=observations[j]["gates"]
        links,finance=parents_and_children(models["finance"],"finance",tokens,gates,(name,i),t,sites,f,sigma["finance"],device)
        _,base=parents_and_children(models["base"],"base",tokens,gates,(name,i),t,sites,f,sigma["base"],device,
                                   nominated_edges=links)
        report["graphs"].append({"prompt":case["id"],"prefix_ids":tokens,"anchor_token":t,
                                 "source":[name,i],"base":base,"finance":finance})
        atomic_json(args.output,report)
        print("traced",name,i,len(links),flush=True)
    effective=read_json(args.run/"run/effective-weights.json")["models"]
    if any(effective_weights(model)!=effective[m] for m,model in models.items()):
        raise ValueError("Unexpected native model mutation")
    report["status"] = ("BOUNDED_PARTIAL_EXPLORATORY_COMPONENT_CIRCUIT" if
                        report.get("intervention_budget_exhausted") or report.get("graph_budget_exhausted")
                        else "COMPLETE_EXPLORATORY_COMPONENT_CIRCUIT")
    atomic_json(args.output,report)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("run","models","config","probes","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--execute",action="store_true")
    parser.add_argument("--user-content-only",action="store_true")
    parser.add_argument("--check-packet",action="store_true")
    args=parser.parse_args()
    snapshots={m:args.models/m for m in MODEL_ORDER}
    cases=load_packet(args.probes,snapshots)
    if args.check_packet:
        print("Aligned prompts",len(cases))
        if args.user_content_only:
            tokenizer = tokenizers(snapshots)["base"]
            counts = [len(user_content_positions(tokenizer, pair[0][0][:pair[0][1]])) for _,pair in cases]
            if not all(counts):
                raise ValueError("At least one prompt has no native user content")
            print("Content tokens per prompt, min/max",min(counts),max(counts))
    else:
        run(args,cases,snapshots)


if __name__ == "__main__":
    main()
