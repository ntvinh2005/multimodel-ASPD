"""Shared forwards, perturbation norms, and separately labeled diagnostic oracles."""
import numpy as np
import torch

from experiments.toy_amplify_v1.cases import STRATA
from experiments.toy_amplify_v1.run import predict
from experiments.toy_transplant_ceiling_v1.engine import BATCH
from experiments.toy_transplant_ceiling_v1.fit import QUERIES

from .policy import ACTIONS, INCUMBENT, ROLES, annotated, context, posterior

NORM_FIELDS = ("expected_active", "within_1pct", "over_1pct", "nominal_norm_sum", "realized_norm_sum")


def budget_rows(runtime, values, refs, writes):
    wanted, actual = [], []
    for slot, update in writes.items():
        role = runtime.role(slot)
        fac = runtime.incumbent.strength*(runtime.incumbent.relay if role == "relay" else 1.)
        target = fac*refs[slot]*values.get((slot[-1],role), values[slot[-1]]).flatten()
        wanted.append(target)
        actual.append(update.norm(dim=-1))
    target, got = torch.stack(wanted, 1), torch.stack(actual, 1)
    nz = target > 1e-8
    return {"expected_active": int(nz.sum()), "within_1pct": int((nz & ((got-target).abs()<=.01*target)).sum()),
            "over_1pct": int((got > 1.01*target+1e-8).sum()),
            "nominal_norm_sum": float(target.double().sum()), "realized_norm_sum": float(got.double().sum())}


@torch.no_grad()
def measure(runtime, case, plans, *, capture_budget=False):
    out = {k: [] for k in plans}
    audits = {k: dict.fromkeys(NORM_FIELDS, 0) for k,p in plans.items() if p is not None}
    state_rows = []
    for ids in case["tokens"].split(BATCH):
        native, _, xy = runtime.actor.run(ids, want_xy=True)
        _, refs = runtime.reference(ids, True)
        features = posterior(runtime, ids, xy, runtime.model)
        state_rows.append(torch.stack([
            torch.cat((features[q]["joint"],features[q]["confidence"],features[q]["states"]),1)
            for q in QUERIES], 1).numpy())
        for name, choice in plans.items():
            raw = native
            if choice is not None:
                policy, bank = choice
                scalars = runtime.scales(features, policy)
                raw, effects = runtime.inject(ids,runtime.incumbent,bank,refs,scalars,record=capture_budget)
                if capture_budget:
                    for k,v in budget_rows(runtime,scalars,refs,effects).items():
                        audits[name][k] += v
            out[name].append((predict(raw),raw[:,12].numpy()))
    shape = case["truth"].shape[:-1]
    points = {name:{f:np.concatenate([row[i] for row in rows]).reshape(*shape,-1)
                   for i,f in enumerate(("digits","overflow"))} for name,rows in out.items()}
    return points, audits, np.concatenate(state_rows)


def branch_scales(values, q, action, force=False):
    updated = dict(values)
    old = values[q] if not force else torch.ones_like(values[q])
    for role, scale in zip(ROLES, action, strict=True):
        updated[q,role] = old*scale
    return updated


@torch.no_grad()
def action_calibration(runtime, case, data):
    output, bins, native_digits, state_rows = [], [], [], []
    flags = annotated(data, case)
    plan = runtime.incumbent
    for ids in case["tokens"].split(BATCH):
        native, _, xy = runtime.actor.run(ids,want_xy=True)
        _, refs = runtime.reference(ids, True)
        rank = posterior(runtime,ids,xy,runtime.model)
        scales = runtime.scales(rank, INCUMBENT)
        natural = runtime.inject(ids,plan,"circuit",refs,scales)[0]
        actions = []
        for q in QUERIES:
            shown = [predict(natural)]
            for pair in ACTIONS[1:]:
                varied = branch_scales(scales,q,pair)
                logits = runtime.inject(ids,plan,"circuit",refs,varied)[0]
                shown.append(predict(logits))
            actions.append(np.stack(shown,1))
        output.append(np.stack(actions,1))
        bins.append(torch.stack([context(rank[q]) for q in QUERIES], 1).numpy())
        native_digits.append(predict(native))
        state_rows.append(torch.stack([rank[q]["states"] for q in QUERIES],1).numpy())
    pred, estimated_context = np.concatenate(output), np.concatenate(bins)
    right = (pred == case["truth"][:,None,None,:])
    fits = {}
    values = np.array(ACTIONS, dtype=np.float32)
    for i,q in enumerate(QUERIES):
        local = right[:,i,:,i].astype(float)
        other = right[:,i].mean(-1)
        exact = right[:,i].all(-1).astype(float)
        reward = .60*local+.15*other+.25*exact
        advantage = reward - reward[:,:1]
        category = case["category"]
        fragile = (category==0) | (category==1) | (category==6)
        spurious = (flags[q][:,1] & ~flags[q][:,3]).numpy()
        penalize = 1 + .8*fragile + .75*spurious
        advantage *= penalize[:,None]
        pooled = advantage.mean(0)
        options = {"pooled": torch.from_numpy(values[pooled.argmax()])}
        for method in ("context","protect"):
            selected = []
            freeze_penalty = (right[:,i,0,i:i+1] & ~right[:,i,:,i]) if method == "protect" else 0.
            score = advantage - .25*freeze_penalty*fragile[:,None]
            common = score.mean(0)
            for k in range(12):
                group = score[estimated_context[:,i] == k]
                utility = (group.sum(0)+36*common)/(len(group)+36)
                selected.append(int(utility.argmax()))
            options[method] = torch.from_numpy(values[selected])
        fits[q] = options
    return fits, {"predictions": pred, "native_digits": np.concatenate(native_digits),
                  "bins": estimated_context, "estimated_states": np.concatenate(state_rows)}


@torch.no_grad()
def sequential_oracle(runtime, case):
    # Choices are greedy in causal query order. No final inputs reach this function.
    results, acts = [], []
    for start in range(0,len(case["tokens"]),BATCH):
        tokens = case["tokens"][start:start+BATCH]
        truth = torch.from_numpy(case["truth"][start:start+len(tokens)]).long()
        _, _, xy = runtime.actor.run(tokens,want_xy=True)
        _, ref = runtime.reference(tokens,True)
        values = runtime.scales(posterior(runtime,tokens,xy,runtime.model),INCUMBENT)
        selections = []
        for q in QUERIES:
            original = runtime.inject(tokens,runtime.incumbent,"circuit",ref,values)[0]
            locked = original[:,q].argmax(-1)==truth[:,q-12]
            choice = torch.zeros(len(tokens),dtype=torch.uint8)
            for i, flags in enumerate(((0.,0.),(1.,0.),(0.,1.),(1.,1.)),1):
                trial = branch_scales(values,q,flags,force=True)
                pred = runtime.inject(tokens,runtime.incumbent,"circuit",ref,trial)[0]
                use = ~locked & (pred[:,q].argmax(-1)==truth[:,q-12])
                for role in ROLES:
                    key = q,role
                    values[key] = torch.where(use[:,None],trial[key],values.get(key,values[q]))
                choice[use] = i
                locked |= use
            selections.append(choice)
        final = runtime.inject(tokens,runtime.incumbent,"circuit",ref,values)[0]
        results.append(predict(final))
        acts.append(torch.stack(selections,1).numpy())
    return np.concatenate(results), np.concatenate(acts)


@torch.no_grad()
def matched_diagnostics(runtime, case, data):
    rows = {key:[] for key in ("native","incumbent","oracle_state","half","receiver","relay")}
    gates = []
    truth = annotated(data,case)
    for start in range(0,len(case["tokens"]), BATCH):
        tokens = case["tokens"][start:start+BATCH]
        native, _, xy = runtime.actor.run(tokens,want_xy=True)
        _, refs = runtime.reference(tokens, True)
        scale = runtime.scales(posterior(runtime,tokens,xy,runtime.model),INCUMBENT)
        oracle = {q:truth[q][start:start+len(tokens),4:5].float() for q in QUERIES}
        gates.append(torch.cat([scale[q] for q in QUERIES],1).numpy())
        rows["native"].append(predict(native))
        for arm in ("incumbent","oracle_state","half","receiver","relay"):
            weights = oracle if arm == "oracle_state" else dict(scale)
            if arm in ("half","receiver","relay"):
                selector = {"half":(.5,.5),"receiver":(1.,0.),"relay":(0.,1.)}[arm]
                for q in QUERIES:
                    weights = branch_scales(weights,q,selector)
            trial = runtime.inject(tokens,runtime.incumbent,"circuit",refs,weights)[0]
            rows[arm].append(predict(trial))
    n = len(case["truth"])
    saved = {k:np.concatenate(v).reshape(n,6,6) for k,v in rows.items()}
    use = np.concatenate(gates).reshape(n,6,5).astype(bool)
    false = saved["incumbent"][:,1,0] == 1
    stats = {"arms": {k:{"true_s9":int((v[:,4,0]==1).sum()),"false_s9":int((v[:,1,0]==1).sum()),
                         "kill_with_carry":int((v[:,3,0]==1).sum()),"n":n} for k,v in saved.items()},
             "false_among_gate_on": int((false & use[:,1,0]).sum()),
             "false_among_gate_off": int((false & ~use[:,1,0]).sum()),
             "gate_on_c0s9":int(use[:,1,0].sum())}
    return stats, saved | {"gate_active":use}


def digit_effects(case, arms):
    a = arms["native"]["digits"] == case["truth"]
    b = arms["incumbent"]["digits"] == case["truth"]
    return {k:{"n":int(keep.sum()),"native_correct":a[keep].sum(0).tolist(),"prior_correct":b[keep].sum(0).tolist(),
               "corrected":(~a[keep]&b[keep]).sum(0).tolist(),"corrupted":(a[keep]&~b[keep]).sum(0).tolist()}
            for k,keep in [(name,case["category"]==i) for i,name in enumerate(STRATA)]
            +[("carry",case["category"]>0)]}


def flatten(arms):
    return {f"{k}_{f}": value for k, outputs in arms.items() for f,value in outputs.items()}
