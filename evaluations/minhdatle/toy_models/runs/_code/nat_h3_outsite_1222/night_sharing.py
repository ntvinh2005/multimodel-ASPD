"""Convergence and divergence between models, read from one decomposition run (question D1 in RESULTS.md). CPU, seconds.

The on/off pattern is the same for every model, so what differs between models is how much each one's states and
matrices rely on a feature. From the saved evaluation (eval_<split>.pt) of a run whose initial set holds every model:
  write[n, i]   rise of model n's activation FVU when feature i alone is dropped (evaluate.py)
  kappa[n, i]   effect on model n's answers of removing feature i's components (only for the tested features)
1. Per feature, over how many models its write share is spread (effective number of models, exp of the entropy).
2. Model against model: rank correlation of their write profiles over the features that fire; pairs of one group
   against pairs of different groups; the grouping that average-linkage clustering gives.
3. The features one group relies on and the others do not (median write of the group at least `ratio` times the
   highest median of any other group), with their labels.

  python night_sharing.py --pop ../runs/nat_v1 --run ../runs/nat_v1/nat_joint_s0
"""
import argparse, json, itertools, torch
import model as M

ap = argparse.ArgumentParser()
ap.add_argument("--pop", required=True); ap.add_argument("--run", required=True)
ap.add_argument("--split", default="confirmation"); ap.add_argument("--min-fire", type=float, default=1e-3)
ap.add_argument("--ratio", type=float, default=5.0); ap.add_argument("--out", default=None)
a = ap.parse_args()
pop = M.population(a.pop)
models = sorted(pop)
group = {n: pop[n]["group"] for n in models}
ev = torch.load(f"{a.run}/eval_{a.split}.pt", map_location="cpu", weights_only=False)
sites = tuple(ev.get("sites", ("PRE", "MID")))


def spearman(x, y):
    if len(x) < 2:
        return 0.0
    rx, ry = x.argsort().argsort().float(), y.argsort().argsort().float()
    rx, ry = rx - rx.mean(), ry - ry.mean()
    return (rx @ ry / (rx.norm() * ry.norm()).clamp_min(1e-12)).item()


def linkage(S, names):                                        # average linkage on similarity; returns the merge order
    cl = [[i] for i in range(len(names))]
    out = []
    while len(cl) > 1:
        best = max(((sum(S[i][j] for i in A for j in B) / (len(A) * len(B)), x, y) for (x, A), (y, B) in itertools.combinations(enumerate(cl), 2)))
        s, x, y = best
        out.append((round(s, 3), [names[i] for i in cl[x]], [names[i] for i in cl[y]]))
        cl = [c for k, c in enumerate(cl) if k not in (x, y)] + [cl[x] + cl[y]]
    return out


rep = {}
for si, p in enumerate(sites):
    alive = ev["fire_rate"][p] > a.min_fire
    W = ev["write"][si][:, models].clamp_min(0)[alive]           # [features that fire, models]
    idx = alive.nonzero().squeeze(1)
    share = W / W.sum(0, keepdim=True).clamp_min(1e-12)        # each model's column sums to one: what the model relies on
    pm = share / share.sum(1, keepdim=True).clamp_min(1e-12)   # per feature: how its weight is spread over the models
    neff = torch.exp(-(pm * pm.clamp_min(1e-12).log()).sum(1))
    hist = {f"{lo}-{hi}": int(((neff >= lo) & (neff < hi)).sum()) for lo, hi in ((1, 1.5), (1.5, 3), (3, 5), (5, 8), (8, 10.01))}
    S = [[spearman(share[:, i], share[:, j]) for j in range(len(models))] for i in range(len(models))]
    same = [S[i][j] for i, j in itertools.combinations(range(len(models)), 2) if group[models[i]] == group[models[j]]]
    diff = [S[i][j] for i, j in itertools.combinations(range(len(models)), 2) if group[models[i]] != group[models[j]]]
    names = [f"{n}:{group[n]}" for n in models]
    groups = sorted(set(group.values()))
    med = {g: share[:, [k for k, n in enumerate(models) if group[n] == g]].median(1).values for g in groups}
    spec = {}
    for g in groups:
        other = torch.stack([med[h] for h in groups if h != g]).max(0).values if len(groups) > 1 else torch.zeros_like(med[g])
        hit = (med[g] > a.ratio * other) & (med[g] > 1e-3)
        feats = sorted(((med[g][k].item(), int(idx[k])) for k in hit.nonzero().squeeze(1).tolist()), reverse=True)
        lab = lambda i: ev["names"][int(ev["label_cell"][si][i])] if bool(ev["labelled"][si][i]) else None
        spec[g] = dict(count=len(feats), weight=round(float(med[g][hit].sum()), 4),
                       top=[dict(feature=i, median_share=round(s_, 4), label=lab(i)) for s_, i in feats[:8]])
    rep[p] = dict(features_that_fire=int(alive.sum()), effective_number_of_models=hist,
                  weight_by_effective_number={k: round(float(share.mean(1)[(neff >= lo) & (neff < hi)].sum()), 4) for k, (lo, hi) in zip(hist, ((1, 1.5), (1.5, 3), (3, 5), (5, 8), (8, 10.01)))},
                  profile_correlation=dict(same_group_mean=round(sum(same) / max(len(same), 1), 3), same_group_min=round(min(same), 3) if same else None,
                                           different_group_mean=round(sum(diff) / max(len(diff), 1), 3), different_group_max=round(max(diff), 3) if diff else None),
                  matrix={names[i]: [round(v, 2) for v in S[i]] for i in range(len(models))}, clustering=linkage(S, names), group_specific=spec)
    if "subgate_fire_rate_by_model" in ev and p in ev["subgate_fire_rate_by_model"]:
        fm = ev["subgate_fire_rate_by_model"][p][models].T[alive].clamp_min(0)
        pf = fm / fm.sum(1, keepdim=True).clamp_min(1e-12)
        neff_g = torch.exp(-(pf * pf.clamp_min(1e-12).log()).sum(1))
        g_hist = {f"{lo}-{hi}": int(((neff_g >= lo) & (neff_g < hi)).sum()) for lo, hi in ((1, 1.5), (1.5, 3), (3, 5), (5, 8), (8, 10.01))}
        n_on = (fm > a.min_fire).sum(1).float()
        rep[p]["subgate_sharing"] = dict(
            effective_number_of_models=g_hist,
            mean_models_firing=round(n_on.mean().item(), 2) if len(n_on) else 0.0,
        )
    print(f"\n{p}: {int(alive.sum())} features fire")
    print("  features by effective number of models:", hist)
    print("  share of the models' reconstruction they carry:", rep[p]["weight_by_effective_number"])
    if "subgate_sharing" in rep[p]:
        print("  subgate models firing (mean):", rep[p]["subgate_sharing"]["mean_models_firing"],
              "| by N_eff:", rep[p]["subgate_sharing"]["effective_number_of_models"])
    print("  write-profile correlation:", rep[p]["profile_correlation"])
    for n_, row in rep[p]["matrix"].items():
        print(f"    {n_:10s} " + " ".join(f"{v:5.2f}" for v in row))
    print("  clustering (similarity, merged):")
    for s_, A, B in rep[p]["clustering"]:
        print(f"    {s_:.3f}  {A} + {B}")
    for g, d in spec.items():
        print(f"  only {g}: {d['count']} features, {d['weight']:.3f} of its reconstruction; " + ", ".join(f"{t['feature']}({t['label']})" for t in d["top"][:6]))
if a.out:
    json.dump(dict(run=a.run, models={n: group[n] for n in models}, sites=rep), open(a.out, "w"), indent=1)
