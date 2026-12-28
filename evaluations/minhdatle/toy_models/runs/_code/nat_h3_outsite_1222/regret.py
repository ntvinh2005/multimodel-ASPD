"""Regret of an initial set (design 2). For every model: the FVU of its state under the pattern of run A (computed
from A's initial set only), minus its FVU in the joint run B where the encoder read all ten models.
Two references are reported. `regret_raw` uses B as it is. `regret_like` first switches off, in B, the features that
write to this model alone (it holds at least 90% of the feature's decoder energy over the ten models): content that
only this model has cannot come from other models, so it is not a cost of the initial set."""
import argparse, json
import torch
import model as M, taskdef
import pipeline as P
import evaluate as EV

ap = argparse.ArgumentParser()
ap.add_argument("--pop", required=True)
ap.add_argument("--run", required=True, help="run with an initial set (state.pt)")
ap.add_argument("--joint", required=True, help="run whose initial set is all ten models")
ap.add_argument("--n-inputs", type=int, default=4096)
ap.add_argument("--out", default=None, help="optional output JSON path (defaults to <run>/regret.json)")
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
gen = torch.Generator(device=dev).manual_seed(999)
tk = taskdef.for_population(M.population(a.pop))
x = tk.tokens(tk.sample(a.n_inputs, "validation", gen, dev))


@torch.no_grad()
def load(path):
    st, world, enc, dec, _ = EV.load_state(a.pop, f"{path}/state.pt", dev)
    sites = world.sites
    gate_mode = st["args"].get("gate_mode", "shared")
    s0_set = set(st["S0"])
    rt = {n: {p: [] for p in sites} for n in world.models}      # reconstruction targets
    code_u = {p: [] for p in sites}
    code_m = {n: {p: [] for p in sites} for n in world.models if n in s0_set} if gate_mode != "shared" else None
    for i in range(0, a.n_inputs, 512):
        r, t, _, _ = world.states(x[i:i + 512])
        for p in sites:
            cu, cm = enc[p].code_by_model({n: r[n][p] for n in st["S0"]}, world.models)
            code_u[p].append(cu)
            if code_m is not None:
                for n in code_m:
                    code_m[n][p].append(cm[n])
            for n in world.models:
                rt[n][p].append(t[n][p])
    cu_cat = {p: torch.cat(v) for p, v in code_u.items()}
    if code_m is None:
        cm_cat = {n: {p: cu_cat[p] for p in sites} for n in world.models}
    else:
        cm_cat = {n: {p: (torch.cat(code_m[n][p]) if n in code_m else cu_cat[p]) for p in sites} for n in world.models}
    return st, world, dec, {n: {p: torch.cat(v) for p, v in d.items()} for n, d in rt.items()}, cm_cat


with torch.no_grad():
    stA, worldA, decA, rtA, cmA = load(a.run)
    stJ, worldJ, decJ, rtJ, cmJ = load(a.joint)
    if stJ["late"]:
        raise SystemExit("--joint must be a run whose initial set is all ten models")
    assert worldA.sites == worldJ.sites, f"site mismatch: {worldA.sites} vs {worldJ.sites}"
    sites = worldA.sites
    report = dict(S0=stA["S0"], late=stA["late"], sites=list(sites),
                  gate_mode=stA["args"].get("gate_mode", "shared"), cov=stA["cov"], models={})
    for p in sites:
        energy = torch.stack([cmJ[n][p].pow(2).sum(0) * decJ.W[f"{n}|{p}"].pow(2).sum(0) / worldJ.taps[n].L for n in worldJ.models])     # [10, C]
        share = energy / energy.sum(0, keepdim=True).clamp_min(1e-12)
        for k, n in enumerate(worldJ.models):
            single = share[k] >= 0.9
            c2 = cmJ[n][p].clone(); c2[:, single] = 0
            m = report["models"].setdefault(n, dict(late=n in stA["late"], group=worldJ.taps[n].group))
            d = worldJ.taps[n].site_d(p)
            m[p] = dict(fvu_run=round(P.fvu_layers(rtA[n][p], decA.out(n, p, cmA[n][p]), d).item(), 4),
                        fvu_joint=round(P.fvu_layers(rtJ[n][p], decJ.out(n, p, cmJ[n][p]), d).item(), 4),
                        fvu_joint_like=round(P.fvu_layers(rtJ[n][p], decJ.out(n, p, c2), d).item(), 4), single_model_features=int(single.sum()))
            m[p]["regret_raw"] = round(m[p]["fvu_run"] - m[p]["fvu_joint"], 4)
            m[p]["regret_like"] = round(m[p]["fvu_run"] - m[p]["fvu_joint_like"], 4)
for n, m in report["models"].items():
    print(f"model {n:2d} {m['group']:8s} {'late' if m['late'] else 'S0  '} " + "  ".join(
        f"{p}: run {m[p]['fvu_run']:.4f} joint {m[p]['fvu_joint']:.4f} (like-for-like {m[p]['fvu_joint_like']:.4f}, "
        f"{m[p]['single_model_features']} single-model features) regret {m[p]['regret_like']:+.4f}" for p in sites), flush=True)
json.dump(report, open(a.out or f"{a.run}/regret.json", "w"), indent=1)
