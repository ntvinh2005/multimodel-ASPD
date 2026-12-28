"""Regret of an initial set (Section 4.7): for every model added late in run A, the dictionary FVU it gets from
the frozen shared dictionary, minus its FVU in the all-ten joint run B with the features that only it uses
switched off (a feature is single-model for u when u holds at least 90% of its firing mass)."""
# DESIGN 1 (per-model gate through linear adapters). Kept only to reproduce run 1; the current design is ../pipeline.py.
import os, sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # data.py and model.py live one level up

import argparse, json
import torch
import data
import pipeline as P
import evaluate as EV

ap = argparse.ArgumentParser()
ap.add_argument("--pop", required=True)
ap.add_argument("--run", required=True, help="run with an initial set (state.pt)")
ap.add_argument("--joint", required=True, help="run with all ten models trained jointly")
ap.add_argument("--n-inputs", type=int, default=4096)
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
gen = torch.Generator(device=dev).manual_seed(999)
D, E = data.sample(a.n_inputs, "validation", gen, dev)
x = data.tokens(D, E)


@torch.no_grad()
def codes(path):
    st, world, bus, gates, priv, comps = EV.load_state(a.pop, f"{path}/state.pt", dev)
    out = {}
    for n in world.models:
        _, res, _ = world.taps[n].run(x)
        for p in P.SITES:
            rt = (res[p] - world.norm[(n, p)][0]) / world.norm[(n, p)][1]
            out[(n, p)] = (rt, P.shared_code(bus, gates, n, p, rt), lambda c, n=n, p=p, bus=bus, gates=gates: bus.out(n, p, gates[p].dec(c)))
    return st, out


with torch.no_grad():
    stA, A = codes(a.run)
    stJ, J = codes(a.joint)
    C = stJ["args"]["C"]
    report = dict(S0=stA["S0"], late=stA["late"], cov=stA["cov"], models={})
    for p in P.SITES:
        rate = torch.stack([(J[(n, p)][1] > 0).float().mean(0) for n in range(1, 11)])          # [10, C]
        share = rate / rate.sum(0, keepdim=True).clamp_min(1e-12)
        for n in range(1, 11):
            rtJ, cJ, decJ = J[(n, p)]
            single = share[n - 1] >= 0.9
            c2 = cJ.clone(); c2[:, single] = 0
            rtA, cA, decA = A[(n, p)]
            m = report["models"].setdefault(n, {})
            m[p] = dict(frozen_fvu=round(P.fvu(rtA, decA(cA)).item(), 4), joint_fvu=round(P.fvu(rtJ, decJ(cJ)).item(), 4),
                        joint_shared_fvu=round(P.fvu(rtJ, decJ(c2)).item(), 4), n_single=int(single.sum()))
            m[p]["regret"] = round(m[p]["frozen_fvu"] - m[p]["joint_shared_fvu"], 4)
            m["late"] = n in stA["late"]
for n, m in report["models"].items():
    print(f"model {n:2d} {'late' if m['late'] else 'S0  '} " + "  ".join(
        f"{p}: frozen {m[p]['frozen_fvu']:.4f} joint {m[p]['joint_fvu']:.4f} joint-shared {m[p]['joint_shared_fvu']:.4f} "
        f"(single-model features {m[p]['n_single']}) regret {m[p]['regret']:+.4f}" for p in P.SITES), flush=True)
json.dump(report, open(f"{a.run}/regret.json", "w"), indent=1)
