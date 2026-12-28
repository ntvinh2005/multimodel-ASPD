"""Stage 0 for the lookup population: qualify the models of one folder (rule R0-L) before any decomposition.

Behaviour: accuracy of each of the twelve answers on confirmation inputs, and the share of inputs with all
twelve right.
Native causal test, per hop k: pairs of inputs that differ by exchanging two symbols of the ring
(lookup.swap_pairs), so that hops 1..k-1 are equal and hop k differs.
    follow  = share of pairs in which the model's answer at hop k is right on both inputs
    changed = share of pairs in which its answer at hop k differs between the two inputs (description only)
No dictionary is involved.

Rule R0-L, fixed before the population was trained:
    every model       accuracy at hop 1 at least 0.99
    role "solver"     accuracy at least 0.99 and follow at least 0.90 at every hop
    role "measured"   nothing further; its row of the planted table is what this script measures
Planted table, per model and hop (lookup.planted): 1 if follow >= 0.90, 0 if follow <= 0.02, otherwise not scored.
"""
import argparse, json
import torch
import lookup as L, model as M

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--n-eval", type=int, default=200000)
ap.add_argument("--n-pairs", type=int, default=20000)
ap.add_argument("--models", default=None, help="comma-separated subset (a check); the report then needs --out")
ap.add_argument("--out", default=None, help="report path; default <run>/stage0_report.json")
a = ap.parse_args()
assert not (a.models and not a.out), "a subset must not be written as the folder's report: give --out"
dev = "cuda" if torch.cuda.is_available() else "cpu"
gen = torch.Generator(device=dev).manual_seed(434343)
r = L.TASK.sample(a.n_eval, "confirmation", gen, dev)
x, y = L.TASK.tokens(r), L.TASK.targets(r)
pairs = {}
for k in range(1, L.HOPS + 1):
    r1, r2, _ = L.swap_pairs(a.n_pairs, k, gen, dev)
    pairs[k] = (L.TASK.tokens(r1), L.TASK.targets(r1)[:, k - 1], L.TASK.tokens(r2), L.TASK.targets(r2)[:, k - 1])


@torch.no_grad()
def predict(net, x):
    return torch.cat([net(input_ids=x[i:i + 8192]).logits[:, L.QUERY].argmax(-1) for i in range(0, len(x), 8192)])


pop = M.population(a.run)
todo = [int(n) for n in a.models.split(",")] if a.models else sorted(pop)
report = {}
for n in todo:
    spec = pop[n]
    net = M.load(n, a.run, dev)
    hit = (predict(net, x) == y).float()
    acc = [round(v, 4) for v in hit.mean(0).tolist()]
    follow, changed = [], []
    for k in range(1, L.HOPS + 1):
        x1, y1, x2, y2 = pairs[k]
        p1, p2 = predict(net, x1)[:, k - 1], predict(net, x2)[:, k - 1]
        follow.append(round(((p1 == y1) & (p2 == y2)).float().mean().item(), 4))
        changed.append(round((p1 != p2).float().mean().item(), 4))
    planted = L.planted(follow)
    hop1_ok = acc[0] >= 0.99
    solver_ok = min(acc) >= 0.99 and min(follow) >= L.ONE
    ok = bool(hop1_ok and (solver_ok or spec["role"] != "solver"))
    hops = [planted[f"hop{k}"] for k in range(1, L.HOPS + 1)]
    report[n] = dict(group=spec["group"], layers=spec["layers"], role=spec["role"], arch=M.arch(spec), seed=spec["seed"],
                     acc_by_hop=acc, all_right=round(hit.min(1).values.mean().item(), 4),
                     follow_by_hop=follow, changed_by_hop=changed, planted=planted,
                     planted_ones=hops.count(1), planted_zeros=hops.count(0), not_scored=hops.count(None),
                     hop1_ok=bool(hop1_ok), solver_ok=bool(solver_ok), R0=ok)
    print(f"model {n:2d} {spec['group']} {spec['role']:8s} all right {report[n]['all_right']:.4f}  "
          f"accuracy by hop: " + " ".join(f"{v:.3f}" for v in acc) + "\n"
          f"{'':27s} follows the exchange: " + " ".join(f"{v:.3f}" for v in follow) + "\n"
          f"{'':27s} planted row: " + " ".join("-" if h is None else str(h) for h in hops)
          + f"   R0 {'PASS' if ok else 'FAIL'}", flush=True)
report["all_pass"] = all(v["R0"] for v in report.values())
report["args"] = vars(a)
json.dump(report, open(a.out or f"{a.run}/stage0_report.json", "w"), indent=1)
print("ALL PASS" if report["all_pass"] else "R0 NOT MET", flush=True)
