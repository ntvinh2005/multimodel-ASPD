"""Which task variables are linearly readable where the decomposition looks? (CPU; hypothesis H7 in RESULTS.md.)

For every model of an addition population, at the answer positions of digits 2 to 5, a linear probe (multinomial
logistic, standardised inputs, fitted on even inputs and scored on odd) reads from each site (PRE l: attention input,
MID l: MLP input) and, for comparison, from the final residual after the last MLP (OUT, which is not a site):
  BA      the digit pair's sum mod 10            G_below  the pair below sums to 10 or more
  P_below the pair below sums to 9               carry    the true carry into this digit
  answer  the true answer digit
Accuracy is the mean over the four digits. `base` is the accuracy of always naming the most common class.

  python probe_addition.py --pop ../runs/nat_v1 --out ../runs/nat_v1/checks/probe_addition.json
"""
import argparse, json, os, torch
import pipeline as P, data

ap = argparse.ArgumentParser()
ap.add_argument("--pop", required=True); ap.add_argument("--n-inputs", type=int, default=4096)
ap.add_argument("--out", required=True); ap.add_argument("--threads", type=int, default=3)
a = ap.parse_args()
torch.set_num_threads(a.threads)
dev = torch.device("cpu")
world = P.World(a.pop, dev)
r, x = world.inputs(a.n_inputs, "confirmation", torch.Generator(device=dev).manual_seed(4242))
v = data.variables(r["D"], r["E"])
Y = data.labels(r["D"], r["E"], "sum")
KS = [2, 3, 4, 5]
pos = torch.tensor([data.qpos(k) for k in KS])
tg = dict(BA=(torch.stack([v["BA"][:, k - 1] for k in KS], 1), 10), G_below=(torch.stack([v["G"][:, k - 2] for k in KS], 1), 2),
          P_below=(torch.stack([v["P"][:, k - 2] for k in KS], 1), 2), carry=(torch.stack([v["c"][:, k] for k in KS], 1), 2),
          answer=(torch.stack([Y[:, k] for k in KS], 1), 10))
B = a.n_inputs
tr = torch.arange(B) % 2 == 0
base = {k: round(sum(y[~tr, i].bincount(minlength=c).max().item() for i in range(len(KS))) / (len(KS) * int((~tr).sum())), 3) for k, (y, c) in tg.items()}


def probe(X, y, ncls):                                        # X [H, B, d], y [B, H] -> held-out accuracy, mean over H
    H = X.shape[0]
    mu, sd = X[:, tr].mean(1, keepdim=True), X[:, tr].std(1, keepdim=True).clamp_min(1e-6)
    X = (X - mu) / sd
    W = torch.zeros(H, X.shape[2], ncls, requires_grad=True); b = torch.zeros(H, 1, ncls, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], max_iter=200, history_size=20, line_search_fn="strong_wolfe")
    Xt, yt = X[:, tr], y[tr].T

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy((Xt @ W + b).reshape(-1, ncls), yt.reshape(-1)) * H + 1e-3 * W.pow(2).sum()
        loss.backward(); return loss
    opt.step(closure)
    with torch.no_grad():
        return ((X[:, ~tr] @ W + b).argmax(-1) == y[~tr].T).float().mean().item()


res = {}
print("base rates", json.dumps(base), flush=True)
for n in world.models:
    tap = world.taps[n]
    logits, _, xy = tap.run(x, want_xy=True)
    own = (logits[:, pos].argmax(-1) == tg["answer"][0]).float().mean().item()
    sites = {}
    for l in range(tap.L):
        for p in ("PRE", "MID"):
            sites[f"{p}{l + 1}"] = tap.store[("h", l, p)][:, pos].float()
    out = tap.store[("h", tap.L - 1, "MID")].float() + xy[(tap.L - 1, "down_proj")][1].view(B, world.task.T, -1).float()
    sites["OUT"] = out[:, pos]
    row = {"model's true-sum accuracy": round(own, 3)}
    for s, h in sites.items():
        hh = h.transpose(0, 1).contiguous()
        row[s] = {k: round(probe(hh, y, c), 3) for k, (y, c) in tg.items()}
    res[n] = dict(group=tap.group, layers=tap.L, probe=row)
    print(f"model {n:2d} {tap.group} layers {tap.L} own {own:.3f}", flush=True)
    for s in sites:
        print(f"   {s:5s} " + "  ".join(f"{k} {row[s][k]:.2f}" for k in tg), flush=True)
os.makedirs(os.path.dirname(a.out), exist_ok=True)
json.dump(dict(n_inputs=a.n_inputs, digits=KS, base=base, models=res), open(a.out, "w"), indent=1)
