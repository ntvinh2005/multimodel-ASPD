"""Stage 0b: qualify the toy models of one folder (rule R0) before any decomposition.

Behavioural fingerprint: accuracy of each answer digit by (lambda, carry) class on confirmation inputs,
under the model's own labels and under the true sum.
Native causal fingerprint: probability that the answer at digit k changes when the deciding digit pair
at lookahead r is switched between 'generate' and 'kill' (true carry into k flips). No dictionary involved.
"""
import argparse, json
import torch
import data, model as M

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--n-eval", type=int, default=400000)
ap.add_argument("--n-pairs", type=int, default=20000)
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
gen = torch.Generator(device=dev).manual_seed(424242)
D, E = data.sample(a.n_eval, "confirmation", gen, dev)
x, v = data.tokens(D, E), data.variables(D, E)
lam, c = data.by_position(v["lam"]), data.by_position(v["c"])
pairs = {}
for r in range(5):
    for k in range(r + 2, 7):
        Dp, E1, E2 = data.lookahead_pairs(a.n_pairs, k, r, gen, dev)
        pairs[(r, k)] = (data.tokens(Dp, E1), data.tokens(Dp, E2))


@torch.no_grad()
def predict(net, x):
    return torch.cat([net(input_ids=x[i:i + 8192]).logits[:, data.QUERY].argmax(-1) for i in range(0, len(x), 8192)])


# planted requirement, by label rule: sensitivity expected at lookahead r (1 = must use, 0 = must not, None = measured)
EXPECT = {"sum": [1, 1, 1, 1, 1], "onestep": [1, 0, 0, 0, 0], "nocarry": [0, 0, 0, 0, 0]}
MEASURED = [1, None, None, None, None]                    # pop_v1's one-layer group: the cascade is measured, not required
report = {}
for n, spec in M.population(a.run).items():
    group, layers, rule, measured = spec["group"], spec["layers"], spec["rule"], spec.get("measured", False)
    net = M.load(n, a.run, dev)
    pred = predict(net, x)
    own = (pred == data.by_position(data.labels(D, E, rule))).float()
    true = (pred == data.by_position(data.labels(D, E, "sum"))).float()
    beh = {}
    for l in range(5):
        for cc in (0, 1):
            m = (lam == l) & (c == cc)
            if m.sum() >= 200:
                beh[f"lam{l}_c{cc}"] = dict(n=int(m.sum()), own=round(own[m].mean().item(), 4), true=round(true[m].mean().item(), 4))
    sens = []
    for r in range(5):
        ch = []
        for k in range(r + 2, 7):
            x1, x2 = pairs[(r, k)]
            col = 6 - k                                           # column of digit k among query positions
            ch.append((predict(net, x1)[:, col] != predict(net, x2)[:, col]).float().mean().item())
        sens.append(round(sum(ch) / len(ch), 4))
    own_min = min(b["own"] for b in beh.values())
    lam0 = min(b["own"] for kk, b in beh.items() if kk.startswith("lam0"))
    fp_ok = all(e is None or (s > 0.9 if e == 1 else s < 0.1) for e, s in zip(MEASURED if measured else EXPECT[rule], sens))
    beh_ok = (lam0 >= 0.99) if measured else (own_min >= 0.99)
    true_by_lam = [min(b["true"] for kk, b in beh.items() if kk.startswith(f"lam{l}")) for l in range(5) if any(kk.startswith(f"lam{l}") for kk in beh)]
    report[n] = dict(group=group, layers=layers, rule=rule, arch=M.arch(spec), own_min=own_min, own_lam0=lam0,
                     true_sum_by_chain=true_by_lam, sensitivity_by_lookahead=sens,
                     behaviour_ok=beh_ok, fingerprint_ok=fp_ok, R0=bool(beh_ok and fp_ok), behaviour=beh)
    print(f"model {n:2d} {group:14s} {M.arch(spec):26s} own-label min acc {own_min:.4f} (lam0 {lam0:.4f})  "
          f"true-sum acc by lam: " + " ".join(f"{min(b['true'] for kk, b in beh.items() if kk.startswith(f'lam{l}')):.3f}" for l in range(5) if any(kk.startswith(f'lam{l}') for kk in beh))
          + f"  sensitivity r=0..4: {sens}  R0 {'PASS' if beh_ok and fp_ok else 'FAIL'}", flush=True)
report["all_pass"] = all(v["R0"] for v in report.values())
json.dump(report, open(f"{a.run}/stage0_report.json", "w"), indent=1)
print("ALL PASS" if report["all_pass"] else "R0 NOT MET", flush=True)
