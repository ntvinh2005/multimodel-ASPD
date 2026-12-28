"""CPU check: can a linear probe read the answer of hop k from a model's own state at the answer position of hop k?
For every model and every site the decomposition sees (PRE l: attention input of layer l, MID l: MLP input of layer l)
a multinomial logistic probe is fitted on half of the inputs and scored on the other half. The model's own accuracy
per hop is the reference: what its last layer's output carries. If the probes are at guessing level where the model
is right, no dictionary feature for that hop can exist at these sites, whatever the dictionary."""
import argparse, json, torch
import pipeline as P, lookup as L

ap = argparse.ArgumentParser()
ap.add_argument("--pop", required=True); ap.add_argument("--n-inputs", type=int, default=4096)
ap.add_argument("--out", required=True); ap.add_argument("--threads", type=int, default=3)
a = ap.parse_args()
torch.set_num_threads(a.threads)
dev = torch.device("cpu")
world = P.World(a.pop, dev)
gen = torch.Generator(device=dev).manual_seed(4242)
r, x = world.inputs(a.n_inputs, "confirmation", gen)
tgt = world.task.own(r, None)                                 # [B, T] or [B, HOPS]
pos = torch.arange(L.QUERY.start, L.QUERY.stop)
y = (tgt[:, pos] if tgt.shape[1] == L.T else tgt) - L.TASK.SYM   # [B, HOPS], 0..15
assert y.min() >= 0 and y.max() < L.NSYM, (y.min(), y.max())
B, H = y.shape; tr = torch.arange(B) % 2 == 0


def probe(X):                                                 # X [H, B, d] -> held-out accuracy per hop [H]
    mu, sd = X[:, tr].mean(1, keepdim=True), X[:, tr].std(1, keepdim=True).clamp_min(1e-6)
    X = (X - mu) / sd
    W = torch.zeros(H, X.shape[2], L.NSYM, requires_grad=True); b = torch.zeros(H, 1, L.NSYM, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], max_iter=200, history_size=20, line_search_fn="strong_wolfe")
    Xt, yt = X[:, tr], y[tr].T

    def closure():
        opt.zero_grad()
        lg = Xt @ W + b
        loss = torch.nn.functional.cross_entropy(lg.reshape(-1, L.NSYM), yt.reshape(-1)) * H + 1e-3 * W.pow(2).sum()
        loss.backward(); return loss
    opt.step(closure)
    with torch.no_grad():
        return ((X[:, ~tr] @ W + b).argmax(-1) == y[~tr].T).float().mean(1)


res = {}
for n in world.models:
    tap = world.taps[n]
    logits, _, _ = tap.run(x)
    own = (logits[:, pos][..., L.TASK.SYM:L.TASK.SYM + L.NSYM].argmax(-1) == y).float().mean(0)
    row = {"model": [round(v, 3) for v in own.tolist()]}
    for l in range(tap.L):
        for p in ("PRE", "MID"):
            h = tap.store[("h", l, p)][:, pos].float().transpose(0, 1).contiguous()     # [H, B, d]
            row[f"{p}{l + 1}"] = [round(v, 3) for v in probe(h).tolist()]
    res[n] = dict(group=tap.group, layers=tap.L, acc=row)
    print(f"model {n:2d} {tap.group} layers {tap.L}", flush=True)
    for k_, v in row.items():
        print(f"   {k_:6s} hop1 {v[0]:.2f}  hop2 {v[1]:.2f}  hop3 {v[2]:.2f}  hop4 {v[3]:.2f}  hops5-12 mean {sum(v[4:]) / 8:.2f}  | " + " ".join(f"{u:.2f}" for u in v), flush=True)
json.dump(dict(n_inputs=a.n_inputs, guessing=1 / L.NSYM, models=res), open(a.out, "w"), indent=1)
