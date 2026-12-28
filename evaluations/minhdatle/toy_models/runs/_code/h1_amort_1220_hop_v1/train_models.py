"""Stage 0a: train one toy model. Fresh inputs every step, drawn from the discovery split only."""
import argparse, json, math, time
import torch
import torch.nn.functional as F
import data, model as M

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--steps", type=int, default=30000)
ap.add_argument("--bs", type=int, default=1024)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--wd", type=float, default=0.01)
ap.add_argument("--warmup", type=int, default=1000)
ap.add_argument("--eval-every", type=int, default=2000)
a = ap.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
spec = M.population(a.out)[a.n]                              # written by `python model.py write <name> <dir>`
group, layers, rule, seed = spec["group"], spec["layers"], spec["rule"], spec["seed"]
net = M.build_spec(spec).to(dev)
gen = torch.Generator(device=dev).manual_seed(seed)
vgen = torch.Generator(device=dev).manual_seed(9000 + a.n)
Dv, Ev = data.sample(20000, "validation", vgen, dev)
xv, vv = data.tokens(Dv, Ev), data.variables(Dv, Ev)
yv = data.labels(Dv, Ev, rule)
opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd, betas=(0.9, 0.98))
sched = lambda s: min(1.0, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps)))
log, t0 = [], time.time()


@torch.no_grad()
def evaluate():
    net.eval()
    pred = torch.cat([net(input_ids=xv[i:i + 4096]).logits[:, data.QUERY].argmax(-1) for i in range(0, len(xv), 4096)])
    hit = (pred == data.by_position(yv)).float()                  # [n, 6], k = 6..1
    lam = data.by_position(vv["lam"])
    out = {"all": hit.mean().item()}
    for l in range(5):
        m = lam == l
        out[f"lam{l}"] = hit[m].mean().item() if m.any() else float("nan")
    net.train()
    return out


for step in range(a.steps):
    for g in opt.param_groups:
        g["lr"] = a.lr * sched(step)
    D, E = data.sample(a.bs, "discovery", gen, dev)
    logits = net(input_ids=data.tokens(D, E)).logits[:, data.QUERY]
    loss = F.cross_entropy(logits.reshape(-1, data.VOCAB), data.by_position(data.labels(D, E, rule)).reshape(-1))
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()
    if (step + 1) % a.eval_every == 0 or step + 1 == a.steps:
        row = dict(step=step + 1, loss=loss.item(), sec=round(time.time() - t0, 1), **evaluate())
        log.append(row)
        print(json.dumps(dict(n=a.n, group=group, **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})), flush=True)

torch.save(net.state_dict(), f"{a.out}/model_{a.n:02d}.pt")
json.dump(dict(n=a.n, group=group, layers=layers, rule=rule, seed=seed, spec=spec, arch=M.arch(spec), args=vars(a), log=log), open(f"{a.out}/train_{a.n:02d}.json", "w"), indent=1)
