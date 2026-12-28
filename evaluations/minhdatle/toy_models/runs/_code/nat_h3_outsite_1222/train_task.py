"""Train one toy model on one task of tasks.py and report its accuracy per answer position and per class.
Fresh discovery inputs every step; accuracy on fixed validation inputs.

Two ways to say which model:
  survey      --task T --arch d128-L2-H4-ff512-silu --seed S --out DIR      -> DIR/<task>_<arch>_s<seed>.json (.pt)
  population  --pop DIR --n N     member N of DIR/population.json (task, shape, seed and steps come from its spec)
                                  -> DIR/model_NN.pt, DIR/train_NN.json
The two are the same recipe: a survey run with seed S equals a population member with spec seed 5000 + S.
"""
import argparse, json, math, os, re, time
import torch
import torch.nn.functional as F
import tasks, model as M

ap = argparse.ArgumentParser()
ap.add_argument("--task", choices=sorted(tasks.TASKS))
ap.add_argument("--arch", help="e.g. d128-L2-H4-ff512-silu")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out")
ap.add_argument("--pop", help="population folder; with --n")
ap.add_argument("--n", type=int)
ap.add_argument("--steps", type=int, default=None, help="default: 40000 (survey) or the spec's steps (population)")
ap.add_argument("--bs", type=int, default=1024)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--wd", type=float, default=0.01)
ap.add_argument("--warmup", type=int, default=1000)
ap.add_argument("--eval-every", type=int, default=2000)
ap.add_argument("--n-val", type=int, default=20000)
ap.add_argument("--save-model", action="store_true")
a = ap.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
if a.pop:
    spec = M.population(a.pop)[a.n]
    a.task, a.arch, a.out, a.steps = spec["task"], M.arch(spec), a.pop, a.steps or spec["steps"]
    task = tasks.TASKS[a.task]()
    assert spec["vocab"] == task.vocab and spec["max_pos"] >= task.T
    net = M.build_spec(spec).to(dev)
    name, seed, vseed = f"model_{a.n:02d}", spec["seed"], 99000 + a.n
else:
    spec, a.steps = None, a.steps or 40000
    m = re.fullmatch(r"d(\d+)-L(\d+)-H(\d+)-ff(\d+)-(\w+)", a.arch)
    d, layers, heads, d_ff, act = int(m[1]), int(m[2]), int(m[3]), int(m[4]), m[5]
    task = tasks.TASKS[a.task]()
    net = M.build(layers, 5000 + a.seed, heads=heads, d_ff=d_ff, d=d, act=act, vocab=task.vocab, max_pos=max(64, task.T)).to(dev)
    name, seed, vseed = f"{a.task}_{a.arch}_s{a.seed}", 5000 + a.seed, 99000 + a.seed
os.makedirs(a.out, exist_ok=True)
gen = torch.Generator(device=dev).manual_seed(seed)
vgen = torch.Generator(device=dev).manual_seed(vseed)
rv = task.sample(a.n_val, "validation", vgen, dev)
xv, yv = task.tokens(rv), task.targets(rv)
cnames, cv = task.classes(rv)
opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd, betas=(0.9, 0.98))
sched = lambda s: min(1.0, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps)))
log, t0 = [], time.time()


@torch.no_grad()
def evaluate():
    net.eval()
    pred = torch.cat([net(input_ids=xv[i:i + 4096]).logits[:, task.query].argmax(-1) for i in range(0, len(xv), 4096)])
    hit = (pred == yv).float()
    net.train()
    return dict(all=hit.mean().item(), exact=hit.min(1).values.mean().item(),
                by_position=[round(v, 4) for v in hit.mean(0).tolist()],
                by_class={c: (round(hit[cv == i].mean().item(), 4) if (cv == i).any() else None) for i, c in enumerate(cnames)})


for step in range(a.steps):
    for g in opt.param_groups:
        g["lr"] = a.lr * sched(step)
    r = task.sample(a.bs, "discovery", gen, dev)
    logits = net(input_ids=task.tokens(r)).logits[:, task.query]
    loss = F.cross_entropy(logits.reshape(-1, task.vocab), task.targets(r).reshape(-1))
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()
    if (step + 1) % a.eval_every == 0 or step + 1 == a.steps:
        row = dict(step=step + 1, loss=round(loss.item(), 4), sec=round(time.time() - t0, 1), **evaluate())
        log.append(row)
        print(json.dumps(dict(name=name, **row)), flush=True)

if a.save_model or a.pop:
    torch.save(net.state_dict(), f"{a.out}/{name}.pt")
json.dump(dict(name=name, task=a.task, arch=a.arch, seed=a.seed, params=sum(p.numel() for p in net.parameters()),
               classes=cnames, args=vars(a), log=log, **(dict(n=a.n, spec=spec) if a.pop else {})),
          open(f"{a.out}/{'train_%02d' % a.n if a.pop else name}.json", "w"), indent=1)
