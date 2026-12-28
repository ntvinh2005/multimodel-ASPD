"""Continue the component phase of a finished design-2 run. Two named arms, for hypotheses H1b and H1d of RESULTS.md:

  --answer-weight 0     the same loss as the pipeline for more steps (are the components under-trained?)
  --answer-weight w>0   the same loss plus, for each model's last MLP output matrix, w times the cross-entropy between
                        the model's own answer and the logits obtained with that one matrix replaced. THIS IS A
                        DEPARTURE FROM THE v3.1 LOSS, run as an arm to test a hypothesis, not a change to the design.
                        w is relative to that matrix's own FVU term.

The encoder, the decoders and the frozen threshold are not touched: the on/off pattern is the source run's.
Writes <out>/state.pt in the pipeline's format, so evaluate.py reads it.

  python continue_comps.py --pop ../runs/pop_v1 --run ../runs/pop_v1/sched_staged_s0 --out ../runs/pop_v1/cont_s0_same16k --steps 16000
"""
import argparse, json, os, time, torch
import torch.nn.functional as F
import pipeline as P
from evaluate import load_state, SITES

ap = argparse.ArgumentParser()
ap.add_argument("--pop", required=True); ap.add_argument("--run", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--steps", type=int, default=8000); ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--B", type=int, default=512); ap.add_argument("--answer-weight", type=float, default=0.0)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs(a.out, exist_ok=True)
torch.manual_seed(5000 + a.seed)
gen = torch.Generator(device=dev).manual_seed(6000 + a.seed)
st, world, enc, dec, comps = load_state(a.pop, f"{a.run}/state.pt", dev)
assert st["args"].get("anchors", "all") == "all"
S0, models = st["S0"], world.models
tk = world.task
T, Q = tk.T, tk.QUERY
comps.requires_grad_(True)
opt = torch.optim.Adam(comps.params(models), lr=a.lr)
n_mid = sum(1 for n in models for j in world.taps[n].mats if P.SITE_OF[j[1]] == "MID")
isq = ((torch.arange(T, device=dev).repeat(a.B) >= Q.start) & (torch.arange(T, device=dev).repeat(a.B) < Q.stop))
logf = open(f"{a.out}/train_log.jsonl", "w")
t0 = time.time()
for step in range(a.steps):
    for g in opt.param_groups:
        g["lr"] = a.lr * P.cosine(step, a.steps)
    _, x = world.inputs(a.B, "discovery", gen)
    rt, _, lg, xy = world.states(x, models, want_xy=True)
    gb = {p: (c > 0).float() for p, c in P.pattern(enc, rt, S0).items()}
    li = P.internal_loss(world, comps, xy, gb, models)
    loss = 0.5 * sum(li.values())
    ce = torch.zeros((), device=dev)
    if a.answer_weight > 0:
        for n in models:
            tap = world.taps[n]
            j = (tap.L - 1, "down_proj")
            h = tap.store[("h", tap.L - 1, "MID")].flatten(0, 1).float()[isq]          # the residual the last write adds to
            yh = comps.yhat(n, j, xy[n][j][0].float()[isq], gb["MID"][isq])
            ce = ce + F.cross_entropy(tap.net.lm_head(tap.net.model.norm(h + yh)).float(), lg[n].flatten(0, 1)[isq].argmax(-1))
        loss = loss + a.answer_weight * 0.5 / n_mid * ce
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    if step % 500 == 0 or step == a.steps - 1:
        row = dict(phase="continue", step=step, int_fvu={p: round(float(v), 4) for p, v in li.items()},
                   answer_ce_mean=round(float(ce) / len(models), 4), sec=round(time.time() - t0, 1))
        logf.write(json.dumps(row) + "\n"); logf.flush(); print(json.dumps(row), flush=True)
st["comps"] = {k: v.detach().cpu() for k, v in comps.state_dict().items()}
st["continued"] = dict(source=a.run, steps=a.steps, lr=a.lr, answer_weight=a.answer_weight, seed=a.seed)
torch.save(st, f"{a.out}/state.pt")
print(json.dumps(dict(phase="done", sec=round(time.time() - t0, 1))), flush=True)
