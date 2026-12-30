"""The archived nat_v1 optimizer with a dense discovery checkpoint schedule."""
from __future__ import annotations

import json
import math

import numpy as np
import torch
from torch.nn import functional as F

from experiments.toy_amplify_v1.cases import STRATA
from experiments.toy_amplify_v1.run import predict
from experiments.toy_m4_circuit_v1.common import write

SEEDS = (3001, 3002, 3003)
MAX_STEPS = 40000
BATCH = 1024


def operand_keys(d, e):
    place = 10 ** torch.arange(5, device=d.device)
    a, b = (d * place).sum(dim=-1), (e * place).sum(dim=-1)
    return torch.minimum(a, b) * 100000 + torch.maximum(a, b)


def checkpoints(step):
    return step <= 2000 and step % 25 == 0 or step > 2000 and step % 250 == 0


def pick_weak(rows, before, *, fallback):
    early = [r for r in rows if r["step"] < before]
    preferred = [r for r in early if r["no_carry"] >= .95 and .30 <= r["carry"] <= .85]
    if preferred:
        return preferred[0], "preferred"
    if not fallback:
        return None, "pending"
    # Retain a basic-addition checkpoint with real carry headroom if the window was missed.
    admissible = [r for r in early if r["no_carry"] >= .90 and r["carry"] < .95
                  and r["no_carry"] - r["carry"] >= .10]
    if not admissible:
        return None, "weak_window_not_observed"
    return min(admissible, key=lambda r: (r["no_carry"] < .95, abs(r["carry"] - .575), r["step"])), "fallback"


def strong_enough(row):
    return row["no_carry"] >= .95 and row["carry"] >= .99 and all(row[s] >= .95 for s in STRATA[-4:])


@torch.no_grad()
def checkpoint_scores(net, monitor, device):
    was_training = net.training
    net.eval()
    pred = np.concatenate([predict(net(input_ids=x.to(device), use_cache=False).logits)
                           for x in monitor["tokens"].split(256)])
    net.train(was_training)
    exact = (pred == monitor["truth"]).all(1)
    category = monitor["category"]
    return {**{name: float(exact[category == i].mean()) for i, name in enumerate(STRATA)},
            "carry": float(exact[category != 0].mean())}


def train_one(model, data, spec, monitor, reserved, destination, device):
    destination.mkdir()
    net = model.build_spec(spec).to(device).train()
    gen = torch.Generator(device=device).manual_seed(spec["seed"])
    optimizer = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.01, betas=(.9, .98))
    curve, selection = [], {"status": "TRAINING", "seed": spec["seed"], "spec": spec}
    keys = reserved.to(device).unique()
    for step in range(1, MAX_STEPS + 1):
        index = step - 1
        optimizer.param_groups[0]["lr"] = .001 * min(1., step / 1000) * .5 * (
            1 + math.cos(math.pi * index / MAX_STEPS))
        # Preserve the archived stream when a draw needs no removals.
        d, e = data.sample(BATCH, "discovery", gen, device)
        if keys.numel():
            keep = ~in_reserved(d, e, keys)
            while not bool(keep.all()):
                missed = int((~keep).sum().item())
                d[~keep], e[~keep] = data.sample(missed, "discovery", gen, device)
                keep = ~in_reserved(d, e, keys)
        logits = net(input_ids=data.tokens(d, e), use_cache=False).logits[:, data.QUERY]
        labels = data.by_position(data.labels(d, e, "sum"))
        loss = F.cross_entropy(logits.reshape(-1, data.VOCAB), labels.reshape(-1))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        optimizer.step()
        if not checkpoints(step):
            continue
        row = dict(step=step, loss=float(loss.detach()), **checkpoint_scores(net, monitor, device))
        curve.append(row)
        path = destination / f"step-{step:06d}.pt"
        torch.save({"step": step, "spec": spec, "model": net.state_dict(),
                    "optimizer": optimizer.state_dict(), "sampling_rng": gen.get_state()}, path.with_suffix(".partial"))
        path.with_suffix(".partial").replace(path)
        write(destination / "learning.json", curve)
        print(json.dumps({"seed": spec["seed"], **row}), flush=True)
        if strong_enough(row):
            weak, reason = pick_weak(curve, step, fallback=True)
            selection.update(status="PAIRED" if weak else "WEAK_WINDOW_MISSED",
                             weak=weak, strong=row, weak_rule=reason)
            break
    else:
        selection.update(status="STRONG_TARGET_MISSED", weak=pick_weak(curve, MAX_STEPS + 1, fallback=True)[0],
                         strong=None)
    write(destination / "selection.json", selection)
    return selection


def in_reserved(d, e, sorted_keys):
    keys = operand_keys(d, e)
    positions = torch.searchsorted(sorted_keys, keys).clamp_max(len(sorted_keys) - 1)
    return sorted_keys[positions] == keys
