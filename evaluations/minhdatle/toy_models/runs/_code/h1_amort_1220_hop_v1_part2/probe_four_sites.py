"""CPU linear probe across all 4 physical sites (PRE, ATTN_OUT, MLP_IN, MLP_POST) plus final residual OUT.

Self-contained on top of model.py, data.py, lookup.py, and taskdef.py (independent of pipeline.py).
Automatically detects the population's task from population.json:
  - hop12 (e.g. runs/hop_v1): probes hops 1..12 at their answer positions (even inputs train, odd inputs score).
  - add5  (e.g. runs/nat_v1): probes BA, G_below, P_below, carry, and answer across digits 2..5 at answer positions.

Because MLP_POST has width d_ff (typically 512 vs d=128), L2 regularization defaults to inner cross-validation
on the even-input training split over a descending path (0.2, 0.05, 0.01, 0.001) before refitting on the full
training split and scoring once on the held-out odd split. Pass --l2 <float> to fix a single L2 penalty instead.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import argparse
import json
import time
import torch
import torch.nn.functional as F

import model as M
import data
import lookup as L
import taskdef

SITES_4 = ("PRE", "ATTN_OUT", "MLP_IN", "MLP_POST")


def capture_sites(net, x):
    """Run frozen LlamaForCausalLM `net` on `x` [B, T], capturing all 4 physical sites per layer plus OUT."""
    L_n = len(net.model.layers)
    store = {}
    handles = []
    for l, layer in enumerate(net.model.layers):
        handles.append(layer.input_layernorm.register_forward_pre_hook(
            lambda mod, args, l=l: store.__setitem__((l, "PRE"), args[0].detach())))
        handles.append(layer.self_attn.o_proj.register_forward_pre_hook(
            lambda mod, args, l=l: store.__setitem__((l, "ATTN_OUT"), args[0].detach())))
        handles.append(layer.post_attention_layernorm.register_forward_pre_hook(
            lambda mod, args, l=l: store.__setitem__((l, "MLP_IN"), args[0].detach())))

        def _down_hook(mod, args, out, l=l):
            store[(l, "MLP_POST")] = args[0].detach()
            if l == L_n - 1:
                store["LAST_DOWN_OUT"] = out.detach()

        handles.append(layer.mlp.down_proj.register_forward_hook(_down_hook))
    handles.append(net.model.norm.register_forward_pre_hook(
        lambda mod, args: store.__setitem__("NORM_IN", args[0].detach())))
    try:
        with torch.no_grad():
            logits = net(input_ids=x).logits
    finally:
        for h in handles:
            h.remove()
    out_res = store[(L_n - 1, "MLP_IN")].float() + store["LAST_DOWN_OUT"].float()
    assert torch.allclose(out_res, store["NORM_IN"].float(), atol=1e-4, rtol=1e-4), "OUT residual mismatch"
    store["OUT"] = out_res
    return logits, store


def normalize_x(X, fit_mask, mode="std"):
    """Normalize X [H, B, dim] using stats on fit_mask [B].
    mode='std': per-coordinate standardization (zeroing constant coordinates).
    mode='rms': per-position scalar RMS normalization (matching pipeline.py's scalar layer RMS; avoids
                amplifying near-silent SwiGLU/GELU neurons in MLP_POST of width d_ff=512).
    """
    mu = X[:, fit_mask].mean(1, keepdim=True)
    Xc = X - mu
    coord_sd = X[:, fit_mask].std(1, keepdim=True)
    has_var = bool((coord_sd > 1e-6).any().item())
    if not has_var:
        return torch.zeros_like(X), False
    if mode == "rms":
        rms = Xc[:, fit_mask].pow(2).mean((1, 2), keepdim=True).sqrt().clamp_min(1e-6)
        return Xc / rms, True
    active = coord_sd > 1e-6
    return torch.where(active, Xc / coord_sd.clamp_min(1e-6), torch.zeros_like(X)), True


def solve_logistic(Xt, yt, ncls, reg, W_init=None, b_init=None, max_iter=200):
    """Fit H independent multinomial logistic probes in parallel with LBFGS. Xt [H, B_tr, dim], yt [H, B_tr]."""
    H, _, dim = Xt.shape
    W = (torch.zeros(H, dim, ncls) if W_init is None else W_init.detach().clone()).requires_grad_(True)
    b = (torch.zeros(H, 1, ncls) if b_init is None else b_init.detach().clone()).requires_grad_(True)
    opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=max_iter, history_size=20, line_search_fn="strong_wolfe")
    yt_flat = yt.reshape(-1)

    def closure():
        opt.zero_grad()
        lg = Xt @ W + b
        loss = F.cross_entropy(lg.reshape(-1, ncls), yt_flat) * H + reg * W.pow(2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    if not (torch.isfinite(W).all() and torch.isfinite(b).all()):
        W = torch.zeros(H, dim, ncls, requires_grad=True)
        b = torch.zeros(H, 1, ncls, requires_grad=True)
        opt2 = torch.optim.LBFGS([W, b], lr=0.5, max_iter=max_iter, history_size=20)

        def closure2():
            opt2.zero_grad()
            lg = Xt @ W + b
            loss = F.cross_entropy(lg.reshape(-1, ncls), yt_flat) * H + reg * W.pow(2).sum()
            loss.backward()
            return loss

        opt2.step(closure2)
    return W.detach(), b.detach()


def probe_positions(X, y, ncls, tr, l2_mode, l2_grid, norm_mode="auto"):
    """Fit multinomial logistic probe on X[:, tr] and score on X[:, ~tr].
    When l2_mode='auto' and/or norm_mode='auto', selects (norm, l2) via 80/20 inner validation
    strictly within `tr` (never touching `~tr`), then refits on all of `tr`.
    X: [H, B, dim], y: [B, H] -> (acc_per_h [H] tensor, meta_str).
    """
    yt_all = y.T.contiguous()  # [H, B]
    norms = ("rms", "std") if norm_mode == "auto" else (norm_mode,)
    regs = sorted(l2_grid, reverse=True) if l2_mode == "auto" else [float(l2_mode)]

    _, has_var = normalize_x(X, tr, norms[0])
    if not has_var or (len(norms) == 1 and len(regs) == 1):
        chosen_norm, chosen_reg = norms[0], float(regs[0])
    else:
        tr_idx = tr.nonzero().squeeze(1)
        split_pt = int(0.8 * len(tr_idx))
        itr_mask = torch.zeros_like(tr)
        ival_mask = torch.zeros_like(tr)
        itr_mask[tr_idx[:split_pt]] = True
        ival_mask[tr_idx[split_pt:]] = True
        yt_in, yv_in = yt_all[:, itr_mask], yt_all[:, ival_mask]

        best_acc = -1.0
        chosen_norm, chosen_reg = norms[0], float(regs[0])
        for nm in norms:
            X_in, _ = normalize_x(X, itr_mask, nm)
            Xt_in, Xv_in = X_in[:, itr_mask], X_in[:, ival_mask]
            W_ws, b_ws = None, None
            for reg in regs:
                W_ws, b_ws = solve_logistic(Xt_in, yt_in, ncls, reg, W_init=W_ws, b_init=b_ws, max_iter=100)
                with torch.no_grad():
                    acc_val = ((Xv_in @ W_ws + b_ws).argmax(-1) == yv_in).float().mean().item()
                if acc_val > best_acc + 1e-6:
                    best_acc = acc_val
                    chosen_norm = nm
                    chosen_reg = float(reg)

    Xn, _ = normalize_x(X, tr, chosen_norm)
    W, b = solve_logistic(Xn[:, tr], yt_all[:, tr], ncls, chosen_reg, max_iter=200)
    with torch.no_grad():
        acc_h = ((Xn[:, ~tr] @ W + b).argmax(-1) == yt_all[:, ~tr]).float().mean(1)
    return acc_h, f"{chosen_norm}:{chosen_reg:g}"


def site_tensors_for_model(store, L_n, pos):
    """Extract ordered dict site_name -> [H, B, dim] float32 at token indices `pos`."""
    sites = {}
    for l in range(L_n):
        for p in SITES_4:
            sites[f"{p}{l + 1}"] = store[(l, p)][:, pos].float().transpose(0, 1).contiguous()
    sites["OUT"] = store["OUT"][:, pos].float().transpose(0, 1).contiguous()
    return sites


def run_hop12(pop_dir, pop, task, a, dev):
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    r = task.sample(a.n_inputs, a.split, gen, dev)
    x = task.tokens(r)
    tgt = task.own(r, None)
    pos = torch.arange(L.QUERY.start, L.QUERY.stop, device=dev)
    y = (tgt[:, pos] if tgt.shape[1] == L.T else tgt) - L.TASK.SYM  # [B, 12], 0..15
    assert y.min() >= 0 and y.max() < L.NSYM, (int(y.min()), int(y.max()))
    B, H = y.shape
    tr = (torch.arange(B, device=dev) % 2 == 0)
    l2_grid = [float(v) for v in a.l2_grid.split(",")]

    res = {}
    by_group = {}
    for n in sorted(pop):
        t0 = time.time()
        spec = pop[n]
        net = M.load(n, pop_dir, dev)
        logits, store = capture_sites(net, x)
        own = (logits[:, pos][..., L.TASK.SYM:L.TASK.SYM + L.NSYM].argmax(-1) == y).float().mean(0)
        own_ho = (logits[~tr][:, pos][..., L.TASK.SYM:L.TASK.SYM + L.NSYM].argmax(-1) == y[~tr]).float().mean(0)
        sites = site_tensors_for_model(store, spec["layers"], pos)

        row = {"model": [round(v, 3) for v in own.tolist()],
               "model_heldout": [round(v, 3) for v in own_ho.tolist()]}
        chosen_l2 = {}
        for sname, h in sites.items():
            acc_h, reg = probe_positions(h, y, L.NSYM, tr, a.l2, l2_grid, norm_mode=a.norm)
            row[sname] = [round(v, 3) for v in acc_h.tolist()]
            chosen_l2[sname] = reg

        res[n] = dict(group=spec["group"], layers=spec["layers"], d=spec["d"], d_ff=spec["d_ff"],
                      act=spec["act"], acc=row, chosen_l2=chosen_l2, sec=round(time.time() - t0, 2))
        by_group.setdefault(spec["group"], []).append(row)

        print(f"model {n:2d} {spec['group']:8s} L={spec['layers']} d={spec['d']} d_ff={spec['d_ff']} ({res[n]['sec']:.1f}s)", flush=True)
        for k_, v in row.items():
            if k_ == "model_heldout":
                continue
            reg_str = f" ({chosen_l2[k_]})" if k_ in chosen_l2 else ""
            print(f"   {k_:10s} hop1 {v[0]:.3f}  hop2 {v[1]:.3f}  hop3 {v[2]:.3f}  hop4 {v[3]:.3f}"
                  f"  hops5-12 {sum(v[4:]) / 8:.3f}  | " + " ".join(f"{u:.2f}" for u in v) + reg_str, flush=True)
        del net, store

    group_means = {}
    for g, rows in by_group.items():
        keys = list(rows[0].keys())
        group_means[g] = {
            k: [round(sum(r_[k][i] for r_ in rows) / len(rows), 3) for i in range(H)]
            for k in keys
        }
    print("\n=== GROUP MEANS (hop12) ===", flush=True)
    for g, gm in group_means.items():
        print(f"Group {g}:", flush=True)
        for k_, v in gm.items():
            if k_ == "model_heldout":
                continue
            print(f"   {k_:10s} hop1 {v[0]:.3f}  hop2 {v[1]:.3f}  hop3 {v[2]:.3f}  hop4 {v[3]:.3f}"
                  f"  hops3-12 {sum(v[2:]) / 10:.3f}  hops5-12 {sum(v[4:]) / 8:.3f}", flush=True)

    return dict(task="hop12", pop=os.path.abspath(pop_dir), split=a.split, n_inputs=a.n_inputs,
                l2=a.l2, l2_grid=l2_grid, sites_per_layer=list(SITES_4), guessing=1.0 / L.NSYM,
                models=res, group_means=group_means)


def run_addition(pop_dir, pop, task, a, dev):
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    r = task.sample(a.n_inputs, a.split, gen, dev)
    x = task.tokens(r)
    v = data.variables(r["D"], r["E"])
    Y = data.labels(r["D"], r["E"], "sum")
    KS = [2, 3, 4, 5]
    pos = torch.tensor([data.qpos(k) for k in KS], device=dev)
    tg = dict(
        BA=(torch.stack([v["BA"][:, k - 1] for k in KS], 1), 10),
        G_below=(torch.stack([v["G"][:, k - 2] for k in KS], 1), 2),
        P_below=(torch.stack([v["P"][:, k - 2] for k in KS], 1), 2),
        carry=(torch.stack([v["c"][:, k] for k in KS], 1), 2),
        answer=(torch.stack([Y[:, k] for k in KS], 1), 10),
    )
    B = a.n_inputs
    tr = (torch.arange(B, device=dev) % 2 == 0)
    base = {
        k: round(sum(yk[~tr, i].bincount(minlength=c).max().item() for i in range(len(KS))) / (len(KS) * int((~tr).sum())), 3)
        for k, (yk, c) in tg.items()
    }
    l2_grid = [float(val) for val in a.l2_grid.split(",")]
    print("base rates:", json.dumps(base), flush=True)

    res = {}
    by_group = {}
    for n in sorted(pop):
        t0 = time.time()
        spec = pop[n]
        net = M.load(n, pop_dir, dev)
        logits, store = capture_sites(net, x)
        own = (logits[:, pos].argmax(-1) == tg["answer"][0]).float().mean().item()
        own_digit = (logits[:, pos].argmax(-1) == tg["answer"][0]).float().mean(0)
        sites = site_tensors_for_model(store, spec["layers"], pos)

        row = {"model's true-sum accuracy": round(own, 3)}
        row_by_digit = {"model's true-sum accuracy": [round(val, 3) for val in own_digit.tolist()]}
        chosen_l2 = {}
        for sname, h in sites.items():
            row[sname] = {}
            row_by_digit[sname] = {}
            chosen_l2[sname] = {}
            for k, (yk, c) in tg.items():
                acc_h, reg = probe_positions(h, yk, c, tr, a.l2, l2_grid, norm_mode=a.norm)
                row[sname][k] = round(acc_h.mean().item(), 3)
                row_by_digit[sname][k] = [round(val, 3) for val in acc_h.tolist()]
                chosen_l2[sname][k] = reg

        res[n] = dict(group=spec["group"], rule=spec["rule"], layers=spec["layers"],
                      d=spec["d"], heads=spec["heads"], d_ff=spec["d_ff"], act=spec["act"],
                      probe=row, probe_by_digit=row_by_digit, chosen_l2=chosen_l2,
                      sec=round(time.time() - t0, 2))
        by_group.setdefault(spec["group"], []).append(row)

        print(f"model {n:2d} {spec['group']:8s} L={spec['layers']} H={spec['heads']} d={spec['d']} d_ff={spec['d_ff']} act={spec['act']} own={own:.3f} ({res[n]['sec']:.1f}s)", flush=True)
        for sname in sites:
            print(f"   {sname:10s} " + "  ".join(f"{k} {row[sname][k]:.3f}" for k in tg), flush=True)
        del net, store

    group_means = {}
    for g, rows in by_group.items():
        skeys = [k for k in rows[0] if k != "model's true-sum accuracy"]
        gm = {"model's true-sum accuracy": round(sum(r_["model's true-sum accuracy"] for r_ in rows) / len(rows), 3)}
        for sk in skeys:
            gm[sk] = {vk: round(sum(r_[sk][vk] for r_ in rows) / len(rows), 3) for vk in tg}
        group_means[g] = gm

    print("\n=== GROUP MEANS (add5, digits 2..5) ===", flush=True)
    for g, gm in group_means.items():
        own_acc = gm["model's true-sum accuracy"]
        print(f"Group {g} (own={own_acc:.3f}):", flush=True)
        for sk, sv in gm.items():
            if sk == "model's true-sum accuracy":
                continue
            print(f"   {sk:10s} " + "  ".join(f"{k} {sv[k]:.3f}" for k in tg), flush=True)

    return dict(task="add5", pop=os.path.abspath(pop_dir), split=a.split, n_inputs=a.n_inputs,
                digits=KS, l2=a.l2, l2_grid=l2_grid, sites_per_layer=list(SITES_4), base=base,
                models=res, group_means=group_means)


def main():
    ap = argparse.ArgumentParser(description="Linear probe across PRE, ATTN_OUT, MLP_IN, MLP_POST, and OUT.")
    ap.add_argument("--pop", required=True, help="Population directory containing population.json and model_*.pt")
    ap.add_argument("--n-inputs", type=int, default=2048, help="Total confirmation inputs (half train, half test)")
    ap.add_argument("--split", default="confirmation", help="Data split (default: confirmation)")
    ap.add_argument("--seed", type=int, default=4242, help="Sampling seed (default: 4242)")
    ap.add_argument("--threads", type=int, default=2, help="PyTorch CPU threads (default: 2)")
    ap.add_argument("--l2", default="auto", help="'auto' (inner-CV on train split) or float L2 penalty (e.g. 0.01)")
    ap.add_argument("--l2-grid", default="0.01,0.001", help="Comma-separated L2 grid when --l2=auto")
    ap.add_argument("--norm", default="auto", choices=("auto", "rms", "std"),
                    help="Feature scaling before L2 logistic probe: 'rms', 'std', or 'auto' (inner-CV)")
    ap.add_argument("--out", required=True, help="Output JSON file path")
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    dev = torch.device("cpu")
    pop = M.population(a.pop)
    task = taskdef.for_population(pop)
    t_start = time.time()
    print(f"Probing population {a.pop} | task={task.name} | models={len(pop)} | n_inputs={a.n_inputs} | l2={a.l2}", flush=True)

    if task.name == "hop12":
        payload = run_hop12(a.pop, pop, task, a, dev)
    elif task.name == "add5":
        payload = run_addition(a.pop, pop, task, a, dev)
    else:
        raise SystemExit(f"Unsupported task {task.name!r}")

    payload["total_sec"] = round(time.time() - t_start, 2)
    out_dir = os.path.dirname(os.path.abspath(a.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(payload, f, indent=1)
    print(f"\nWrote {a.out} in {payload['total_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
