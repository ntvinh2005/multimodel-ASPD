"""Measurements for one trained state of design 2 (one shared on/off pattern for all models).

The pattern is computed once per anchor from the initial models and is the same for every model, so a feature
is labelled once (from exact task variables), and what can differ between models is measured per model:
  read  : can the feature be read linearly from this model's own state (held-out AUROC of a ridge probe)
  write : how much of this model's state the feature explains (rise of its FVU when the feature is dropped)
  use   : does removing the feature's rank-one components from the real model hurt its answer more than two controls
Only `use` is scored against the planted table. Also: rules R1-R3 and the dictionary-collapse numbers.
The components are scored twice: under the frozen threshold (what every other measure uses) and under BatchTopK
over pools of the training size (what v3.1 uses, and what the `together` schedule trained them on).
Everything that depends on the task (inputs, answer positions, labels, planted table) comes from taskdef.py.
"""
import argparse, gc, json, os
import torch
import model as M
import pipeline as P

SITES = P.SITES


def load_state(pop, state_path, dev):
    st = torch.load(state_path, map_location="cpu", weights_only=False)
    if st.get("design") != "shared_pattern_v2":
        raise SystemExit("this state was written by design 1: evaluate it with code/v1/evaluate.py")
    world = P.World(pop, dev, anchors=st["args"].get("anchors", "all"),
                    site_mode=st["args"].get("site_mode", "pre_mid"))
    world.norm = {(int(k.split("|")[0]), k.split("|")[1]): (mu.to(dev), s.to(dev)) for k, (mu, s) in st["norm"].items()}
    enc, dec, comps = P.build(st["args"], st["S0"], world, dev)
    enc.load_state_dict(st["enc"]); dec.load_state_dict(st["dec"]); comps.load_state_dict(st["comps"])
    for mod in (enc, dec, comps):
        mod.requires_grad_(False)
    return st, world, enc, dec, comps


def fvu_or_nan(x, xh):
    """FVU, or nan where the target has no variance (e.g. the first layer's attention input at the query tokens)."""
    den = (x - x.mean(0)).pow(2).sum()
    return float("nan") if den.item() < 1e-6 * x.numel() else ((x - xh).pow(2).sum() / den).item()


def auroc_cols(score, lab):
    """score [A, C] float, lab [A, C] bool -> AUROC per column; nan where a class has fewer than 10 members."""
    A = score.shape[0]
    ranks = torch.empty_like(score)
    ranks.scatter_(0, score.argsort(0), torch.arange(1, A + 1, device=score.device, dtype=score.dtype)[:, None].expand_as(score))
    npos = lab.sum(0).double(); nneg = A - npos
    au = ((ranks.double() * lab).sum(0) - npos * (npos + 1) / 2) / (npos * nneg).clamp_min(1)
    au[(npos < 10) | (nneg < 10)] = float("nan")
    return au.float()


def read_score(r, gb, T):
    """Held-out AUROC of a ridge probe from this model's own state to each feature of the shared pattern. -> [C]"""
    A = r.shape[0]
    tr = (torch.arange(A, device=r.device) // T) % 2 == 0    # inputs with an even index train the probe
    X = torch.cat([r, torch.ones(A, 1, device=r.device)], 1).double()
    xx = X[tr].T @ X[tr]
    W = torch.linalg.solve(xx + 1e-3 * xx.diagonal().mean() * torch.eye(len(xx), device=r.device, dtype=xx.dtype), X[tr].T @ gb[tr].double())
    return auroc_cols((X[~tr] @ W).float(), gb[~tr])


def write_share(r, rh, g, W, d):
    """Rise of this model's FVU (mean over varying layers) when feature i alone is dropped from the code. -> [C]"""
    L = r.shape[1] // d
    out = torch.zeros(g.shape[1], device=r.device, dtype=r.dtype)
    nv = 0
    for l in range(L):
        sl = slice(l * d, (l + 1) * d)
        den = (r[:, sl] - r[:, sl].mean(0)).pow(2).sum()
        if den <= 1e-8 * r[:, sl].pow(2).sum():
            continue
        e, Wl = r[:, sl] - rh[:, sl], W[sl]
        dsse = 2 * (g * (e @ Wl)).sum(0) + g.pow(2).sum(0) * Wl.pow(2).sum(0)
        out = out + dsse / den.clamp_min(1e-12)
        nv += 1
    return out / max(1, nv)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pop", required=True)
    ap.add_argument("--run", required=True, help="pipeline output directory (holds state.pt)")
    ap.add_argument("--split", default="validation")
    ap.add_argument("--n-inputs", type=int, default=4096)
    ap.add_argument("--n-use", type=int, default=2048)
    ap.add_argument("--min-fire-inputs", type=int, default=20)
    ap.add_argument("--skip-use", action="store_true")
    ap.add_argument("--out-dir", default=None, help="optional output directory (defaults to --run)")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    st, world, enc, dec, comps = load_state(a.pop, f"{a.run}/state.pt", dev)
    sites, NS, site_of = world.sites, len(world.sites), world.site_of
    S0, C, K = st["S0"], st["args"]["C"], st["args"]["K"]
    NM = max(world.models) + 1                               # per-model tensors are indexed by the model number
    pool = st["args"]["B"]                                   # inputs per training pool
    # seeds differ from the ones design 1 was scored with, so these inputs were never looked at
    gen = torch.Generator(device=dev).manual_seed({"validation": 7771, "confirmation": 8881}[a.split])
    tk = world.task
    T, QUERY, NQ = tk.T, tk.QUERY, tk.QUERY.stop - tk.QUERY.start
    inp = tk.sample(a.n_inputs, a.split, gen, dev)
    x = tk.tokens(inp)
    apos = world.pos                                         # anchor positions (None: every token position)
    TA = T if apos is None else len(apos)                    # anchors per input
    A = a.n_inputs * TA
    posT = (torch.arange(T, device=dev) if apos is None else apos).repeat(a.n_inputs)

    def at(t):                                               # [B, T, ...] -> the anchor positions
        return t if apos is None else t[:, apos]

    def put(out, new):                                       # write new values at the anchor positions only
        if apos is None:
            return new
        o = out.clone(); o[:, apos] = new.to(out.dtype)
        return o
    isq = (posT >= QUERY.start) & (posT < QUERY.stop)
    kind = tk.kinds(posT)
    stage0 = json.load(open(f"{a.pop}/stage0_report.json")) if os.path.exists(f"{a.pop}/stage0_report.json") else {}

    def run_model(n, xx, want_xy=False, edit=None):
        """-> logits, encoder inputs rt, reconstruction targets tg (v3.1: unit length per anchor and layer), xy."""
        tap = world.taps[n]
        lg, res, xy = tap.run(xx, want_xy=want_xy, edit=edit)
        rt = {p: (res[p] - world.norm[(n, p)][0]) / world.norm[(n, p)][1] for p in sites}
        return lg, rt, {p: world.target(res[p], tap.site_d(p)) for p in sites}, xy

    # ------------------------------------------------------------------ the shared/union pattern (and per-model sub-gates when enabled)
    gate_mode = st["args"].get("gate_mode", "shared")
    subgate_ratio = st["args"].get("subgate_ratio", 0.5)
    subgate_pool_mult = st["args"].get("subgate_pool_mult", 2.0)
    int_grad_weight = st["args"].get("int_grad_weight", 0.0)
    parts_u, pparts_u = {p: [] for p in sites}, {p: [] for p in sites}
    if gate_mode == "shared":
        for i in range(0, a.n_inputs, pool):
            rt0 = {n: run_model(n, x[i:i + pool])[1] for n in S0}
            for p in sites:
                s = enc[p].scores({n: rt0[n][p] for n in S0})
                parts_u[p].append(s * (s > enc[p].theta))     # the frozen threshold: used everywhere below
                pparts_u[p].append(P.batch_topk(s, K)[0] > 0) # BatchTopK over a pool of the training size
        code_u = {p: torch.cat(parts_u[p]) for p in sites}   # [A, C], the same for every model
        gb_u = {p: code_u[p] > 0 for p in sites}
        gf_u = {p: gb_u[p].float() for p in sites}
        code_m = {p: {n: code_u[p] for n in world.models} for p in sites}
        vals_m = None
        gb_m = {p: {n: gb_u[p] for n in world.models} for p in sites}
        gpb_u = {p: torch.cat(pparts_u[p]) for p in sites}
        gpf_u = {p: gpb_u[p].float() for p in sites}
        gpb_m = {p: {n: gpb_u[p] for n in world.models} for p in sites}
        del parts_u, pparts_u, rt0, s
    elif gate_mode == "subgate_permodel":
        bparts_m = {p: {n: [] for n in enc[p].S0} for p in sites}
        vparts_m = {p: {n: [] for n in enc[p].S0} for p in sites}
        pparts_m = {p: {n: [] for n in enc[p].S0} for p in sites}
        for i in range(0, a.n_inputs, pool):
            rt0 = {n: run_model(n, x[i:i + pool])[1] for n in S0}
            for p in sites:
                E = enc[p]
                S, s_by_m = E.scores_per_model({n: rt0[n][p] for n in E.S0})
                M_cand = S > E.theta
                k_pool = min(C, max(K, int(round(E.subgate_pool_mult * K))))
                Mp_cand = P.batch_topk(S, k_pool)[0] > 0
                M_used = torch.zeros_like(M_cand)
                Mp_used = torch.zeros_like(Mp_cand)
                for k, n in enumerate(E.S0):
                    sk = s_by_m[:, k]
                    mk_raw = M_cand & (sk > E.theta_model[k])
                    mk = mk_raw & (sk > 0)
                    mp_k = P.batch_topk(sk * Mp_cand.float(), K)[0] > 0
                    M_used = M_used | mk_raw
                    Mp_used = Mp_used | mp_k
                    bparts_m[p][n].append(mk)
                    vparts_m[p][n].append(sk[mk])
                    pparts_m[p][n].append(mp_k)
                parts_u[p].append(S * M_used)
                pparts_u[p].append(Mp_used)
        del rt0, S, s_by_m
        code_u = {p: torch.cat(parts_u.pop(p)) for p in list(sites)}
        gb_u = {p: code_u[p] > 0 for p in sites}
        gf_u = {p: gb_u[p].float() for p in sites}
        gpb_u = {p: torch.cat(pparts_u.pop(p)) for p in list(sites)}
        gpf_u = {p: gpb_u[p].float() for p in sites}
        code_m, vals_m, gb_m, gpb_m = None, {}, {}, {}
        for p in sites:
            s0_set = set(enc[p].S0)
            vals_m[p], gb_m[p], gpb_m[p] = {}, {}, {}
            for n in world.models:
                if n in s0_set:
                    gb_m[p][n] = torch.cat(bparts_m[p].pop(n))
                    vals_m[p][n] = torch.cat(vparts_m[p].pop(n))
                    gpb_m[p][n] = torch.cat(pparts_m[p].pop(n))
                else:
                    gb_m[p][n] = gb_u[p]
                    gpb_m[p][n] = gpb_u[p]
        del parts_u, pparts_u, bparts_m, vparts_m, pparts_m
    else:
        bparts_m = {p: {n: [] for n in enc[p].S0} for p in sites}
        vparts_m = {p: {n: [] for n in enc[p].S0} for p in sites}
        pparts_m = {p: {n: [] for n in enc[p].S0} for p in sites}
        for i in range(0, a.n_inputs, pool):
            rt0 = {n: run_model(n, x[i:i + pool])[1] for n in S0}
            for p in sites:
                E = enc[p]
                S, s_by_m = E.scores_per_model({n: rt0[n][p] for n in E.S0})
                M_u = S > E.theta
                parts_u[p].append(S * M_u)
                gu_pool, thr_pool = P.batch_topk(S, K)
                Mp_u = gu_pool > 0
                pparts_u[p].append(Mp_u)
                sub_theta = E.subgate_ratio * E.theta
                sub_thr_pool = E.subgate_ratio * thr_pool
                for k, n in enumerate(E.S0):
                    sk = s_by_m[:, k]
                    mk = M_u & (sk > sub_theta) & (sk > 0)
                    bparts_m[p][n].append(mk)
                    vparts_m[p][n].append(sk[mk])
                    pparts_m[p][n].append(Mp_u & (sk >= sub_thr_pool))
        del rt0, S, s_by_m
        code_u = {p: torch.cat(parts_u.pop(p)) for p in list(sites)}
        gb_u = {p: code_u[p] > 0 for p in sites}
        gf_u = {p: gb_u[p].float() for p in sites}
        gpb_u = {p: torch.cat(pparts_u.pop(p)) for p in list(sites)}
        gpf_u = {p: gpb_u[p].float() for p in sites}
        code_m, vals_m, gb_m, gpb_m = None, {}, {}, {}
        for p in sites:
            s0_set = set(enc[p].S0)
            vals_m[p], gb_m[p], gpb_m[p] = {}, {}, {}
            for n in world.models:
                if n in s0_set:
                    gb_m[p][n] = torch.cat(bparts_m[p].pop(n))
                    vals_m[p][n] = torch.cat(vparts_m[p].pop(n))
                    gpb_m[p][n] = torch.cat(pparts_m[p].pop(n))
                else:
                    gb_m[p][n] = gb_u[p]
                    gpb_m[p][n] = gpb_u[p]
        del parts_u, pparts_u, bparts_m, vparts_m, pparts_m

    # ------------------------------------------------------------------ dictionary health and collapse numbers
    summary = dict(design="shared_pattern_v2", split=a.split, S0=S0, late=st["late"], sites=list(sites),
                   site_mode=world.site_mode, gate_mode=gate_mode, subgate_ratio=subgate_ratio,
                   subgate_pool_mult=subgate_pool_mult, int_grad_weight=int_grad_weight,
                   anc=st["anc"], cov=st["cov"], models={}, anchors=world.anchors)
    health = {}
    hg = torch.Generator(device="cpu").manual_seed(3)
    for p in sites:
        cnt = gb_u[p].sum(0).double()
        q = cnt / cnt.sum().clamp_min(1e-12)
        srt = q.sort(descending=True).values
        l0 = gf_u[p].sum(1)
        hashes = torch.stack([(gb_u[p].long() * torch.randint(1, 2 ** 40, (C,), generator=hg).to(dev)).sum(1) for _ in range(2)], 1)
        h = dict(theta=round(enc[p].theta.item(), 4), alive=int((cnt > 0).sum()), dead=int((cnt == 0).sum()),
                 effective_size=round((-(q[q > 0] * q[q > 0].log()).sum()).exp().item(), 1),
                 top1pct_share=round(srt[:max(1, C // 100)].sum().item(), 3), top10pct_share=round(srt[:C // 10].sum().item(), 3),
                 active_per_anchor=round(l0.mean().item(), 2), active_min=int(l0.min()), active_max=int(l0.max()),
                 anchors_with_nothing_active=round((l0 == 0).float().mean().item(), 4),
                 active_by_token={k: round(l0[m].mean().item(), 2) for k, m in kind.items()},
                 on_at_90pct_of_query_anchors=int((gf_u[p][isq].mean(0) >= 0.9).sum()),
                 on_at_25pct_of_all_anchors=int((gf_u[p].mean(0) >= 0.25).sum()),
                 distinct_patterns=int(torch.unique(hashes, dim=0).shape[0]), anchors=A)
        if gate_mode != "shared":
            tot_u = gf_u[p].sum().item()
            tot_m = sum(float(gb_m[p][n].sum().item()) for n in S0)
            h["model_active_per_anchor"] = round(sum(gb_m[p][n].float().sum(1).mean().item() for n in S0) / len(S0), 2)
            h["models_per_active_feature"] = round(tot_m / max(1.0, tot_u), 2)
            h["models_frac_per_active_feature"] = round(tot_m / max(1.0, tot_u * len(S0)), 4)
        l0_r2 = h["model_active_per_anchor"] if gate_mode == "subgate_permodel" else h["active_per_anchor"]
        h["R2_pass"] = bool(h["effective_size"] >= C / 8 and h["top1pct_share"] <= 0.5 and h["top10pct_share"] <= 0.8
                            and K / 2 <= l0_r2 <= 2 * K)
        h["agreement_with_pool_gate"] = round(((gf_u[p] * gpf_u[p]).sum() / ((gf_u[p] + gpf_u[p]) > 0).float().sum().clamp_min(1)).item(), 4)
        health[p] = h
        print(f"health {p}: {json.dumps(h)}", flush=True)
    summary["health"] = health

    # ------------------------------------------------------------------ labels from the shared/union pattern
    names, fams, pos, neg = tk.cells(inp)
    if apos is not None:                                     # keep the rows of the anchors; a cell with no anchor left gets no feature
        rows = (torch.arange(a.n_inputs, device=dev)[:, None] * T + apos[None]).flatten()
        pos, neg = pos[rows], neg[rows]
    au = torch.stack([(0.5 * (1 + (pos.T @ gf_u[p]) / pos.sum(0).clamp_min(1)[:, None] - (neg.T @ gf_u[p]) / neg.sum(0).clamp_min(1)[:, None])).T for p in sites])
    lab_auroc, lab_cell = au.max(-1)                        # [site, C]
    labelled = (lab_auroc >= 0.9).cpu()
    fam_of = [[fams[int(lab_cell[si, i])] if labelled[si, i] else None for i in range(C)] for si in range(NS)]
    best_per_cell = au.flatten(0, 1).max(0).values          # for every cell: its best feature at any site
    fam_cov = {}
    for cidx, f in enumerate(fams):
        t = fam_cov.setdefault(f, dict(cells=0, with_feature=0))
        t["cells"] += 1; t["with_feature"] += int(best_per_cell[cidx] >= 0.9)
    fam_counts = {}
    for si in range(NS):
        for i in range(C):
            fam_counts[fam_of[si][i] or "unlabelled"] = fam_counts.get(fam_of[si][i] or "unlabelled", 0) + 1
    summary["label_counts"], summary["cells_with_a_feature"] = fam_counts, fam_cov
    print("labels:", fam_counts, "| cells that have a feature (AUROC >= 0.9):", fam_cov, flush=True)
    fire_rate_out = {p: gf_u[p].mean(0).cpu() for p in sites}
    au_half_cpu = au.half().cpu()
    sfr = None
    if gate_mode != "shared":
        sfr = {}
        for p in sites:
            fr_p = torch.full((NM, C), float("nan"))
            for n in world.models:
                fr_p[n] = gb_m[p][n].float().mean(0).cpu()
            sfr[p] = fr_p
    code_dtype = code_u[sites[0]].dtype
    del pos, neg, au, gf_u, gpf_u, gpb_u
    if vals_m is not None and not st["late"]:
        del code_u
        code_u = None
    gc.collect()

    # ------------------------------------------------------------------ per model: reconstruction, read, write, components
    read = torch.full((NS, C, NM), float("nan")); write = torch.zeros(NS, C, NM); beta = {}
    for n in world.models:
        tap = world.taps[n]
        lg, rt, tg, xy = run_model(n, x, want_xy=True)
        own = tk.own(inp, tap.spec)
        acc_clean = (lg[:, QUERY].argmax(-1) == own).float().mean().item()
        m = dict(group=tap.group, rule=tap.rule, arch=M.arch(tap.spec), in_S0=n in S0, acc_clean=round(acc_clean, 4))
        for si, p in enumerate(sites):
            D = tap.site_d(p)
            if vals_m is not None and n in vals_m[p]:
                cn_p = torch.zeros((A, C), device=dev, dtype=code_dtype)
                cn_p[gb_m[p][n]] = vals_m[p].pop(n)
            else:
                cn_p = code_u[p]
            rh = dec.out(n, p, cn_p)
            by_l = [P.fvu(tg[p][:, l * D:(l + 1) * D], rh[:, l * D:(l + 1) * D]).item() for l in range(tap.L)]
            by_lq = [fvu_or_nan(tg[p][isq][:, l * D:(l + 1) * D], rh[isq][:, l * D:(l + 1) * D]) for l in range(tap.L)]
            okq = [v for v in by_lq if v == v]
            m[p] = dict(act_fvu=round(sum(by_l) / len(by_l), 4), act_fvu_by_layer=[round(v, 4) for v in by_l],
                        act_fvu_query_by_layer=[round(v, 4) for v in by_lq], act_fvu_query_worst=round(max(okq), 4) if okq else None)
            write[si, :, n] = write_share(tg[p], rh, cn_p, dec.W[f"{n}|{p}"], D).cpu()
            del cn_p, rh
            read[si, :, n] = read_score(rt[p], gb_m[p][n], TA).cpu()
        del rt, tg
        fv, fvq, fvq_pool, bet = {}, {}, [], {}
        gf_n = {p: gb_m[p][n].float() for p in sites}
        gpf_n = {p: gpb_m[p].pop(n).float() for p in sites}
        if a.skip_use and gate_mode != "shared":
            for p in sites:
                gb_m[p].pop(n, None)
        for j in tap.mats:
            p = site_of[j[1]]
            xx, yy = xy[j]
            yh = comps.yhat(n, j, xx.float(), gf_n[p])
            key = f"L{j[0]}.{j[1]}"
            fv[key] = round(P.fvu(yy.float(), yh).item(), 4); fvq[key] = round(fvu_or_nan(yy.float()[isq], yh[isq]), 4)
            fvq_pool.append(fvu_or_nan(yy.float()[isq], comps.yhat(n, j, xx.float(), gpf_n[p])[isq]))
            bet[key] = ((((xx.float() @ comps.V[f"{n}|{j[0]}|{j[1]}"].T) ** 2) * gf_n[p]).mean(0) / yy.float().pow(2).sum(1).mean()).cpu()
        del xy
        beta[n] = bet
        gB = {p: gf_n[p].view(a.n_inputs, TA, C) for p in sites}

        def splice(j, inp, out, gB=gB, n=n):
            return put(out, comps.yhat(n, j, at(inp).float(), gB[site_of[j[1]]]).to(out.dtype))
        lg2 = run_model(n, x, edit=splice)[0]
        gB = {p: gpf_n[p].view(a.n_inputs, TA, C) for p in sites}
        lg3 = run_model(n, x, edit=lambda j, inp, out, gB=gB, n=n: put(out, comps.yhat(n, j, at(inp).float(), gB[site_of[j[1]]]).to(out.dtype)))[0]
        del gf_n, gpf_n, gB
        vals = sorted(v_ for v_ in fvq.values() if v_ == v_)
        valp = sorted(v_ for v_ in fvq_pool if v_ == v_)
        m.update(int_fvu=fv, int_fvu_query=fvq, int_fvu_query_median=vals[len(vals) // 2],
                 acc_all_matrices_replaced=round((lg2[:, QUERY].argmax(-1) == own).float().mean().item(), 4),
                 int_fvu_query_median_pool_gate=round(valp[len(valp) // 2], 4),
                 acc_all_matrices_replaced_pool_gate=round((lg3[:, QUERY].argmax(-1) == own).float().mean().item(), 4))
        summary["models"][n] = m
        print(f"model {n:2d} {tap.group:8s} {M.arch(tap.spec):22s} {'S0  ' if n in S0 else 'late'} acc {acc_clean:.4f} -> replaced {m['acc_all_matrices_replaced']:.4f}"
              f" (pool gate {m['acc_all_matrices_replaced_pool_gate']:.4f}) | "
              + " | ".join(f"{p} FVU {m[p]['act_fvu']:.3f} by layer {m[p]['act_fvu_by_layer']} query {m[p]['act_fvu_query_by_layer']}" for p in sites)
              + f" | internal FVU median (query) {m['int_fvu_query_median']:.3f} (pool gate {m['int_fvu_query_median_pool_gate']:.3f})", flush=True)
        gc.collect()

    ini = [summary["models"][n] for n in S0]
    summary["rules"] = dict(
        R1_dictionary=bool(all(max(m[p]["act_fvu_by_layer"]) <= 0.10 and (m[p]["act_fvu_query_worst"] or 0) <= 0.20 for m in ini for p in sites)),
        R2_health=bool(all(health[p]["R2_pass"] for p in sites)),
        R3_components=bool(all(m["int_fvu_query_median"] <= 0.15 and m["acc_all_matrices_replaced"] >= 0.95 * m["acc_clean"] for m in summary["models"].values())))
    print("rules:", summary["rules"], flush=True)

    out = dict(sites=list(sites), names=names, fams=fams, auroc_label=lab_auroc.cpu(), label_cell=lab_cell.cpu(), labelled=labelled, auroc_cells=au_half_cpu,
               fire_rate=fire_rate_out, read=read, write=write, beta=beta)
    if sfr is not None:
        out["subgate_fire_rate_by_model"] = sfr

    # ------------------------------------------------------------------ use: removal test with two controls
    if not a.skip_use:
        nu = min(a.n_use, a.n_inputs)
        xu = x[:nu]
        kappa = torch.full((NS, C, NM), float("nan")); k_learn = kappa.clone(); k_rand = kappa.clone()
        lo_learn = kappa.clone(); lo_rand = kappa.clone(); flips = kappa.clone()
        kdigit = torch.full((NS, C, NM, NQ), float("nan")); clean_margin = {}
        rg = torch.Generator(device=dev).manual_seed(31)
        gu_u = {p: gb_u[p].view(a.n_inputs, TA, C)[:nu] for p in sites}
        tested = {}
        for si, p in enumerate(sites):
            cnt = gu_u[p].any(1).sum(0)
            tested[p] = (cnt >= a.min_fire_inputs).nonzero().flatten().tolist()
        for n in world.models:
            tap = world.taps[n]
            gu_n = gu_u if gate_mode == "shared" else {p: gb_m[p][n].view(a.n_inputs, TA, C)[:nu] for p in sites}
            lg = run_model(n, xu)[0]
            q0 = lg[:, QUERY, tk.ANS].float(); ans = q0.argmax(-1, keepdim=True)

            def margin(lg_):
                q = lg_[:, QUERY, tk.ANS].float()
                top = q.gather(-1, ans).squeeze(-1)
                other = q.masked_fill(torch.zeros_like(q, dtype=torch.bool).scatter(-1, ans, True), float("-inf")).max(-1).values
                return top - other                           # [B, answers]
            m0 = margin(lg); clean_margin[n] = m0.mean().item()
            Un = {j: comps.unit_u(f"{n}|{j[0]}|{j[1]}") for j in tap.mats}
            Vn = {j: comps.V[f"{n}|{j[0]}|{j[1]}"] for j in tap.mats}
            xi = {j: torch.nn.functional.normalize(torch.randn(Un[j].shape[1], generator=rg, device=dev), dim=0) for j in tap.mats}
            floor = (margin(run_model(n, xu, edit=lambda j, inp, out: out - 0.0 * out)[0]) - m0).abs().max().item()
            for si, p in enumerate(sites):
                rate = gu_n[p].float().mean((0, 1))
                for i in tested[p]:
                    sel = gu_n[p][:, :, i].any(1)
                    if not sel.any():
                        kappa[si, i, n] = 0.0; k_learn[si, i, n] = 0.0; k_rand[si, i, n] = 0.0
                        lo_learn[si, i, n] = 0.0; lo_rand[si, i, n] = 0.0; flips[si, i, n] = 0.0
                        kdigit[si, i, n] = 0.0
                        continue
                    others = [o for o in tested[p] if o != i]
                    ic = min(others, key=lambda o: abs(rate[o].item() - rate[i].item())) if others else i
                    gi = gu_n[p][:, :, i].float()[..., None] # [B, T, 1]

                    def e_feat(j, inp, out, i=i):            # remove the feature's components where it is on
                        if site_of[j[1]] != p: return None
                        return put(out, at(out) - (gi * (at(inp).float() @ Vn[j][i])[..., None] * Un[j][i]).to(out.dtype))

                    def e_learn(j, inp, out, ic=ic):         # control 1: another learned feature's factors at the same anchors
                        if site_of[j[1]] != p: return None
                        return put(out, at(out) - (gi * (at(inp).float() @ Vn[j][ic])[..., None] * Un[j][ic]).to(out.dtype))

                    def e_rand(j, inp, out, i=i):            # control 2: a random direction of the same size
                        if site_of[j[1]] != p: return None
                        return put(out, at(out) - (gi * (at(inp).float() @ Vn[j][i]).abs()[..., None] * xi[j]).to(out.dtype))
                    d = {k_: (m0 - margin(run_model(n, xu, edit=ed)[0]))[sel] for k_, ed in (("f", e_feat), ("l", e_learn), ("r", e_rand))}
                    per = {k_: v_.mean(1) for k_, v_ in d.items()}
                    kappa[si, i, n] = per["f"].mean().item(); k_learn[si, i, n] = per["l"].mean().item(); k_rand[si, i, n] = per["r"].mean().item()
                    kdigit[si, i, n] = d["f"].mean(0).cpu()
                    for k_, store in (("l", lo_learn), ("r", lo_rand)):
                        diff = per["f"] - per[k_]
                        store[si, i, n] = (diff.mean() - 2.58 * diff.std() / len(diff) ** 0.5).item() if len(diff) >= 2 else 0.0
                    flips[si, i, n] = (d["f"] > m0[sel]).float().mean().item()
            summary["models"][n]["clean_margin"] = round(clean_margin[n], 3)
            summary["models"][n]["numerical_floor"] = floor
            print(f"use test model {n:2d}: clean margin {clean_margin[n]:.2f}, floor {floor:.2e}", flush=True)
        floors = torch.tensor([max(1e-6, summary["models"][n]["numerical_floor"]) if n in summary["models"] else 0.0 for n in range(NM)])
        used = (lo_learn > 0) & (lo_rand > 0) & (kappa >= 10 * floors)
        out.update(kappa=kappa, kappa_learned=k_learn, kappa_random=k_rand, lo_learned=lo_learn, lo_random=lo_rand,
                   used=used, flips=flips, kappa_by_digit=kdigit, tested=tested)

        rows = []
        for si in range(NS):
            for i in range(C):
                fam = fam_of[si][i]
                if fam is None or i not in tested[sites[si]]:
                    continue
                for n in world.models:
                    kap = kappa[si, i, n].item()
                    rows.append(dict(site=sites[si], i=i, n=n, group=world.taps[n].group, family=fam, cell=names[int(lab_cell[si, i])],
                                     gamma=tk.gamma(fam, world.taps[n].spec, stage0.get(str(n))),
                                     read=round(read[si, i, n].item(), 3), write=round(write[si, i, n].item(), 5),
                                     kappa_rel=0.0 if kap != kap else round(kap / clean_margin[n], 5), used=bool(used[si, i, n])))

        def au2(ps, ns):
            ps, ns = torch.tensor(ps), torch.tensor(ns)
            return ((ps[:, None] > ns[None]).float().mean() + 0.5 * (ps[:, None] == ns[None]).float().mean()).item() if len(ps) and len(ns) else None
        control = tk.control if apos is None else getattr(tk, "control_answer", dict(families=(), required=(None, -1)))
        ctl, (req_fam, req_n), csite = control["families"], control["required"], control.get("site", "PRE")   # the positive control
        tokrows = [r for r in rows if r["family"] in ctl and (csite is None or r["site"] == csite)]
        tokens_found = len({r["cell"] for r in tokrows if r["family"] == req_fam})
        within, n_neg = [], 0
        for key in {(r["site"], r["i"]) for r in rows if r["family"] in tk.planted_families}:
            fr = [r for r in rows if (r["site"], r["i"]) == key]
            v = au2([r["kappa_rel"] for r in fr if r["gamma"] == 1], [r["kappa_rel"] for r in fr if r["gamma"] == 0])
            if v is not None:
                within.append(v); n_neg += sum(r["gamma"] == 0 for r in fr)
        negs = [r for r in rows if r["gamma"] == 0]
        table = {}
        for r in rows:
            t = table.setdefault(r["family"], {}).setdefault(r["group"], dict(n=0, used=0, kappa_rel=0.0, write=0.0, read=0.0))
            t["n"] += 1; t["used"] += r["used"]; t["kappa_rel"] += r["kappa_rel"]; t["write"] += r["write"]; t["read"] += 0.0 if r["read"] != r["read"] else r["read"]
        for tg in table.values():
            for t in tg.values():
                for k_ in ("kappa_rel", "write", "read"):
                    t[k_] = round(t[k_] / t["n"], 4)
        qa = sum(r["used"] for r in tokrows) / max(1, len(tokrows))
        qb = sum(within) / len(within) if within else None
        qc = sum(r["used"] for r in negs) / max(1, len(negs))
        summary["Q1"] = dict(
            a_control=dict(families=list(ctl), required=[req_fam, req_n], site=csite), a_tokens_with_a_PRE_feature=tokens_found, a_token_features_used_share=round(qa, 4), a_pass=bool(tokens_found == req_n and qa >= 0.95),
            b_within_feature_auroc=None if qb is None else round(qb, 4), b_carry_features=len(within), b_negative_pairs=n_neg,
            b_scorable=bool(len(within) >= 5 and n_neg >= 20), b_pass=bool(qb is not None and len(within) >= 5 and n_neg >= 20 and qb >= 0.9),
            b_pooled_auroc_all_families=au2([r["kappa_rel"] for r in rows if r["gamma"] == 1], [r["kappa_rel"] for r in negs]),
            c_negative_used_rate=round(qc, 4), c_negative_pairs=len(negs), c_pass=bool(len(negs) >= 20 and qc <= 0.05),
            by_family_group=table)
        out["rows"] = rows
        print("Q1:", json.dumps({k: v for k, v in summary["Q1"].items() if k != "by_family_group"}), flush=True)
        for fam, tg in table.items():
            print(f"  {fam:11s} " + "  ".join(f"{g_}: used {t['used']}/{t['n']} kappa {t['kappa_rel']:.3f} write {t['write']:.4f} read {t['read']:.2f}" for g_, t in tg.items()), flush=True)

    out_dir = a.out_dir or a.run
    os.makedirs(out_dir, exist_ok=True)
    torch.save(out, f"{out_dir}/eval_{a.split}.pt")
    json.dump(summary, open(f"{out_dir}/summary_{a.split}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
