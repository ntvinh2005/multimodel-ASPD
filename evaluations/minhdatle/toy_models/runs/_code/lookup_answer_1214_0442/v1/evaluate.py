"""Measurements of Section 4.8 for one trained pipeline state.

For every model: reconstruction quality (rules R1-R3), gate health, feature labels from exact task
variables, and presence of each shared feature at three levels (fire, write, use).
The use level removes the feature's rank-one components from the real model and compares the drop of
the answer margin with two controls applied at the same anchors.
"""
# DESIGN 1 (per-model gate through linear adapters). Kept only to reproduce run 1; the current design is ../pipeline.py.
import os, sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # data.py and model.py live one level up

import argparse, json, os
import torch
import data, model as M
import pipeline as P

SITES = P.SITES


def load_state(pop, state_path, dev):
    st = torch.load(state_path, map_location="cpu", weights_only=False)
    a = st["args"]
    world = P.World(pop, dev)
    world.norm = {(int(k.split("|")[0]), k.split("|")[1]): (mu.to(dev), s.to(dev)) for k, (mu, s) in st["norm"].items()}
    dims = {n: world.taps[n].dim for n in world.models}
    bus = P.Bus(dims, a["dz"]).to(dev); bus.load_state_dict(st["bus"])
    gates = torch.nn.ModuleDict({p: P.Gate(a["dz"], a["C"]) for p in SITES}).to(dev); gates.load_state_dict(st["gates"])
    priv = P.Private(dims, a["Cex"]).to(dev); priv.load_state_dict(st["priv"]); priv.theta = st["priv_theta"]
    comps = P.Comps(world, a["C"] + a["Cex"]).to(dev); comps.load_state_dict(st["comps"])
    for mod in (bus, gates, priv, comps):
        mod.requires_grad_(False)
    return st, world, bus, gates, priv, comps


def cells(D, E, rule):
    """Exact task variables as (population, label) pairs over anchors [B*18].
    -> names, families, pos [A, n_cells], neg [A, n_cells] (float); a cell's population is pos | neg."""
    B, dev = D.shape[0], D.device
    v = data.variables(D, E)
    BA, G, Pp, c = v["BA"], v["G"], v["P"], v["c"]
    Y = data.labels(D, E, rule)
    tok = data.tokens(D, E)
    at = lambda t: torch.zeros(B, 18, dtype=torch.bool, device=dev).index_fill_(1, torch.tensor([t], device=dev), True)
    names, fams, pops, labs = [], [], [], []

    def add(name, fam, pop, lab):                            # pop [B,18] bool, lab [B] or [B,18] bool
        lab = lab[:, None].expand(B, 18) if lab.dim() == 1 else lab
        names.append(name); fams.append(fam); pops.append(pop); labs.append(lab & pop)

    everywhere = torch.ones(B, 18, dtype=torch.bool, device=dev)
    for t in range(18):
        add(f"pos={t}", "ident", everywhere, at(t))
    for w in range(13):
        add(f"tok={w}", "ident", everywhere, tok == w)
    q_all = torch.zeros(B, 18, dtype=torch.bool, device=dev); q_all[:, 13:18] = True     # queries of digits 5..1
    e_all = torch.zeros(B, 18, dtype=torch.bool, device=dev); e_all[:, 6:11] = True
    for val in range(10):
        lab_q = torch.zeros(B, 18, dtype=torch.bool, device=dev); lab_e = lab_q.clone()
        for k in range(1, 6):
            hit = BA[:, k - 1] == val
            add(f"BA{k}={val}@q{k}", "BA", at(data.qpos(k)), hit)
            add(f"BA{k}={val}@e{k}", "BA", at(data.epos(k)), hit)
            lab_q[:, data.qpos(k)] = hit; lab_e[:, data.epos(k)] = hit
        add(f"BA={val}@q*", "BA", q_all, lab_q)
        add(f"BA={val}@e*", "BA", e_all, lab_e)
    # one-step carry: the digit pair below generates (seen from the query), or this pair generates (at e_k)
    q26 = torch.zeros(B, 18, dtype=torch.bool, device=dev); lab = q26.clone(); lab_e = q26.clone()
    for k in range(2, 7):
        add(f"G{k-1}@q{k}", "carry1", at(data.qpos(k)), G[:, k - 2] == 1)
        q26[:, data.qpos(k)] = True; lab[:, data.qpos(k)] = G[:, k - 2] == 1
    add("G@q*", "carry1", q26, lab)
    for k in range(1, 6):
        add(f"G{k}@e{k}", "carry1", at(data.epos(k)), G[:, k - 1] == 1)
        lab_e[:, data.epos(k)] = G[:, k - 1] == 1
    add("G@e*", "carry1", e_all, lab_e)
    # propagation: a carry arrives although the pair below does not generate (population: pair below does not generate)
    q36 = torch.zeros(B, 18, dtype=torch.bool, device=dev); lab = q36.clone()
    for k in range(3, 7):
        pop = at(data.qpos(k)) & (G[:, k - 2] == 0)[:, None]
        add(f"prop{k}@q{k}", "prop", pop, c[:, k] == 1)
        q36 |= pop; lab[:, data.qpos(k)] = c[:, k] == 1
    add("prop@q*", "prop", q36, lab)
    # the pair below sums to 9 (what propagation has to read)
    lab = torch.zeros(B, 18, dtype=torch.bool, device=dev)
    for k in range(2, 7):
        add(f"P{k-1}@q{k}", "nine_below", at(data.qpos(k)), Pp[:, k - 2] == 1)
        lab[:, data.qpos(k)] = Pp[:, k - 2] == 1
    add("P@q*", "nine_below", q26, lab)
    # the model's own answer digit
    for val in range(10):
        for k in range(1, 7):
            add(f"ans{k}={val}@q{k}", "answer", at(data.qpos(k)), Y[:, k] == val)
    pos = torch.stack([l.flatten() for l in labs], 1).float()
    neg = torch.stack([(p & ~l).flatten() for p, l in zip(pops, labs)], 1).float()
    return names, fams, pos, neg


def fvu_or_nan(x, xh):
    """FVU, or nan where the target has no variance (e.g. the first-layer attention input at the query tokens)."""
    den = (x - x.mean(0)).pow(2).sum()
    return float("nan") if den.item() < 1e-6 * x.numel() else ((x - xh).pow(2).sum() / den).item()


def gamma(family, group, shallow_prop):
    """Planted requirement: 1 must use, 0 must not, None not scored."""
    if family in ("ident", "BA", "answer"):
        return 1
    if family == "carry1":
        return 0 if group == "NOCARRY" else 1
    if family in ("prop", "nine_below"):
        return {"REF": 1, "NOCASC": 0, "NOCARRY": 0, "SHALLOW": shallow_prop}[group]
    return None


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
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    st, world, bus, gates, priv, comps = load_state(a.pop, f"{a.run}/state.pt", dev)
    S0, C, Cex = st["S0"], st["args"]["C"], st["args"]["Cex"]
    consensus = st["args"].get("consensus_gate", False)
    gen = torch.Generator(device=dev).manual_seed({"validation": 777, "confirmation": 888}[a.split])
    D, E = data.sample(a.n_inputs, a.split, gen, dev)
    x = data.tokens(D, E)
    A = a.n_inputs * 18
    isq = torch.zeros(a.n_inputs, 18, dtype=torch.bool, device=dev); isq[:, 12:18] = True
    isq = isq.flatten()
    stage0 = json.load(open(f"{a.pop}/stage0_report.json")) if os.path.exists(f"{a.pop}/stage0_report.json") else {}

    def run_model(n, xx, want_xy=False, edit=None):
        lg, res, xy = world.taps[n].run(xx, want_xy=want_xy, edit=edit)
        rt = {p: (res[p] - world.norm[(n, p)][0]) / world.norm[(n, p)][1] for p in SITES}
        return lg, rt, xy

    zbar = None
    if consensus:
        zbar = {p: 0 for p in SITES}
        for n in S0:
            _, rt, _ = run_model(n, x)
            for p in SITES:
                zbar[p] = zbar[p] + bus.z(n, p, rt[p]) / len(S0)

    summary = dict(split=a.split, S0=S0, late=st["late"], anc=st["anc"], cov=st["cov"], models={})
    names = fams = None
    fire_rate = torch.zeros(11, 2, C + Cex)                 # [n, site, feature]
    auroc = {}                                              # n -> [site, feature, cell]
    beta = {}                                               # n -> {matrix: [feature]}
    Gsave = {}                                              # (n, p) -> bool gates of shared features [A, C]
    zs0 = {}
    for n in world.models:
        tap = world.taps[n]
        lg, rt, xy = run_model(n, x, want_xy=True)
        g = P.binary_gates(bus, gates, priv, n, rt, zbar)
        own = data.by_position(data.labels(D, E, tap.rule))
        acc_clean = (lg[:, data.QUERY].argmax(-1) == own).float().mean().item()
        m = dict(group=tap.group, in_S0=n in S0, acc_clean=round(acc_clean, 4))
        nm, fm, pos, neg = cells(D, E, tap.rule)
        names, fams = nm, fm
        au = torch.zeros(2, C + Cex, len(nm))
        for si, p in enumerate(SITES):
            z = bus.z(n, p, rt[p])
            if n in S0:
                zs0[(n, p)] = z
            code = P.shared_code(bus, gates, n, p, rt[p], None if zbar is None else zbar[p])
            rh = bus.out(n, p, gates[p].dec(code))
            rp = priv.dec(n, p, priv.code(n, p, rt[p]))
            f_self = P.fvu(rt[p], bus.out(n, p, z)).item()
            f_dict = P.fvu(rt[p], rh).item()
            f_dict_q = fvu_or_nan(rt[p][isq], rh[isq])
            f_tot = P.fvu(rt[p], rh + rp).item()
            m[p] = dict(self_fvu=round(f_self, 4), dict_fvu=round(f_dict, 4), dict_fvu_query=round(f_dict_q, 4),
                        total_fvu=round(f_tot, 4), private_share=round((f_dict - f_tot) / max(1e-9, 1 - f_tot), 4),
                        l0_shared=round((code > 0).float().sum(1).mean().item(), 2),
                        l0_private=round(g[p][:, C:].sum(1).mean().item(), 2))
            fire_rate[n, si] = g[p].mean(0).cpu()
            tpr = (pos.T @ g[p]) / pos.sum(0).clamp_min(1)[:, None]
            fpr = (neg.T @ g[p]) / neg.sum(0).clamp_min(1)[:, None]
            au[si] = (0.5 * (1 + tpr - fpr)).T.cpu()
            Gsave[(n, p)] = g[p][:, :C].bool()
        auroc[n] = au
        # components: internal FVU per matrix, energy share beta, and the spliced-in replacement
        fv, fvq, bet = {}, {}, {}
        for j in tap.mats:
            p = P.SITE_OF[j[1]]
            xx, yy = xy[j]
            yh = comps.yhat(n, j, xx.float(), g[p])
            key = f"L{j[0]}.{j[1]}"
            fv[key] = round(P.fvu(yy.float(), yh).item(), 4); fvq[key] = round(fvu_or_nan(yy.float()[isq], yh[isq]), 4)
            k = f"{n}|{j[0]}|{j[1]}"
            bet[key] = ((((xx.float() @ comps.V[k].T) ** 2) * g[p]).mean(0) / yy.float().pow(2).sum(1).mean()).cpu()
        beta[n] = bet
        gB = {p: g[p].view(a.n_inputs, 18, -1) for p in SITES}

        def splice(j, inp, out, gB=gB, n=n):
            return comps.yhat(n, j, inp.float(), gB[P.SITE_OF[j[1]]]).to(out.dtype)
        lg2, _, _ = run_model(n, x, edit=splice)
        m["int_fvu"], m["int_fvu_query"] = fv, fvq
        vals = sorted(v_ for v_ in fvq.values() if v_ == v_)
        m["int_fvu_query_median"] = vals[len(vals) // 2]
        m["acc_all_matrices_replaced"] = round((lg2[:, data.QUERY].argmax(-1) == own).float().mean().item(), 4)
        summary["models"][n] = m
        print(f"model {n:2d} {tap.group:8s} acc {acc_clean:.4f} -> replaced {m['acc_all_matrices_replaced']:.4f} | "
              + " | ".join(f"{p} self {m[p]['self_fvu']:.3f} dict {m[p]['dict_fvu']:.3f} (query {m[p]['dict_fvu_query']:.3f}) +private {m[p]['total_fvu']:.3f} L0 {m[p]['l0_shared']}" for p in SITES)
              + f" | internal FVU median (query) {m['int_fvu_query_median']:.3f}", flush=True)
        del xy

    # cross reconstruction against the initial models, next to its ridge floor
    for n in world.models:
        _, rt, _ = run_model(n, x)
        for p in SITES:
            cr = [P.fvu(rt[p], bus.out(n, p, zs0[(mm, p)])).item() for mm in S0 if mm != n]
            fl = [st["ridge"][f"{n}<-{mm}"][p] for mm in S0 if mm != n]
            summary["models"][n][p]["cross_fvu"] = round(sum(cr) / len(cr), 4)
            summary["models"][n][p]["ridge_floor"] = round(sum(fl) / len(fl), 4)

    # gate health (firing mass of shared features, pooled over the initial models)
    health = {}
    for si, p in enumerate(SITES):
        f = fire_rate[S0, si, :C].sum(0)
        q = f / f.sum().clamp_min(1e-12)
        ent = -(q[q > 0] * q[q > 0].log()).sum()
        srt = q.sort(descending=True).values
        health[p] = dict(effective_size=round(ent.exp().item(), 1), alive=int((f > 0).sum()),
                         top1pct_share=round(srt[:max(1, C // 100)].sum().item(), 3), top10pct_share=round(srt[:C // 10].sum().item(), 3))
    summary["gate_health"] = health

    # labels: best cell over models; fire-level presence = the gate of model n tracks that cell
    AU = torch.stack([auroc[n] for n in world.models])     # [10, site, feature, cell]
    best_over_models = AU[:, :, :C].max(0).values           # [site, C, cell]
    lab_auroc, lab_cell = best_over_models.max(-1)          # [site, C]
    labelled = lab_auroc >= 0.9
    fire = torch.zeros(2, C, 11)
    for ni, n in enumerate(world.models):
        fire[:, :, n] = AU[ni, :, :C].gather(-1, lab_cell[..., None]).squeeze(-1)
    fam_of = [[fams[int(lab_cell[si, i])] if labelled[si, i] else None for i in range(C)] for si in range(2)]
    # write level: decoder share of feature i in model n
    write = torch.zeros(2, C, 11)
    for si, p in enumerate(SITES):
        for n in world.models:
            write[si, :, n] = ((bus.dec[f"{n}|{p}"] @ gates[p].Wd).norm(dim=0) / world.taps[n].dim ** 0.5).cpu()
    write = write / write.sum(-1, keepdim=True).clamp_min(1e-12)
    # agreement of gates between models on the same anchors, with a shuffled-input null
    perm = torch.randperm(a.n_inputs, generator=torch.Generator().manual_seed(5)).to(dev)
    jac, jac_null = torch.zeros(2, C, 11, 11), torch.zeros(2, C, 11, 11)
    for si, p in enumerate(SITES):
        for n in world.models:
            gn = Gsave[(n, p)].float()
            for mm in world.models:
                if mm <= n:
                    continue
                gm = Gsave[(mm, p)].float()
                gs = gm.view(a.n_inputs, 18, C)[perm].reshape(A, C)
                inter, inter0 = (gn * gm).sum(0), (gn * gs).sum(0)
                un = gn.sum(0) + gm.sum(0)
                jac[si, :, n, mm] = (inter / (un - inter).clamp_min(1)).cpu(); jac_null[si, :, n, mm] = (inter0 / (un - inter0).clamp_min(1)).cpu()

    # ---- post-hoc measures added after run 1 (not part of the pre-declared rules) ----
    groups_of = {n: world.taps[n].group for n in world.models}
    sh0 = {}
    for n in world.models:
        s0r = stage0.get(str(n), {}).get("sensitivity_by_lookahead")
        if groups_of[n] == "SHALLOW" and s0r:
            sh0[n] = 1 if min(s0r[1:3]) > 0.9 else (0 if sum(s0r[1:]) / 4 < 0.1 else None)
    AUs = AU[:, :, :C]                                      # [10, site, C, cell]
    tok_cells = [c for c, nm_ in enumerate(names) if nm_.startswith("tok=")]
    tmin = AUs[:, 0][:, :, tok_cells].min(0).values.max(0).values      # one PRE feature per token: its worst AUROC over the ten models
    summary["posthoc_token_control_PRE"] = dict(mean_worst_model_auroc=round(tmin.mean().item(), 3),
                                                tokens_at_least_0p9=int((tmin >= 0.9).sum()), n_tokens=len(tok_cells))
    var_rows = []
    for c, (nm_, fam) in enumerate(zip(names, fams)):
        req = [k for k, n in enumerate(world.models) if gamma(fam, groups_of[n], sh0.get(n)) == 1]
        non = [k for k, n in enumerate(world.models) if gamma(fam, groups_of[n], sh0.get(n)) == 0]
        if not req:
            continue
        worst = AUs[req][:, :, :, c].min(0).values          # [site, C] worst AUROC over the models that must use it
        best, flat = worst.flatten().max(0)
        si_, i_ = int(flat) // C, int(flat) % C
        var_rows.append(dict(cell=nm_, family=fam, site=SITES[si_], i=i_, shared_score=round(best.item(), 3),
                             auroc={world.models[k]: round(AUs[k, si_, i_, c].item(), 3) for k in range(len(world.models))},
                             required=[world.models[k] for k in req], not_required=[world.models[k] for k in non]))
    by_fam = {}
    for r in var_rows:
        t = by_fam.setdefault(r["family"], dict(n=0, shared_ge_0p9=0, score=0.0))
        t["n"] += 1; t["shared_ge_0p9"] += r["shared_score"] >= 0.9; t["score"] += r["shared_score"]
    for t in by_fam.values():
        t["score"] = round(t["score"] / t["n"], 3)
    summary["posthoc_variables"] = by_fam
    print("post hoc | token control at PRE:", summary["posthoc_token_control_PRE"], "| variables with one feature tracked by every required model:",
          {f: f"{t['shared_ge_0p9']}/{t['n']} (mean {t['score']})" for f, t in by_fam.items()}, flush=True)

    out = dict(names=names, fams=fams, fire_rate=fire_rate, auroc_label=lab_auroc, label_cell=lab_cell, labelled=labelled,
               auroc_all=AUs.half(), var_rows=var_rows,
               fire=fire, write=write, jaccard=jac, jaccard_null=jac_null, beta=beta)
    fam_counts = {}
    for si in range(2):
        for i in range(C):
            fam_counts[fam_of[si][i] or "unlabelled"] = fam_counts.get(fam_of[si][i] or "unlabelled", 0) + 1
    summary["label_counts"] = fam_counts
    print("labels:", fam_counts, "| gate health:", health, flush=True)

    # ------------------------------------------------------------------ use level: removal test with two controls
    if not a.skip_use:
        nu = min(a.n_use, a.n_inputs)
        xu, Du, Eu = x[:nu], D[:nu], E[:nu]
        kappa = torch.full((2, C, 11), float("nan")); k_learn = kappa.clone(); k_rand = kappa.clone()
        lo_learn = kappa.clone(); lo_rand = kappa.clone(); n_in = torch.zeros(2, C, 11); flips = kappa.clone()
        kdigit = torch.full((2, C, 11, 6), float("nan")); clean_margin = {}
        rg = torch.Generator(device=dev).manual_seed(31)

        def margins(lg):
            q = lg[:, data.QUERY, :10].float()
            return q

        for n in world.models:
            tap = world.taps[n]
            lg, rt, _ = run_model(n, xu)
            q0 = margins(lg); ans = q0.argmax(-1, keepdim=True)

            def margin(q):
                top = q.gather(-1, ans).squeeze(-1)
                other = q.masked_fill(torch.zeros_like(q, dtype=torch.bool).scatter(-1, ans, True), float("-inf")).max(-1).values
                return top - other                           # [B, 6]
            m0 = margin(q0); clean_margin[n] = m0.mean().item()
            g = P.binary_gates(bus, gates, priv, n, rt, None if zbar is None else {p: zbar[p][:nu * 18] for p in SITES})
            Un = {j: comps.unit_u(f"{n}|{j[0]}|{j[1]}") for j in tap.mats}
            Vn = {j: comps.V[f"{n}|{j[0]}|{j[1]}"] for j in tap.mats}
            xi = {j: torch.nn.functional.normalize(torch.randn(Un[j].shape[1], generator=rg, device=dev), dim=0) for j in tap.mats}
            floor = (margin(margins(run_model(n, xu, edit=lambda j, inp, out: out - 0.0 * out)[0])) - m0).abs().max().item()
            for si, p in enumerate(SITES):
                gp = g[p].view(nu, 18, -1)[:, :, :C]         # shared features only
                fired_in = gp.any(1)                         # [B, C]
                cnt = fired_in.sum(0)
                rate = gp.float().mean((0, 1))
                alive = (cnt >= a.min_fire_inputs).nonzero().flatten().tolist()
                n_in[si, :, n] = cnt.cpu()
                for i in alive:
                    others = [o for o in alive if o != i]
                    ic = min(others, key=lambda o: abs(rate[o].item() - rate[i].item())) if others else i
                    gi = gp[:, :, i].float()[..., None]      # [B, 18, 1]

                    def e_feat(j, inp, out, i=i):
                        if P.SITE_OF[j[1]] != p: return None
                        return out - (gi * (inp.float() @ Vn[j][i])[..., None] * Un[j][i]).to(out.dtype)

                    def e_learn(j, inp, out, ic=ic):
                        if P.SITE_OF[j[1]] != p: return None
                        return out - (gi * (inp.float() @ Vn[j][ic])[..., None] * Un[j][ic]).to(out.dtype)

                    def e_rand(j, inp, out, i=i):
                        if P.SITE_OF[j[1]] != p: return None
                        return out - (gi * (inp.float() @ Vn[j][i]).abs()[..., None] * xi[j]).to(out.dtype)
                    sel = fired_in[:, i]
                    d = {}
                    for nm_, ed in (("f", e_feat), ("l", e_learn), ("r", e_rand)):
                        d[nm_] = (m0 - margin(margins(run_model(n, xu, edit=ed)[0])))[sel]      # [n_sel, 6] margin drop
                    per = {k_: v_.mean(1) for k_, v_ in d.items()}
                    kappa[si, i, n] = per["f"].mean().item(); k_learn[si, i, n] = per["l"].mean().item(); k_rand[si, i, n] = per["r"].mean().item()
                    kdigit[si, i, n] = d["f"].mean(0).cpu()
                    for nm_, store in (("l", lo_learn), ("r", lo_rand)):
                        diff = per["f"] - per[nm_]
                        store[si, i, n] = (diff.mean() - 2.58 * diff.std() / max(1, len(diff)) ** 0.5).item()
                    flips[si, i, n] = (d["f"] > m0[sel]).float().mean().item()      # margin driven below zero: answer changes
            summary["models"][n]["clean_margin"] = round(clean_margin[n], 3)
            summary["models"][n]["numerical_floor"] = floor
            print(f"use test model {n:2d}: clean margin {clean_margin[n]:.2f}, floor {floor:.2e}, features tested "
                  f"{int((~kappa[:, :, n].isnan()).sum())}", flush=True)
        floors = torch.tensor([0.0] + [max(1e-6, summary["models"][n]["numerical_floor"]) for n in world.models])
        used = (lo_learn > 0) & (lo_rand > 0) & (kappa >= 10 * floors)
        out.update(kappa=kappa, kappa_learned=k_learn, kappa_random=k_rand, lo_learned=lo_learn, lo_random=lo_rand,
                   used=used, n_inputs_fired=n_in, flips=flips, kappa_by_digit=kdigit)
        # score against the planted requirement matrix
        rows = []
        sh = {}
        for n in world.models:
            s0r = stage0.get(str(n), {}).get("sensitivity_by_lookahead")
            if world.taps[n].group == "SHALLOW" and s0r:
                mean_r = sum(s0r[1:]) / len(s0r[1:])
                sh[n] = 1 if min(s0r[1:3]) > 0.9 else (0 if mean_r < 0.1 else None)
        for si in range(2):
            for i in range(C):
                fam = fam_of[si][i]
                if fam is None:
                    continue
                for n in world.models:
                    gm_ = gamma(fam, world.taps[n].group, sh.get(n))
                    kap = kappa[si, i, n].item()
                    rows.append(dict(site=SITES[si], i=i, n=n, family=fam, cell=names[int(lab_cell[si, i])], gamma=gm_,
                                     fire=round(fire[si, i, n].item(), 3), write=round(write[si, i, n].item(), 4),
                                     kappa=None if kap != kap else round(kap, 4),
                                     kappa_rel=0.0 if kap != kap else round(kap / clean_margin[n], 5),
                                     used=bool(used[si, i, n])))
        pos_s = torch.tensor([r["kappa_rel"] for r in rows if r["gamma"] == 1]); neg_s = torch.tensor([r["kappa_rel"] for r in rows if r["gamma"] == 0])
        au_use = ((pos_s[:, None] > neg_s[None]).float().mean() + 0.5 * (pos_s[:, None] == neg_s[None]).float().mean()).item() if len(pos_s) and len(neg_s) else None
        pf = torch.tensor([r["fire"] for r in rows if r["gamma"] == 1]); nf = torch.tensor([r["fire"] for r in rows if r["gamma"] == 0])
        au_fire = ((pf[:, None] > nf[None]).float().mean() + 0.5 * (pf[:, None] == nf[None]).float().mean()).item() if len(pf) and len(nf) else None
        table = {}
        for r in rows:
            g_ = world.taps[r["n"]].group
            t = table.setdefault(r["family"], {}).setdefault(g_, dict(n=0, fire=0, used=0))
            t["n"] += 1; t["fire"] += r["fire"] >= 0.9; t["used"] += r["used"]
        ident = [(si, i) for si in range(2) for i in range(C) if fam_of[si][i] == "ident"]
        ident_all = sum(bool((fire[si, i, 1:] >= 0.9).all()) for si, i in ident) / max(1, len(ident))
        negs = [r for r in rows if r["gamma"] == 0]
        summary["Q1"] = dict(a_ident_in_all_ten=round(ident_all, 3), n_ident=len(ident), b_auroc_use_vs_gamma=au_use,
                             fire_auroc_vs_gamma=au_fire, c_negative_used_rate=round(sum(r["used"] for r in negs) / max(1, len(negs)), 4),
                             n_negative=len(negs), n_positive=len(pos_s), by_family_group=table)
        out["rows"] = rows
        use_tab = {}
        for r in var_rows:
            if r["shared_score"] < 0.9:
                continue
            si_ = SITES.index(r["site"])
            for n in world.models:
                kap = kappa[si_, r["i"], n].item()
                key = ("must" if n in r["required"] else ("must_not" if n in r["not_required"] else "unscored"))
                t = use_tab.setdefault(r["family"], {}).setdefault(key, dict(n=0, used=0, kappa_rel=0.0))
                t["n"] += 1; t["used"] += bool(used[si_, r["i"], n]); t["kappa_rel"] += 0.0 if kap != kap else kap / clean_margin[n]
        for fam, tk in use_tab.items():
            for t in tk.values():
                t["kappa_rel"] = round(t["kappa_rel"] / max(1, t["n"]), 4)
        summary["posthoc_variable_use"] = use_tab
        print("post hoc | removal test on the per-variable shared features:", json.dumps(use_tab), flush=True)
        print("Q1:", json.dumps({k: v for k, v in summary["Q1"].items() if k != "by_family_group"}), flush=True)
        for fam, tg in table.items():
            print(f"  {fam:11s} " + "  ".join(f"{g_}: fire {t['fire']}/{t['n']} used {t['used']}/{t['n']}" for g_, t in tg.items()), flush=True)

    torch.save(out, f"{a.run}/eval_{a.split}.pt")
    json.dump(summary, open(f"{a.run}/summary_{a.split}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
