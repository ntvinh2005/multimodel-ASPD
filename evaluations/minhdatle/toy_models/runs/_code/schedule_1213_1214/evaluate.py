"""Measurements for one trained state of design 2 (one shared on/off pattern for all models).

The pattern is computed once per anchor from the initial models and is the same for every model, so a feature
is labelled once (from exact task variables), and what can differ between models is measured per model:
  read  : can the feature be read linearly from this model's own state (held-out AUROC of a ridge probe)
  write : how much of this model's state the feature explains (rise of its FVU when the feature is dropped)
  use   : does removing the feature's rank-one components from the real model hurt its answer more than two controls
Only `use` is scored against the planted table. Also: rules R1-R3 and the dictionary-collapse numbers.
The components are scored twice: under the frozen threshold (what every other measure uses) and under BatchTopK
over pools of the training size (what v3.1 uses, and what the `together` schedule trained them on).
"""
import argparse, json, os
import torch
import data, model as M
import pipeline as P

SITES = P.SITES
CARRY_FAMILIES = ("carry1", "prop", "nine_below")


def load_state(pop, state_path, dev):
    st = torch.load(state_path, map_location="cpu", weights_only=False)
    if st.get("design") != "shared_pattern_v2":
        raise SystemExit("this state was written by design 1: evaluate it with code/v1/evaluate.py")
    world = P.World(pop, dev)
    world.norm = {(int(k.split("|")[0]), k.split("|")[1]): (mu.to(dev), s.to(dev)) for k, (mu, s) in st["norm"].items()}
    enc, dec, comps = P.build(st["args"], st["S0"], world, dev)
    enc.load_state_dict(st["enc"]); dec.load_state_dict(st["dec"]); comps.load_state_dict(st["comps"])
    for mod in (enc, dec, comps):
        mod.requires_grad_(False)
    return st, world, enc, dec, comps


def cells(Dg, Eg):
    """Exact task variables as (population, label) pairs over anchors [B*18]. They depend on the input only, so one
    set serves the shared pattern. -> names, families, pos [A, n_cells], neg [A, n_cells] (float).
    No position cells: these models use rotary positions, so position is not linearly present in the residual."""
    B, dev = Dg.shape[0], Dg.device
    v = data.variables(Dg, Eg)
    BA, G, Pp, c = v["BA"], v["G"], v["P"], v["c"]
    Y = data.labels(Dg, Eg, "sum")
    tok = data.tokens(Dg, Eg)
    at = lambda t: torch.zeros(B, 18, dtype=torch.bool, device=dev).index_fill_(1, torch.tensor([t], device=dev), True)
    zeros = lambda: torch.zeros(B, 18, dtype=torch.bool, device=dev)
    names, fams, pops, labs = [], [], [], []

    def add(name, fam, pop, lab):                            # pop [B,18] bool, lab [B] or [B,18] bool
        lab = lab[:, None].expand(B, 18) if lab.dim() == 1 else lab
        names.append(name); fams.append(fam); pops.append(pop); labs.append(lab & pop)

    everywhere = torch.ones(B, 18, dtype=torch.bool, device=dev)
    for w in range(13):
        add(f"tok={w}", "token", everywhere, tok == w)
    q_all = zeros(); q_all[:, 13:18] = True                 # queries of digits 5..1
    e_all = zeros(); e_all[:, 6:11] = True
    for val in range(10):
        lab_q, lab_e = zeros(), zeros()
        for k in range(1, 6):
            hit = BA[:, k - 1] == val
            add(f"BA{k}={val}@q{k}", "BA", at(data.qpos(k)), hit)
            add(f"BA{k}={val}@e{k}", "BA", at(data.epos(k)), hit)
            lab_q[:, data.qpos(k)] = hit; lab_e[:, data.epos(k)] = hit
        add(f"BA={val}@q*", "BA", q_all, lab_q)
        add(f"BA={val}@e*", "BA", e_all, lab_e)
    # one-step carry: the digit pair below generates (seen from the query), or this pair generates (at e_k)
    q26, lab, lab_e = zeros(), zeros(), zeros()
    for k in range(2, 7):
        add(f"G{k-1}@q{k}", "carry1", at(data.qpos(k)), G[:, k - 2] == 1)
        q26[:, data.qpos(k)] = True; lab[:, data.qpos(k)] = G[:, k - 2] == 1
    add("G@q*", "carry1", q26, lab)
    for k in range(1, 6):
        add(f"G{k}@e{k}", "carry1", at(data.epos(k)), G[:, k - 1] == 1)
        lab_e[:, data.epos(k)] = G[:, k - 1] == 1
    add("G@e*", "carry1", e_all, lab_e)
    # propagation: a carry arrives although the pair below does not generate (population: pair below does not generate)
    q36, lab = zeros(), zeros()
    for k in range(3, 7):
        pop = at(data.qpos(k)) & (G[:, k - 2] == 0)[:, None]
        add(f"prop{k}@q{k}", "prop", pop, c[:, k] == 1)
        q36 |= pop; lab[:, data.qpos(k)] = c[:, k] == 1
    add("prop@q*", "prop", q36, lab)
    # the pair below sums to 9 (what propagation has to read)
    lab = zeros()
    for k in range(2, 7):
        add(f"P{k-1}@q{k}", "nine_below", at(data.qpos(k)), Pp[:, k - 2] == 1)
        lab[:, data.qpos(k)] = Pp[:, k - 2] == 1
    add("P@q*", "nine_below", q26, lab)
    # the true answer digit
    qs = zeros(); qs[:, 12:18] = True
    for val in range(10):
        lab = zeros()
        for k in range(1, 7):
            add(f"ans{k}={val}@q{k}", "answer", at(data.qpos(k)), Y[:, k] == val)
            lab[:, data.qpos(k)] = Y[:, k] == val
        add(f"ans={val}@q*", "answer", qs, lab)
    pos = torch.stack([l.flatten() for l in labs], 1).float()
    neg = torch.stack([(p & ~l).flatten() for p, l in zip(pops, labs)], 1).float()
    return names, fams, pos, neg


def gamma(family, rule, measured=False, measured_prop=None):
    """Planted requirement, set by the model's label rule: 1 must use, 0 must not, None not scored.
    `measured`: pop_v1's one-layer group, whose use of the cascade is taken from Stage 0 (measured_prop)."""
    if family in ("token", "BA"):
        return 1
    if family == "carry1":
        return 0 if rule == "nocarry" else 1
    if family in ("prop", "nine_below"):
        return measured_prop if measured else {"sum": 1, "onestep": 0, "nocarry": 0}[rule]
    if family == "answer":                                   # the true-sum digit: the wrong-rule models agree with it only in part
        return 1 if rule == "sum" else None
    return None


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


def read_score(r, gb):
    """Held-out AUROC of a ridge probe from this model's own state to each feature of the shared pattern. -> [C]"""
    A = r.shape[0]
    tr = (torch.arange(A, device=r.device) // 18) % 2 == 0   # inputs with an even index train the probe
    X = torch.cat([r, torch.ones(A, 1, device=r.device)], 1).double()
    xx = X[tr].T @ X[tr]
    W = torch.linalg.solve(xx + 1e-3 * xx.diagonal().mean() * torch.eye(len(xx), device=r.device, dtype=xx.dtype), X[tr].T @ gb[tr].double())
    return auroc_cols((X[~tr] @ W).float(), gb[~tr])


def write_share(r, rh, g, W, d):
    """Rise of this model's FVU (mean over layers) when feature i alone is dropped from the code. -> [C]"""
    L, out = r.shape[1] // d, 0.0
    for l in range(L):
        sl = slice(l * d, (l + 1) * d)
        e, Wl = r[:, sl] - rh[:, sl], W[sl]
        dsse = 2 * (g * (e @ Wl)).sum(0) + g.pow(2).sum(0) * Wl.pow(2).sum(0)
        out = out + dsse / (r[:, sl] - r[:, sl].mean(0)).pow(2).sum().clamp_min(1e-12)
    return out / L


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
    st, world, enc, dec, comps = load_state(a.pop, f"{a.run}/state.pt", dev)
    S0, C, K = st["S0"], st["args"]["C"], st["args"]["K"]
    NM = max(world.models) + 1                               # per-model tensors are indexed by the model number
    pool = st["args"]["B"]                                   # inputs per training pool
    # seeds differ from the ones design 1 was scored with, so these inputs were never looked at
    gen = torch.Generator(device=dev).manual_seed({"validation": 7771, "confirmation": 8881}[a.split])
    Dg, Eg = data.sample(a.n_inputs, a.split, gen, dev)
    x = data.tokens(Dg, Eg)
    A = a.n_inputs * 18
    pos18 = torch.arange(18, device=dev).repeat(a.n_inputs)
    isq = pos18 >= 12
    kind = {"operand digit": (pos18 < 5) | ((pos18 > 5) & (pos18 < 11)), "'+' and '='": (pos18 == 5) | (pos18 == 11), "query '?'": isq}
    stage0 = json.load(open(f"{a.pop}/stage0_report.json")) if os.path.exists(f"{a.pop}/stage0_report.json") else {}

    def run_model(n, xx, want_xy=False, edit=None):
        """-> logits, encoder inputs rt, reconstruction targets tg (v3.1: unit length per anchor and layer), xy."""
        lg, res, xy = world.taps[n].run(xx, want_xy=want_xy, edit=edit)
        rt = {p: (res[p] - world.norm[(n, p)][0]) / world.norm[(n, p)][1] for p in SITES}
        return lg, rt, {p: world.target(res[p], world.taps[n].d) for p in SITES}, xy

    # ------------------------------------------------------------------ the shared pattern, from the initial models
    parts, pparts = {p: [] for p in SITES}, {p: [] for p in SITES}
    for i in range(0, a.n_inputs, pool):
        rt0 = {n: run_model(n, x[i:i + pool])[1] for n in S0}
        for p in SITES:
            s = enc[p].scores({n: rt0[n][p] for n in S0})
            parts[p].append(s * (s > enc[p].theta))         # the frozen threshold: used everywhere below
            pparts[p].append(P.batch_topk(s, K)[0] > 0)     # BatchTopK over a pool of the training size
    code = {p: torch.cat(parts[p]) for p in SITES}          # [A, C], the same for every model
    gb = {p: code[p] > 0 for p in SITES}
    gf = {p: gb[p].float() for p in SITES}
    gpf = {p: torch.cat(pparts[p]).float() for p in SITES}
    del parts, pparts, rt0, s

    # ------------------------------------------------------------------ dictionary health and collapse numbers
    summary = dict(design="shared_pattern_v2", split=a.split, S0=S0, late=st["late"], anc=st["anc"], cov=st["cov"], models={})
    health = {}
    hg = torch.Generator(device="cpu").manual_seed(3)
    for p in SITES:
        cnt = gb[p].sum(0).double()
        q = cnt / cnt.sum().clamp_min(1e-12)
        srt = q.sort(descending=True).values
        l0 = gf[p].sum(1)
        hashes = torch.stack([(gb[p].long() * torch.randint(1, 2 ** 40, (C,), generator=hg).to(dev)).sum(1) for _ in range(2)], 1)
        h = dict(theta=round(enc[p].theta.item(), 4), alive=int((cnt > 0).sum()), dead=int((cnt == 0).sum()),
                 effective_size=round((-(q[q > 0] * q[q > 0].log()).sum()).exp().item(), 1),
                 top1pct_share=round(srt[:max(1, C // 100)].sum().item(), 3), top10pct_share=round(srt[:C // 10].sum().item(), 3),
                 active_per_anchor=round(l0.mean().item(), 2), active_min=int(l0.min()), active_max=int(l0.max()),
                 anchors_with_nothing_active=round((l0 == 0).float().mean().item(), 4),
                 active_by_token={k: round(l0[m].mean().item(), 2) for k, m in kind.items()},
                 on_at_90pct_of_query_anchors=int((gf[p][isq].mean(0) >= 0.9).sum()),
                 on_at_25pct_of_all_anchors=int((gf[p].mean(0) >= 0.25).sum()),
                 distinct_patterns=int(torch.unique(hashes, dim=0).shape[0]), anchors=A)
        h["R2_pass"] = bool(h["effective_size"] >= C / 8 and h["top1pct_share"] <= 0.5 and h["top10pct_share"] <= 0.8
                            and K / 2 <= h["active_per_anchor"] <= 2 * K)
        h["agreement_with_pool_gate"] = round(((gf[p] * gpf[p]).sum() / ((gf[p] + gpf[p]) > 0).float().sum().clamp_min(1)).item(), 4)
        health[p] = h
        print(f"health {p}: {json.dumps(h)}", flush=True)
    summary["health"] = health

    # ------------------------------------------------------------------ labels from the shared pattern
    names, fams, pos, neg = cells(Dg, Eg)
    au = torch.stack([(0.5 * (1 + (pos.T @ gf[p]) / pos.sum(0).clamp_min(1)[:, None] - (neg.T @ gf[p]) / neg.sum(0).clamp_min(1)[:, None])).T for p in SITES])
    lab_auroc, lab_cell = au.max(-1)                        # [site, C]
    labelled = (lab_auroc >= 0.9).cpu()
    fam_of = [[fams[int(lab_cell[si, i])] if labelled[si, i] else None for i in range(C)] for si in range(2)]
    best_per_cell = au.flatten(0, 1).max(0).values          # for every cell: its best feature at either site
    fam_cov = {}
    for cidx, f in enumerate(fams):
        t = fam_cov.setdefault(f, dict(cells=0, with_feature=0))
        t["cells"] += 1; t["with_feature"] += int(best_per_cell[cidx] >= 0.9)
    fam_counts = {}
    for si in range(2):
        for i in range(C):
            fam_counts[fam_of[si][i] or "unlabelled"] = fam_counts.get(fam_of[si][i] or "unlabelled", 0) + 1
    summary["label_counts"], summary["cells_with_a_feature"] = fam_counts, fam_cov
    print("labels:", fam_counts, "| cells that have a feature (AUROC >= 0.9):", fam_cov, flush=True)

    # ------------------------------------------------------------------ per model: reconstruction, read, write, components
    read = torch.full((2, C, NM), float("nan")); write = torch.zeros(2, C, NM); beta = {}
    for n in world.models:
        tap = world.taps[n]
        D = tap.d
        lg, rt, tg, xy = run_model(n, x, want_xy=True)
        own = data.by_position(data.labels(Dg, Eg, tap.rule))
        acc_clean = (lg[:, data.QUERY].argmax(-1) == own).float().mean().item()
        m = dict(group=tap.group, rule=tap.rule, arch=M.arch(tap.spec), in_S0=n in S0, acc_clean=round(acc_clean, 4))
        for si, p in enumerate(SITES):
            rh = dec.out(n, p, code[p])
            by_l = [P.fvu(tg[p][:, l * D:(l + 1) * D], rh[:, l * D:(l + 1) * D]).item() for l in range(tap.L)]
            by_lq = [fvu_or_nan(tg[p][isq][:, l * D:(l + 1) * D], rh[isq][:, l * D:(l + 1) * D]) for l in range(tap.L)]
            okq = [v for v in by_lq if v == v]
            m[p] = dict(act_fvu=round(sum(by_l) / len(by_l), 4), act_fvu_by_layer=[round(v, 4) for v in by_l],
                        act_fvu_query_by_layer=[round(v, 4) for v in by_lq], act_fvu_query_worst=round(max(okq), 4) if okq else None)
            write[si, :, n] = write_share(tg[p], rh, code[p], dec.W[f"{n}|{p}"], D).cpu()
            read[si, :, n] = read_score(rt[p], gb[p]).cpu()
        fv, fvq, fvq_pool, bet = {}, {}, [], {}
        for j in tap.mats:
            p = P.SITE_OF[j[1]]
            xx, yy = xy[j]
            yh = comps.yhat(n, j, xx.float(), gf[p])
            key = f"L{j[0]}.{j[1]}"
            fv[key] = round(P.fvu(yy.float(), yh).item(), 4); fvq[key] = round(fvu_or_nan(yy.float()[isq], yh[isq]), 4)
            fvq_pool.append(fvu_or_nan(yy.float()[isq], comps.yhat(n, j, xx.float(), gpf[p])[isq]))
            bet[key] = ((((xx.float() @ comps.V[f"{n}|{j[0]}|{j[1]}"].T) ** 2) * gf[p]).mean(0) / yy.float().pow(2).sum(1).mean()).cpu()
        beta[n] = bet
        gB = {p: gf[p].view(a.n_inputs, 18, C) for p in SITES}

        def splice(j, inp, out, gB=gB, n=n):
            return comps.yhat(n, j, inp.float(), gB[P.SITE_OF[j[1]]]).to(out.dtype)
        lg2 = run_model(n, x, edit=splice)[0]
        gB = {p: gpf[p].view(a.n_inputs, 18, C) for p in SITES}
        lg3 = run_model(n, x, edit=lambda j, inp, out, gB=gB, n=n: comps.yhat(n, j, inp.float(), gB[P.SITE_OF[j[1]]]).to(out.dtype))[0]
        vals = sorted(v_ for v_ in fvq.values() if v_ == v_)
        valp = sorted(v_ for v_ in fvq_pool if v_ == v_)
        m.update(int_fvu=fv, int_fvu_query=fvq, int_fvu_query_median=vals[len(vals) // 2],
                 acc_all_matrices_replaced=round((lg2[:, data.QUERY].argmax(-1) == own).float().mean().item(), 4),
                 int_fvu_query_median_pool_gate=round(valp[len(valp) // 2], 4),
                 acc_all_matrices_replaced_pool_gate=round((lg3[:, data.QUERY].argmax(-1) == own).float().mean().item(), 4))
        summary["models"][n] = m
        print(f"model {n:2d} {tap.group:8s} {M.arch(tap.spec):22s} {'S0  ' if n in S0 else 'late'} acc {acc_clean:.4f} -> replaced {m['acc_all_matrices_replaced']:.4f}"
              f" (pool gate {m['acc_all_matrices_replaced_pool_gate']:.4f}) | "
              + " | ".join(f"{p} FVU {m[p]['act_fvu']:.3f} by layer {m[p]['act_fvu_by_layer']} query {m[p]['act_fvu_query_by_layer']}" for p in SITES)
              + f" | internal FVU median (query) {m['int_fvu_query_median']:.3f} (pool gate {m['int_fvu_query_median_pool_gate']:.3f})", flush=True)
        del xy

    ini = [summary["models"][n] for n in S0]
    summary["rules"] = dict(
        R1_dictionary=bool(all(max(m[p]["act_fvu_by_layer"]) <= 0.10 and (m[p]["act_fvu_query_worst"] or 0) <= 0.20 for m in ini for p in SITES)),
        R2_health=bool(all(health[p]["R2_pass"] for p in SITES)),
        R3_components=bool(all(m["int_fvu_query_median"] <= 0.15 and m["acc_all_matrices_replaced"] >= 0.95 * m["acc_clean"] for m in summary["models"].values())))
    print("rules:", summary["rules"], flush=True)

    out = dict(names=names, fams=fams, auroc_label=lab_auroc.cpu(), label_cell=lab_cell.cpu(), labelled=labelled, auroc_cells=au.half().cpu(),
               fire_rate={p: gf[p].mean(0).cpu() for p in SITES}, read=read, write=write, beta=beta)

    # ------------------------------------------------------------------ use: removal test with two controls
    if not a.skip_use:
        nu = min(a.n_use, a.n_inputs)
        xu = x[:nu]
        kappa = torch.full((2, C, NM), float("nan")); k_learn = kappa.clone(); k_rand = kappa.clone()
        lo_learn = kappa.clone(); lo_rand = kappa.clone(); flips = kappa.clone()
        kdigit = torch.full((2, C, NM, 6), float("nan")); clean_margin = {}
        rg = torch.Generator(device=dev).manual_seed(31)
        gu = {p: gb[p].view(a.n_inputs, 18, C)[:nu] for p in SITES}
        tested = {}
        for si, p in enumerate(SITES):
            cnt = gu[p].any(1).sum(0)
            tested[p] = (cnt >= a.min_fire_inputs).nonzero().flatten().tolist()
        for n in world.models:
            tap = world.taps[n]
            lg = run_model(n, xu)[0]
            q0 = lg[:, data.QUERY, :10].float(); ans = q0.argmax(-1, keepdim=True)

            def margin(lg_):
                q = lg_[:, data.QUERY, :10].float()
                top = q.gather(-1, ans).squeeze(-1)
                other = q.masked_fill(torch.zeros_like(q, dtype=torch.bool).scatter(-1, ans, True), float("-inf")).max(-1).values
                return top - other                           # [B, 6]
            m0 = margin(lg); clean_margin[n] = m0.mean().item()
            Un = {j: comps.unit_u(f"{n}|{j[0]}|{j[1]}") for j in tap.mats}
            Vn = {j: comps.V[f"{n}|{j[0]}|{j[1]}"] for j in tap.mats}
            xi = {j: torch.nn.functional.normalize(torch.randn(Un[j].shape[1], generator=rg, device=dev), dim=0) for j in tap.mats}
            floor = (margin(run_model(n, xu, edit=lambda j, inp, out: out - 0.0 * out)[0]) - m0).abs().max().item()
            for si, p in enumerate(SITES):
                rate = gu[p].float().mean((0, 1))
                for i in tested[p]:
                    others = [o for o in tested[p] if o != i]
                    ic = min(others, key=lambda o: abs(rate[o].item() - rate[i].item())) if others else i
                    gi = gu[p][:, :, i].float()[..., None]   # [B, 18, 1]

                    def e_feat(j, inp, out, i=i):            # remove the feature's components where it is on
                        if P.SITE_OF[j[1]] != p: return None
                        return out - (gi * (inp.float() @ Vn[j][i])[..., None] * Un[j][i]).to(out.dtype)

                    def e_learn(j, inp, out, ic=ic):         # control 1: another learned feature's factors at the same anchors
                        if P.SITE_OF[j[1]] != p: return None
                        return out - (gi * (inp.float() @ Vn[j][ic])[..., None] * Un[j][ic]).to(out.dtype)

                    def e_rand(j, inp, out, i=i):            # control 2: a random direction of the same size
                        if P.SITE_OF[j[1]] != p: return None
                        return out - (gi * (inp.float() @ Vn[j][i]).abs()[..., None] * xi[j]).to(out.dtype)
                    sel = gu[p][:, :, i].any(1)
                    d = {k_: (m0 - margin(run_model(n, xu, edit=ed)[0]))[sel] for k_, ed in (("f", e_feat), ("l", e_learn), ("r", e_rand))}
                    per = {k_: v_.mean(1) for k_, v_ in d.items()}
                    kappa[si, i, n] = per["f"].mean().item(); k_learn[si, i, n] = per["l"].mean().item(); k_rand[si, i, n] = per["r"].mean().item()
                    kdigit[si, i, n] = d["f"].mean(0).cpu()
                    for k_, store in (("l", lo_learn), ("r", lo_rand)):
                        diff = per["f"] - per[k_]
                        store[si, i, n] = (diff.mean() - 2.58 * diff.std() / max(1, len(diff)) ** 0.5).item()
                    flips[si, i, n] = (d["f"] > m0[sel]).float().mean().item()
            summary["models"][n]["clean_margin"] = round(clean_margin[n], 3)
            summary["models"][n]["numerical_floor"] = floor
            print(f"use test model {n:2d}: clean margin {clean_margin[n]:.2f}, floor {floor:.2e}", flush=True)
        floors = torch.tensor([max(1e-6, summary["models"][n]["numerical_floor"]) if n in summary["models"] else 0.0 for n in range(NM)])
        used = (lo_learn > 0) & (lo_rand > 0) & (kappa >= 10 * floors)
        out.update(kappa=kappa, kappa_learned=k_learn, kappa_random=k_rand, lo_learned=lo_learn, lo_random=lo_rand,
                   used=used, flips=flips, kappa_by_digit=kdigit, tested=tested)

        sh = {}
        for n in world.models:                               # pop_v1's one-layer group is scored by what Stage 0 measured
            s0r = stage0.get(str(n), {}).get("sensitivity_by_lookahead")
            if world.taps[n].measured and s0r:
                sh[n] = 1 if min(s0r[1:3]) > 0.9 else (0 if sum(s0r[1:]) / 4 < 0.1 else None)
        rows = []
        for si in range(2):
            for i in range(C):
                fam = fam_of[si][i]
                if fam is None or i not in tested[SITES[si]]:
                    continue
                for n in world.models:
                    kap = kappa[si, i, n].item()
                    rows.append(dict(site=SITES[si], i=i, n=n, group=world.taps[n].group, family=fam, cell=names[int(lab_cell[si, i])],
                                     gamma=gamma(fam, world.taps[n].rule, world.taps[n].measured, sh.get(n)),
                                     read=round(read[si, i, n].item(), 3), write=round(write[si, i, n].item(), 5),
                                     kappa_rel=0.0 if kap != kap else round(kap / clean_margin[n], 5), used=bool(used[si, i, n])))

        def au2(ps, ns):
            ps, ns = torch.tensor(ps), torch.tensor(ns)
            return ((ps[:, None] > ns[None]).float().mean() + 0.5 * (ps[:, None] == ns[None]).float().mean()).item() if len(ps) and len(ns) else None
        tokrows = [r for r in rows if r["family"] == "token" and r["site"] == "PRE"]
        tokens_found = len({r["cell"] for r in tokrows})
        within, n_neg = [], 0
        for key in {(r["site"], r["i"]) for r in rows if r["family"] in CARRY_FAMILIES}:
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
            a_tokens_with_a_PRE_feature=tokens_found, a_token_features_used_share=round(qa, 4), a_pass=bool(tokens_found == 13 and qa >= 0.95),
            b_within_feature_auroc=None if qb is None else round(qb, 4), b_carry_features=len(within), b_negative_pairs=n_neg,
            b_scorable=bool(len(within) >= 5 and n_neg >= 20), b_pass=bool(qb is not None and len(within) >= 5 and n_neg >= 20 and qb >= 0.9),
            b_pooled_auroc_all_families=au2([r["kappa_rel"] for r in rows if r["gamma"] == 1], [r["kappa_rel"] for r in negs]),
            c_negative_used_rate=round(qc, 4), c_negative_pairs=len(negs), c_pass=bool(len(negs) >= 20 and qc <= 0.05),
            by_family_group=table)
        out["rows"] = rows
        print("Q1:", json.dumps({k: v for k, v in summary["Q1"].items() if k != "by_family_group"}), flush=True)
        for fam, tg in table.items():
            print(f"  {fam:11s} " + "  ".join(f"{g_}: used {t['used']}/{t['n']} kappa {t['kappa_rel']:.3f} write {t['write']:.4f} read {t['read']:.2f}" for g_, t in tg.items()), flush=True)

    torch.save(out, f"{a.run}/eval_{a.split}.pt")
    json.dump(summary, open(f"{a.run}/summary_{a.split}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
