"""Why do replaced models lose accuracy? CPU checks on a trained addition run (hypotheses H1a to H1d in RESULTS.md).

For each chosen model, with only the last layer's MLP output matrix (down_proj) replaced by its components:
  1. the clean logits at the answer positions: their spread over the vocabulary and the winning margin;
  2. the logit error the replacement causes, against the margin, and where the answer flips (digit, chain of nines, carry);
  3. how much of the output error lies in the directions the unembedding reads;
  4. refits of that one matrix's components on the frozen pattern, scored on held-out inputs: the same loss for
     longer, the same loss at the answer positions only, and a loss on the model's own answer.

  python night_h1.py --pop ../runs/pop_v1 --run ../runs/pop_v1/sched_staged_s0 --out ../runs/pop_v1/sched_staged_s0/checks/h1.json
"""
import argparse, json, torch
import torch.nn.functional as F
import pipeline as P, data
from evaluate import load_state, SITES

KINDS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
# refits of the last down_proj: (name, loss, weight of the answer loss). `mix` = the training loss on anchors of every
# position plus weight x cross-entropy to the model's own answer on anchors at the answer positions.
VARIANTS = (("same loss, longer", "fvu_all", 0.0), ("same loss, answer positions only", "fvu_ans", 0.0),
            ("loss on the model's answer", "ce", 0.0), ("same loss plus 0.01 x answer loss", "mix", 0.01),
            ("same loss plus 0.1 x answer loss", "mix", 0.1), ("same loss plus 1 x answer loss", "mix", 1.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pop", required=True); ap.add_argument("--run", required=True)
    ap.add_argument("--models", default="1,2,4,8"); ap.add_argument("--refit-models", default="1,4")
    ap.add_argument("--n-train", type=int, default=6144); ap.add_argument("--n-test", type=int, default=2048)
    ap.add_argument("--steps", type=int, default=1200); ap.add_argument("--bs", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--variants", default="0,1,2", help="indices into VARIANTS")
    ap.add_argument("--skip-diagnosis", action="store_true")
    ap.add_argument("--out", required=True); ap.add_argument("--threads", type=int, default=3)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    dev = "cpu"
    st, world, enc, dec, comps = load_state(a.pop, f"{a.run}/state.pt", dev)
    S0, C = st["S0"], st["args"]["C"]
    tk = world.task
    T, QUERY = tk.T, tk.QUERY
    nq = QUERY.stop - QUERY.start

    def inputs(nin, seed, split):
        inp = tk.sample(nin, split, torch.Generator(device=dev).manual_seed(seed), dev)
        return inp, tk.tokens(inp)

    @torch.no_grad()
    def gates(x, chunk=1024):                                 # the frozen-threshold pattern, [B*T, C] bool per site
        out = {p: [] for p in SITES}
        for i in range(0, len(x), chunk):
            rt = {}
            for n in S0:
                _, res, _ = world.taps[n].run(x[i:i + chunk])
                rt[n] = {p: (res[p] - world.norm[(n, p)][0]) / world.norm[(n, p)][1] for p in SITES}
            for p in SITES:
                out[p].append(enc[p].scores({n: rt[n][p] for n in S0}) > enc[p].theta)
        return {p: torch.cat(v) for p, v in out.items()}

    @torch.no_grad()
    def cache(n, x, chunk=1024):                              # last down_proj: its input, output, the residual it adds to, clean logits
        tap = world.taps[n]
        j = (tap.L - 1, "down_proj")
        X, Y, H, LG = [], [], [], []
        for i in range(0, len(x), chunk):
            lg, _, xy = tap.run(x[i:i + chunk], want_xy=True)
            X.append(xy[j][0].float()); Y.append(xy[j][1].float())
            H.append(tap.store[("h", tap.L - 1, "MID")].flatten(0, 1).float()); LG.append(lg.flatten(0, 1).float())
        return torch.cat(X), torch.cat(Y), torch.cat(H), torch.cat(LG)

    def head(n, h):
        net = world.taps[n].net
        return net.lm_head(net.model.norm(h))

    def yhat(V, U, b, x, g):
        return ((x @ V.T) * g) @ (U / U.norm(dim=1, keepdim=True).clamp_min(1e-8)) + b

    inp_te, x_te = inputs(a.n_test, 8881, "confirmation")
    g_te = gates(x_te)
    posT = torch.arange(T).repeat(a.n_test)
    isq = (posT >= QUERY.start) & (posT < QUERY.stop)
    v = data.variables(inp_te["D"], inp_te["E"])
    kq = 6 - torch.arange(nq)                                 # answer digit k at each answer position
    chain, carry = v["lam"][:, kq], v["c"][:, kq]             # [B, nq]
    report = {}

    @torch.no_grad()
    def acc_all_replaced(n, own):
        def edit(j, i_, o_):
            return comps.yhat(n, j, i_.float(), g_te[P.SITE_OF[j[1]]].float().view(a.n_test, T, C)).to(o_.dtype)
        return (world.taps[n].run(x_te, edit=edit)[0][:, QUERY].argmax(-1) == own).float().mean().item()

    for n in [int(s) for s in a.models.split(",")]:
        tap = world.taps[n]
        key = f"{n}|{tap.L - 1}|down_proj"
        own = tk.own(inp_te, tap.spec)                        # [B, nq]
        X, Y, H, LG = cache(n, x_te)
        g = g_te["MID"].float()
        with torch.no_grad():
            assert (head(n, H + Y) - LG).abs().max() <= 1e-4 * LG.abs().max(), "logits are not norm(h + y) through the head"
            lq = LG[isq]                                      # [B*nq, V]
            top2 = lq.topk(2, -1)
            margin = top2.values[:, 0] - top2.values[:, 1]
            spread = (lq - lq.mean(-1, keepdim=True)).pow(2).mean(-1).sqrt()
            r = dict(logit_abs_mean=lq.abs().mean().item(), logit_spread_over_vocab=spread.mean().item(),
                     margin_median=margin.median().item(), margin_p05=margin.quantile(0.05).item(),
                     margin_over_spread=(margin / spread).median().item(),
                     output_norm_over_residual_norm=(Y[isq].norm(dim=1) / (H[isq] + Y[isq]).norm(dim=1)).median().item())

            def score(V, U, b):
                yh = yhat(V, U, b, X, g)
                l2 = head(n, H + yh)[isq]
                d = (l2 - lq); d = d - d.gather(1, top2.indices[:, :1])           # error relative to the winning token's
                d.scatter_(1, top2.indices[:, :1], float("-inf"))
                ok = (l2.argmax(-1).view(-1, nq) == own).float()
                e = yh - Y
                out = dict(acc=ok.mean().item(), flips=(l2.argmax(-1) != lq.argmax(-1)).float().mean().item(),
                           worst_logit_error_median=d.max(-1).values.median().item(),
                           logit_error_rms_over_spread=((l2 - lq) - (l2 - lq).mean(-1, keepdim=True)).pow(2).mean(-1).sqrt().div(spread).median().item(),
                           fvu_all=P.fvu(Y, yh).item(), fvu_answer=P.fvu(Y[isq], yh[isq]).item(),
                           rel_sq_err_answer=(e[isq].pow(2).sum() / Y[isq].pow(2).sum()).item())
                return out, ok, e

            V0, U0, b0 = comps.V[key].clone(), comps.U[key].clone(), comps.b[key].clone()
            base, ok, e = score(V0, U0, b0)
            r["replaced_last_down_only"] = base
            r["acc_by_digit_k6_to_k1"] = [round(z, 4) for z in ok.mean(0).tolist()]
            r["acc_by_chain_of_nines"] = {str(c_): round(ok[chain == c_].mean().item(), 4) for c_ in range(5) if (chain == c_).any()}
            r["acc_by_carry_in"] = {str(c_): round(ok[carry == c_].mean().item(), 4) for c_ in (0, 1)}
            r["acc_all_matrices_replaced"] = acc_all_replaced(n, own)
            # directions the unembedding reads (after the final norm's weights), common shift over the vocabulary removed
            net = tap.net
            W = net.lm_head.weight.float() * net.model.norm.weight.float()
            W = W - W.mean(0, keepdim=True)
            Uw, Sw, Vh = torch.linalg.svd(W, full_matrices=False)
            Q = Vh[Sw > 1e-6 * Sw[0]].T                       # [d, rank]
            ea, ya = e[isq], Y[isq] - Y[isq].mean(0)
            r["unembedding_subspace"] = dict(rank=Q.shape[1], d=Q.shape[0],
                                             share_of_error_inside=((ea @ Q).pow(2).sum() / ea.pow(2).sum()).item(),
                                             share_of_output_variance_inside=((ya @ Q).pow(2).sum() / ya.pow(2).sum()).item(),
                                             fvu_inside=((ea @ Q).pow(2).sum() / (ya @ Q).pow(2).sum()).item(),
                                             fvu_outside=((ea.pow(2).sum() - (ea @ Q).pow(2).sum()) / (ya.pow(2).sum() - (ya @ Q).pow(2).sum())).item())
        print(f"model {n}", json.dumps({k: (round(z, 4) if isinstance(z, float) else z) for k, z in r.items() if not isinstance(z, dict)}))
        for k in ("replaced_last_down_only", "unembedding_subspace", "acc_by_chain_of_nines", "acc_by_carry_in"):
            print("   ", k, json.dumps({kk: (round(z, 5) if isinstance(z, float) else z) for kk, z in r[k].items()}), flush=True)

        if str(n) in a.refit_models.split(","):
            _, x_tr = inputs(a.n_train, 4242, "discovery")
            g_tr = gates(x_tr)["MID"].float()
            Xt, Yt, Ht, LGt = cache(n, x_tr)
            isq_tr = ((torch.arange(T).repeat(a.n_train) >= QUERY.start) & (torch.arange(T).repeat(a.n_train) < QUERY.stop)).nonzero().squeeze(1)
            tgt = LGt.argmax(-1)
            r["refit"] = {}
            for name, mode, lam in [VARIANTS[int(i)] for i in a.variants.split(",")]:
                V, U, b = (torch.nn.Parameter(q.clone()) for q in (V0, U0, b0))
                opt = torch.optim.Adam([V, U, b], lr=a.lr)
                gen = torch.Generator().manual_seed(7)
                for step in range(a.steps):
                    for pg in opt.param_groups:
                        pg["lr"] = a.lr * P.cosine(step, a.steps, warm=50)
                    ia = torch.randint(0, len(Xt), (a.bs,), generator=gen)
                    iq = isq_tr[torch.randint(0, len(isq_tr), (a.bs,), generator=gen)]
                    loss = 0.0
                    if mode in ("fvu_all", "mix"):
                        loss = loss + P.fvu(Yt[ia], yhat(V, U, b, Xt[ia], g_tr[ia]))
                    if mode == "fvu_ans":
                        loss = loss + P.fvu(Yt[iq], yhat(V, U, b, Xt[iq], g_tr[iq]))
                    if mode in ("ce", "mix"):
                        loss = loss + (1.0 if mode == "ce" else lam) * F.cross_entropy(head(n, Ht[iq] + yhat(V, U, b, Xt[iq], g_tr[iq])), tgt[iq])
                    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
                with torch.no_grad():
                    res, _, _ = score(V.detach(), U.detach(), b.detach())
                    keep = [q.clone() for q in (comps.V[key], comps.U[key], comps.b[key])]
                    comps.V[key].copy_(V); comps.U[key].copy_(U); comps.b[key].copy_(b)
                    res["acc_all_matrices_replaced"] = acc_all_replaced(n, own)
                    comps.V[key].copy_(keep[0]); comps.U[key].copy_(keep[1]); comps.b[key].copy_(keep[2])
                    res["final_train_loss"] = loss.item()
                r["refit"][name] = res
                print(f"    refit [{name}]", json.dumps({kk: round(z, 5) for kk, z in res.items()}), flush=True)
        report[n] = r
        json.dump(dict(run=a.run, args=vars(a), models=report), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
