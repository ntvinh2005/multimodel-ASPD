"""Which replaced matrices break a model? Diagnostic for a trained design-2 run (CPU is enough).

For each chosen model: accuracy at the answer positions (mean over hops, and hop 1) with its real weights, with every matrix
replaced by its components (the R3 test), and with only one group of matrices replaced: attention only, MLP only, one
matrix kind in every layer, or every matrix of one layer. Also the relative squared error of each replaced matrix output
at the answer positions, which is defined where FVU is not (first-layer q/k/v, whose input there has no variance).

  python replace_by_group.py --pop ../runs/hop_v1 --run ../runs/hop_v1/joint_staged_C2048_K32_s0 --models 1,4,7
"""
import argparse, json
import torch
import pipeline as P
from evaluate import load_state, SITES

ATTN, MLP = ("q_proj", "k_proj", "v_proj", "o_proj"), ("gate_proj", "up_proj", "down_proj")


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pop", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--models", default="1,4,7")
    ap.add_argument("--n-inputs", type=int, default=512)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    st, world, enc, dec, comps = load_state(a.pop, f"{a.run}/state.pt", dev)
    S0, C = st["S0"], st["args"]["C"]
    tk = world.task
    T, QUERY = tk.T, tk.QUERY
    gen = torch.Generator(device=dev).manual_seed(8881)      # the confirmation seed of evaluate.py
    inp = tk.sample(a.n_inputs, "confirmation", gen, dev)
    x = tk.tokens(inp)
    posT = torch.arange(T, device=dev).repeat(a.n_inputs)
    isq = (posT >= QUERY.start) & (posT < QUERY.stop)

    def run(n, edit=None, want_xy=False):
        lg, res, xy = world.taps[n].run(x, want_xy=want_xy, edit=edit)
        return lg, {p: (res[p] - world.norm[(n, p)][0]) / world.norm[(n, p)][1] for p in SITES}, xy

    rt0 = {n: run(n)[1] for n in S0}
    gB = {}
    for p in SITES:
        s = enc[p].scores({n: rt0[n][p] for n in S0})
        gB[p] = (s > enc[p].theta).float().view(a.n_inputs, T, C)   # the frozen threshold, as in the R3 test

    report = {}
    for n in [int(v) for v in a.models.split(",")]:
        tap = world.taps[n]
        own = tk.own(inp, tap.spec)

        def acc(kinds=None, layers=None):
            def edit(j, i_, o_):
                if (kinds is not None and j[1] not in kinds) or (layers is not None and j[0] not in layers):
                    return None
                return comps.yhat(n, j, i_.float(), gB[P.SITE_OF[j[1]]]).to(o_.dtype)
            ok = (run(n, edit=edit if (kinds is not None or layers is not None) else None)[0][:, QUERY].argmax(-1) == own).float()
            return round(ok.mean().item(), 4), round(ok[:, 0].mean().item(), 4)
        r = {"real weights": acc(), "all matrices replaced": acc(kinds=ATTN + MLP),
             "attention only (q, k, v, o)": acc(kinds=ATTN), "MLP only (gate, up, down)": acc(kinds=MLP)}
        for k in ATTN + MLP:
            r[f"only {k}, every layer"] = acc(kinds=(k,))
        for l in range(tap.L):
            r[f"only layer {l + 1}, every matrix"] = acc(layers=(l,))
        _, _, xy = run(n, want_xy=True)
        rel = {}
        for j in tap.mats:
            xx, yy = xy[j]
            yh = comps.yhat(n, j, xx.float(), gB[P.SITE_OF[j[1]]].view(-1, C))
            rel[f"L{j[0] + 1}.{j[1]}"] = round(((yy.float()[isq] - yh[isq]).pow(2).sum() / yy.float()[isq].pow(2).sum()).item(), 4)
        report[n] = dict(arch=f"{tap.L} layers", accuracy_mean_over_hops_and_hop1=r, relative_squared_error_at_answer_positions=rel)
        print(f"model {n} ({tap.L} layers)")
        for k, v in r.items():
            print(f"  {k:34s} mean over hops {v[0]:.3f}   hop 1 {v[1]:.3f}")
        print("  relative squared error at answer positions:", json.dumps(rel), flush=True)
    if a.out:
        json.dump(dict(run=a.run, n_inputs=a.n_inputs, models=report), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
