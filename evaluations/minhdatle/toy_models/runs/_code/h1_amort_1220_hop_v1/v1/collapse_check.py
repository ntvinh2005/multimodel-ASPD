"""Dictionary-collapse check for one pipeline run (post hoc; added after run 1).

Reports, per site: how many shared features are alive, the entropy-effective dictionary size and the
top-1% / top-10% firing share (same definitions as aspd/multimodel/v3/dictionary_concentration.py),
the number of active features per anchor by token type and by model, anchors with nothing active,
features that fire on more than a quarter of all anchors, duplicated decoder directions, and how many
distinct states the models actually have at that site (the ceiling on what a dictionary can separate).
"""
# DESIGN 1 (per-model gate through linear adapters). Kept only to reproduce run 1; the current design is ../pipeline.py.
import os, sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # data.py and model.py live one level up

import argparse, json
import torch
import data, pipeline as P
from evaluate import load_state

SITES = P.SITES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pop", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--n-inputs", type=int, default=512)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    st, world, bus, gates, priv, comps = load_state(a.pop, f"{a.run}/state.pt", dev)
    S0, C, K = st["S0"], st["args"]["C"], st["args"]["K"]
    consensus = st["args"].get("consensus_gate", False)
    gen = torch.Generator(device=dev).manual_seed(4242)
    D, E = data.sample(a.n_inputs, "validation", gen, dev)
    x = data.tokens(D, E)
    pos = torch.arange(18, device=dev).repeat(a.n_inputs)
    kind = {"operand digit": (pos < 5) | ((pos > 5) & (pos < 11)), "'+' and '='": (pos == 5) | (pos == 11), "query '?'": pos >= 12}

    rts = {}
    for n in world.models:
        _, res, _ = world.taps[n].run(x)
        rts[n] = {p: ((res[p] - world.norm[(n, p)][0]) / world.norm[(n, p)][1]).reshape(a.n_inputs * 18, -1) for p in SITES}
    zbar = {p: sum(bus.z(n, p, rts[n][p]) for n in S0) / len(S0) for p in SITES} if consensus else None

    out = dict(run=a.run, S0=S0, C=C, K_train=K, consensus_gate=bool(consensus), sites={})
    for p in SITES:
        G = {n: (P.shared_code(bus, gates, n, p, rts[n][p], None if zbar is None else zbar[p]) > 0) for n in world.models}
        site = dict(theta=round(gates[p].theta.item(), 4), models={})

        def conc(models):
            cnt = sum(G[n].sum(0) for n in models).double()
            q = cnt / cnt.sum().clamp_min(1e-12)
            srt = q.sort(descending=True).values
            dense = sum(G[n].float().mean(0) for n in models) / len(models)
            return dict(alive=int((cnt > 0).sum()), dead=int((cnt == 0).sum()),
                        effective_size=round((-(q[q > 0] * q[q > 0].log()).sum()).exp().item(), 1),
                        top1pct_share=round(srt[:max(1, C // 100)].sum().item(), 3), top10pct_share=round(srt[:C // 10].sum().item(), 3),
                        fire_on_over_25pct_of_anchors=int((dense > 0.25).sum()))
        site["initial_models_pooled"] = conc(S0)
        site["all_models_pooled"] = conc(world.models)
        e = site["initial_models_pooled"]
        site["vinh_thresholds_scaled"] = dict(effective_size_at_least=C / 8, top1pct_at_most=0.5, top10pct_at_most=0.8,
                                              passes=bool(e["effective_size"] >= C / 8 and e["top1pct_share"] <= 0.5 and e["top10pct_share"] <= 0.8))
        alive = (sum(G[n].sum(0) for n in world.models) > 0)
        Wd = gates[p].Wd[:, alive]
        Wd = Wd / Wd.norm(dim=0, keepdim=True).clamp_min(1e-12)
        cs = (Wd.T @ Wd).fill_diagonal_(0)
        site["alive_decoders_with_a_near_duplicate_cos_over_0p9"] = int((cs.max(0).values > 0.9).sum())
        for n in world.models:
            l0 = G[n].sum(1).float()
            r = rts[n][p]
            site["models"][n] = dict(group=world.taps[n].group, in_S0=n in S0, alive=int((G[n].sum(0) > 0).sum()),
                                     L0_mean=round(l0.mean().item(), 2), L0_min=int(l0.min()), L0_max=int(l0.max()),
                                     anchors_with_nothing_active=round((l0 == 0).float().mean().item(), 4),
                                     L0_by_token={k: round(l0[m].mean().item(), 2) for k, m in kind.items()},
                                     distinct_states=int(torch.unique((r * 1e3).round(), dim=0).shape[0]),
                                     distinct_gate_patterns=int(torch.unique(G[n], dim=0).shape[0]))
        out["sites"][p] = site
        print(f"\n== {p} | threshold {site['theta']} | initial models pooled: {site['initial_models_pooled']}")
        print(f"   all models pooled: {site['all_models_pooled']} | Vinh's limits scaled to C={C}: pass={site['vinh_thresholds_scaled']['passes']}"
              f" | near-duplicate decoders: {site['alive_decoders_with_a_near_duplicate_cos_over_0p9']}")
        for n, m in site["models"].items():
            print(f"   {n:>2} {m['group']:8s} {'S0  ' if m['in_S0'] else 'late'} alive {m['alive']:3d} | active/anchor mean {m['L0_mean']:5.2f} (min {m['L0_min']}, max {m['L0_max']},"
                  f" none active {m['anchors_with_nothing_active']:.3f}) | by token {m['L0_by_token']} | distinct states {m['distinct_states']}, gate patterns {m['distinct_gate_patterns']}")
    json.dump(out, open(f"{a.run}/collapse_check.json", "w"), indent=1)


if __name__ == "__main__":
    main()
