"""Read a post-hoc run on a toy population against what was planted.

Inputs: the post-hoc output folder (compare/comparisons.jsonl, profiles/gate_parent_profile.jsonl) and the run's
eval_confirmation.pt (which gives every tested feature its label family and, per model, the planted entry gamma).

Prints and saves:
  1. agreement of parent sets between two models (Jaccard of parent gate sets, total variation of parent distributions),
     by label family of the downstream gate and by kind of model pair (same group / different group; same depth or not);
  2. for gates of a planted family: pairs in which both models have the mechanism, exactly one has it, or neither;
  3. for those gates: the strongest parent gates, with their labels, in one model per group.

  python posthoc_summary.py --run ../runs/pop_v1/sched_staged_s0 --posthoc ../runs/pop_v1/sched_staged_s0/posthoc_v1 --pop ../runs/pop_v1
"""
import argparse, collections, json
import torch


def mean(v):
    return round(sum(v) / len(v), 3) if v else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--posthoc", required=True)
    ap.add_argument("--pop", required=True)
    ap.add_argument("--planted", default="carry1,prop,nine_below")
    a = ap.parse_args()
    ev = torch.load(f"{a.run}/eval_confirmation.pt", map_location="cpu", weights_only=False)
    pop = json.load(open(f"{a.pop}/population.json"))
    group = {str(n): s["group"] for n, s in pop.items()}
    depth = {str(n): s["layers"] for n, s in pop.items()}
    planted = set(a.planted.split(","))
    label, gamma = {}, {}
    for r in ev["rows"]:
        g = f"{r['site'].lower()}/{r['i']}"
        label[g] = (r["family"], r["cell"])
        gamma[(g, str(r["n"]))] = r["gamma"]

    def fam(g):
        return label[g][0] if g in label else "no label"

    by, plant, per_gate = collections.defaultdict(lambda: dict(j=[], tv=[], gates=set())), collections.defaultdict(lambda: dict(j=[], tv=[], gates=set())), {}
    n_rec = 0
    for line in open(f"{a.posthoc}/compare/comparisons.jsonl"):
        c = json.loads(line); n_rec += 1
        g, (n, m) = c["gate"], c["models"]
        f = fam(g)
        kind = ("same group" if group[n] == group[m] else "different group") + (", same depth" if depth[n] == depth[m] else ", different depth")
        for key in ((f, kind), (f, "all pairs"), ("ALL", kind)):
            t = by[key]; t["gates"].add(g)
            if c["jaccard"] is not None: t["j"].append(c["jaccard"])
            if c["distribution_valid"] and c["total_variation"] is not None: t["tv"].append(c["total_variation"])
        if f in planted:
            gn, gm = gamma.get((g, n)), gamma.get((g, m))
            cls = "not scored" if gn is None or gm is None else ("both have it" if gn == gm == 1 else "neither has it" if gn == gm == 0 else "one has it")
            cls += (", same group" if group[n] == group[m] else ", different group") + (", same depth" if depth[n] == depth[m] else ", different depth")
            t = plant[(f, cls)]; t["gates"].add(g)
            if c["jaccard"] is not None: t["j"].append(c["jaccard"])
            if c["distribution_valid"] and c["total_variation"] is not None: t["tv"].append(c["total_variation"])

    out = dict(records=n_rec, agreement=[], planted=[], parents=[])
    print(f"{n_rec} comparison records (one per anchor, gate and model pair)\n")
    print("1. Agreement of parent sets by label family of the downstream gate and kind of pair")
    print(f"{'family':12s} {'pair':34s} {'gates':>5s} {'records':>8s} {'Jaccard':>8s} {'TV':>6s}")
    for (f, kind), t in sorted(by.items()):
        row = dict(family=f, pair=kind, gates=len(t["gates"]), records=len(t["j"]), jaccard=mean(t["j"]), tv=mean(t["tv"]), tv_records=len(t["tv"]))
        out["agreement"].append(row)
        print(f"{f:12s} {kind:34s} {row['gates']:5d} {row['records']:8d} {str(row['jaccard']):>8s} {str(row['tv']):>6s}")
    print("\n2. Gates of a planted family: do the two models both have the mechanism?")
    for (f, cls), t in sorted(plant.items()):
        row = dict(family=f, pair=cls, gates=len(t["gates"]), records=len(t["j"]), jaccard=mean(t["j"]), tv=mean(t["tv"]), tv_records=len(t["tv"]))
        out["planted"].append(row)
        print(f"{f:12s} {cls:48s} {row['gates']:5d} {row['records']:8d} {str(row['jaccard']):>8s} {str(row['tv']):>6s}")
    print("\n3. Strongest parent gates of planted-family gates (mean share pi of the parent distribution), one model per group")
    first = {}
    for n in sorted(group, key=int):
        first.setdefault(group[n], n)
    for line in open(f"{a.posthoc}/profiles/gate_parent_profile.jsonl"):
        p = json.loads(line)
        if fam(p["gate"]) not in planted:
            continue
        print(f"  gate {p['gate']} = {label[p['gate']][1]}")
        for grp, n in first.items():
            mm = p["models"].get(n)
            if not mm:
                print(f"    {grp:8s} model {n}: no representative"); continue
            tops = [(q["gate"], label.get(q["gate"], ("no label", "no label"))[1], round(q["mean_pi"], 3)) for q in mm["top_parent_gates"][:5]]
            out["parents"].append(dict(gate=p["gate"], cell=label[p["gate"]][1], group=grp, model=n, gamma=gamma.get((p["gate"], n)),
                                       representatives=mm["representatives"], top=tops))
            print(f"    {grp:8s} model {n} (planted {gamma.get((p['gate'], n))}): " + "; ".join(f"{g_} [{c_}] {pi}" for g_, c_, pi in tops))
    json.dump(out, open(f"{a.posthoc}/toy_summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
