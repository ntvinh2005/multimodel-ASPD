"""Initial-set size and make-up on the natural population (questions V1 and V2 in RESULTS.md).

Reads summary_confirmation.json of every run named in --runs (label=folder) and prints, per model and run, the
activation FVU (mean of PRE and MID), the worst answer-position activation FVU, the median internal FVU at answer
positions and the accuracy with every matrix replaced as a share of clean accuracy. A star marks a model that was
added late in that run. Then the cost of being late: the same measures minus the all-ten run, averaged over the
models that are late in both runs of a compared pair.

  python night_initial_sets.py --pop ../runs/nat_v1 --joint nat_joint_s0 --runs c2=nat_c2_s0,c4=nat_c4_s0,d2=nat_d2_s0,d4=nat_d4_s0,d7=nat_d7_s0
"""
import argparse, json

ap = argparse.ArgumentParser()
ap.add_argument("--pop", required=True); ap.add_argument("--joint", required=True)
ap.add_argument("--runs", required=True); ap.add_argument("--out", default=None)
a = ap.parse_args()
runs = {"all10": a.joint}
runs.update(dict(s.split("=") for s in a.runs.split(",")))
S = {k: json.load(open(f"{a.pop}/{v}/summary_confirmation.json")) for k, v in runs.items()}
models = sorted(S["all10"]["models"], key=int)
nanmax = lambda xs: max([x for x in xs if x is not None and x == x], default=float("nan"))


def meas(m):
    return dict(act=(m["PRE"]["act_fvu"] + m["MID"]["act_fvu"]) / 2, act_ans=nanmax([m["PRE"]["act_fvu_query_worst"], m["MID"]["act_fvu_query_worst"]]),
                internal=m["int_fvu_query_median"], acc=m["acc_all_matrices_replaced"] / max(m["acc_clean"], 1e-9), late=not m["in_S0"])


T = {k: {n: meas(S[k]["models"][n]) for n in models} for k in runs}
names = dict(act="activation FVU, mean of PRE and MID", act_ans="activation FVU at answer positions, worst layer and site",
             internal="internal FVU, median over matrices at answer positions", acc="accuracy with every matrix replaced, share of clean")
for key, title in names.items():
    print(f"\n{title}  (* = added late)")
    print("model group   " + "".join(f"{k:>10s}" for k in runs))
    for n in models:
        print(f"{n:>5s} {S['all10']['models'][n]['group']:7s}" + "".join(f"{T[k][n][key]:>9.3f}{'*' if T[k][n]['late'] else ' '}" for k in runs))
print("\ninitial sets:", {k: S[k]["S0"] for k in runs})
print("health (effective size PRE/MID, top 10% share PRE/MID, dead PRE/MID):")
for k in runs:
    h = S[k]["health"]
    print(f"  {k:6s} {h['PRE']['effective_size']:.0f}/{h['MID']['effective_size']:.0f}  {h['PRE']['top10pct_share']:.3f}/{h['MID']['top10pct_share']:.3f}  {h['PRE']['dead']}/{h['MID']['dead']}  rules {S[k]['rules']}")

cost = {}
print("\ncost of being late (run minus all10), mean over the models late in the run")
for k in runs:
    if k == "all10":
        continue
    late = [n for n in models if T[k][n]["late"]]
    if not late:
        continue
    cost[k] = {key: sum(T[k][n][key] - T["all10"][n][key] for n in late) / len(late) for key in names}
    cost[k]["late"] = late
    print(f"  {k:4s} late {','.join(late):20s} " + "  ".join(f"{key} {cost[k][key]:+.3f}" for key in names))
pairs = [(x, y) for x, y in (("c2", "d2"), ("c4", "d4")) if x in runs and y in runs]
comp = {}
for x, y in pairs:
    both = [n for n in models if T[x][n]["late"] and T[y][n]["late"]]
    ref = [n for n in both if S["all10"]["models"][n]["group"] == "REF"]
    oth = [n for n in both if n not in ref]
    comp[f"{x} vs {y}"] = {}
    for label, grp in (("reference-architecture models", ref), ("other models", oth)):
        if not grp:
            continue
        row = {r_: {key: sum(T[r_][n][key] - T["all10"][n][key] for n in grp) / len(grp) for key in names} for r_ in (x, y)}
        comp[f"{x} vs {y}"][label] = dict(models=grp, **row)
        print(f"  {x} against {y}, late in both, {label} ({','.join(grp)}):")
        for r_ in (x, y):
            print(f"      {r_}: " + "  ".join(f"{key} {row[r_][key]:+.3f}" for key in names))
if a.out:
    json.dump(dict(runs=runs, table=T, cost=cost, compatible_vs_mixed=comp), open(a.out, "w"), indent=1)
