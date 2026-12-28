"""Staged against all-at-once training of the components: one table from the evaluated runs of the test.

Runs are named <prefix><arm>_s<seed>. For the same seed the two schedules give the same encoder and decoders
(checked bit for bit on CPU), so every difference below is in the components.

Rule, fixed before the runs: the difference between two arms is called practical if, on either primary measure,
the gap between the arm means is larger than the widest seed-to-seed range inside either arm.
Primary measures (confirmation inputs, frozen-threshold gate, mean over the ten models):
  int   : median over a model's matrices of the internal FVU at the answer positions
  acc   : accuracy with every matrix replaced by its components, divided by the clean accuracy
The same two under BatchTopK over pools (what `together` trained on) are reported next to them.
"""
import argparse, glob, json, os, re

ap = argparse.ArgumentParser()
ap.add_argument("--pop", required=True)
ap.add_argument("--prefix", default="sched_")
ap.add_argument("--split", default="confirmation")
a = ap.parse_args()

rows = {}
for path in sorted(glob.glob(f"{a.pop}/{a.prefix}*/summary_{a.split}.json")):
    m = re.fullmatch(re.escape(a.prefix) + r"(.+)_s(\d+)", os.path.basename(os.path.dirname(path)))
    if not m:
        continue
    s = json.load(open(path))
    ms = list(s["models"].values())
    mean = lambda f: sum(f(x) for x in ms) / len(ms)
    log = [json.loads(l) for l in open(os.path.join(os.path.dirname(path), "train_log.jsonl"))]
    r = dict(int=mean(lambda x: x["int_fvu_query_median"]), acc=mean(lambda x: x["acc_all_matrices_replaced"] / x["acc_clean"]),
             int_pool=mean(lambda x: x["int_fvu_query_median_pool_gate"]),
             acc_pool=mean(lambda x: x["acc_all_matrices_replaced_pool_gate"] / x["acc_clean"]),
             acc_worst=min(x["acc_all_matrices_replaced"] / x["acc_clean"] for x in ms),
             act=mean(lambda x: (x["PRE"]["act_fvu"] + x["MID"]["act_fvu"]) / 2),
             eff_pre=s["health"]["PRE"]["effective_size"], eff_mid=s["health"]["MID"]["effective_size"],
             agree_pre=s["health"]["PRE"]["agreement_with_pool_gate"], agree_mid=s["health"]["MID"]["agreement_with_pool_gate"],
             R1=s["rules"]["R1_dictionary"], R2=s["rules"]["R2_health"], R3=s["rules"]["R3_components"],
             minutes=log[-1]["sec"] / 60)
    if "Q1" in s:
        r.update(q1a=s["Q1"]["a_token_features_used_share"], q1a_tokens=s["Q1"]["a_tokens_with_a_PRE_feature"],
                 q1c=s["Q1"]["c_negative_used_rate"], q1c_pairs=s["Q1"]["c_negative_pairs"])
    rows.setdefault(m.group(1), {})[int(m.group(2))] = r

keys = ["int", "acc", "int_pool", "acc_pool", "acc_worst", "act", "eff_pre", "eff_mid", "agree_pre", "agree_mid", "q1a", "q1c", "minutes"]
print(f"{'arm':14s} seed " + " ".join(f"{k:>9s}" for k in keys) + "  R1 R2 R3")
stats = {}
for arm, seeds in rows.items():
    for sd, r in sorted(seeds.items()):
        print(f"{arm:14s} {sd:>4d} " + " ".join(f"{r.get(k, float('nan')):9.4f}" for k in keys) + f"  {int(r['R1'])}  {int(r['R2'])}  {int(r['R3'])}")
    stats[arm] = {k: dict(mean=sum(r[k] for r in seeds.values()) / len(seeds), lo=min(r[k] for r in seeds.values()),
                          hi=max(r[k] for r in seeds.values())) for k in keys if all(k in r for r in seeds.values())}
    print(f"{arm:14s} mean " + " ".join(f"{stats[arm][k]['mean']:9.4f}" if k in stats[arm] else f"{'':>9s}" for k in keys))
    print(f"{arm:14s} range" + " ".join(f"{stats[arm][k]['hi'] - stats[arm][k]['lo']:9.4f}" if k in stats[arm] else f"{'':>9s}" for k in keys))

verdict = {}
arms = list(rows)
for i, x in enumerate(arms):
    for y in arms[i + 1:]:
        v = {}
        for k in ("int", "acc"):
            gap = abs(stats[x][k]["mean"] - stats[y][k]["mean"])
            noise = max(stats[x][k]["hi"] - stats[x][k]["lo"], stats[y][k]["hi"] - stats[y][k]["lo"])
            v[k] = dict(gap=gap, widest_seed_range=noise, practical=bool(gap > noise))
        v["seeds"] = [len(rows[x]), len(rows[y])]
        v["paired_by_seed"] = {sd: {k: rows[y][sd][k] - rows[x][sd][k] for k in ("int", "acc", "int_pool", "acc_pool")}
                               for sd in sorted(set(rows[x]) & set(rows[y]))}       # second arm minus first, same seed
        print(f"  per seed, {y} minus {x}: " + "  ".join(f"s{sd}: int {d['int']:+.4f} acc {d['acc']:+.4f} | pool gate int {d['int_pool']:+.4f} acc {d['acc_pool']:+.4f}"
                                                          for sd, d in v["paired_by_seed"].items()))
        verdict[f"{x} vs {y}"] = v
        print(f"{x} vs {y}: " + "; ".join(f"{k}: gap {v[k]['gap']:.4f}, widest seed range {v[k]['widest_seed_range']:.4f} -> "
                                           f"{'PRACTICAL DIFFERENCE' if v[k]['practical'] else 'within seed noise'}" for k in ("int", "acc")))
json.dump(dict(rows=rows, stats=stats, verdict=verdict), open(f"{a.pop}/schedule_test_{a.split}.json", "w"), indent=1)
