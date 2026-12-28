"""One table per task from the runs of the difficulty survey: final accuracy per class for every architecture."""
import argparse, glob, json, re

ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True)
a = ap.parse_args()
runs = [json.load(open(p)) for p in sorted(glob.glob(f"{a.dir}/*.json")) if not p.endswith("survey.json")]
key = lambda r: (int(re.search(r"-L(\d+)-", r["arch"])[1]), int(re.search(r"d(\d+)-", r["arch"])[1]), r["seed"])
out = {}
for task in sorted({r["task"] for r in runs}):
    rs = sorted([r for r in runs if r["task"] == task], key=key)
    cls = rs[0]["classes"]
    print(f"\n=== {task}: accuracy on validation inputs at the last step, per class")
    print(f"{'architecture':24s} {'params':>9s} {'steps':>6s} {'min':>5s} " + " ".join(f"{c:>9s}" for c in cls) + f" {'all right':>9s} {'gain in last third':>19s}")
    for r in rs:
        last = r["log"][-1]
        ref = min(r["log"], key=lambda row: abs(row["step"] - 2 * last["step"] / 3))
        print(f"{r['arch']:24s} {r['params']:>9,d} {last['step']:>6d} {last['sec'] / 60:5.0f} "
              + " ".join(f"{(last['by_class'][c] if last['by_class'][c] is not None else float('nan')):9.3f}" for c in cls)
              + f" {last['exact']:9.3f} {last['all'] - ref['all']:+19.3f}")
        out.setdefault(task, {})[f"{r['arch']}_s{r['seed']}"] = dict(params=r["params"], by_class=last["by_class"], exact=last["exact"], all=last["all"],
                                                                      gain_last_third=last["all"] - ref["all"], steps=last["step"], minutes=last["sec"] / 60,
                                                                      curve=[(row["step"], row["all"], row["exact"]) for row in r["log"]])
json.dump(out, open(f"{a.dir}/survey.json", "w"), indent=1)
