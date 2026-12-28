"""Interim view of a difficulty survey from the training logs (works while the runs are still going)."""
import glob, json, os, re, sys
d = sys.argv[1]
rows = []
for p in sorted(glob.glob(f"{d}/*.log")):
    last = None
    for line in open(p):
        if line.startswith("{"):
            last = json.loads(line)
    if last:
        task, arch = last["name"].split("_")[0], last["name"].split("_")[1]
        rows.append((task, int(re.search(r"-L(\d+)-", arch)[1]), int(re.search(r"d(\d+)-", arch)[1]), last))
for task in sorted({r[0] for r in rows}):
    print(f"=== {task}")
    for _, L, w, last in sorted([r for r in rows if r[0] == task], key=lambda r: (r[1], r[2])):
        print(f"  {L} layers, width {w:3d} | step {last['step']:>6d} | {last['sec'] / 60:4.0f} min | all right {last['exact']:.3f} | " + " ".join(f"{v:.2f}" for v in last["by_position"]))
