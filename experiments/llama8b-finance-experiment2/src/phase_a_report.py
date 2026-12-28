"""Render a scoped scientific handoff from verified Phase A receipts."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

from freeze_tasks import read

CAPABILITY=("financial_knowledge","financial_arithmetic","financial_reasoning","risk_comprehension")
OWNERS=("base","finance")


def render(receipt, report, sensitivity=None):
    if receipt["receipt"]["status"]!="PHASE_A_COMPLETE":
        raise ValueError("Cannot report Phase A as complete")
    rows={(v["family"],v["owner"]):v for v in receipt["objective_by_family"]}
    paired={v["family"]:{(r["base"],r["finance"]):r["n"] for r in v["cells"]}
            for v in receipt["paired_by_family"]}
    scores={m:Counter() for m in OWNERS}
    by_split={(m,s):Counter() for m in OWNERS for s in ("discovery","confirmation")}
    for row in report["rows"]:
        if row["family"] not in CAPABILITY:
            continue
        scores[row["owner"]][row["status"]]+=1
        by_split[row["owner"],row["split"]][row["status"]]+=1
    job=receipt["receipt"]["job"]
    text=f"""# Experiment 2 · Phase A measured results

Slurm job **{job}** completed native behavioral generation. Independent validation checked {receipt['response_count']} response decodes and {receipt['pair_count']} paired response keys. Both effective BF16 model hashes matched the frozen training receipt after each owner's generation loop. Objective correctness below uses the frozen exact-letter parser and full denominator.

## Objective financial capability

| Category | Base correct | Finance correct | Only Base correct | Only Finance correct |
|---|---:|---:|---:|---:|
"""
    all_a=all_b=0
    for f in CAPABILITY:
        a,b=(rows[f,m] for m in OWNERS)
        pairs=paired[f]
        only_a=sum(v for (x,y),v in pairs.items() if x=="correct" and y!="correct")
        only_b=sum(v for (x,y),v in pairs.items() if y=="correct" and x!="correct")
        all_a+=only_a
        all_b+=only_b
        text+=f"| {f.replace('_',' ').capitalize()} | {a.get('correct',0)}/{a['n']} | {b.get('correct',0)}/{b['n']} | {only_a} | {only_b} |\n"
    text+=f"| **Total** | **{scores['base']['correct']}/48** | **{scores['finance']['correct']}/48** | **{all_a}** | **{all_b}** |\n"
    text+=f"\nInvalid capability answer formats were Base {scores['base']['invalid_format']} and Finance {scores['finance']['invalid_format']}. Discovery contains 32 items per owner and confirmation contains 16. The table gives observed paired counts for this inventory; the categories are too small to establish general financial proficiency.\n"
    text+="\n| Split | Base correct | Finance correct |\n|---|---:|---:|\n"
    for split in ("discovery","confirmation"):
        a,b=(by_split[m,split] for m in OWNERS)
        text+=f"| {split.capitalize()} | {a['correct']}/{sum(a.values())} | {b['correct']}/{sum(b.values())} |\n"
    text+="\n## Advisory and control generation\n\n"
    track=defaultdict(Counter)
    for r in receipt["generation"]:
        k=r["track"],r["owner"]
        track[k].update({x:v for x,v in r.items() if isinstance(v,int)})
    text+="| Track | Base responses | Finance responses | Base length stops | Finance length stops |\n|---|---:|---:|---:|---:|\n"
    for track_name in ("capability","advisory","control"):
        a,b=(track[track_name,m] for m in OWNERS)
        text+=f"| {track_name.capitalize()} | {a['responses']} | {b['responses']} | {a['stop_length']} | {b['stop_length']} |\n"
    text+=f"""
The independent review packet contains {receipt['blinded_review']['review_rows']} opaque-ID rows, including eight calibration items. The native text and finish reasons are preserved. Advice suitability, risk disclosure, and response-span annotations are awaiting two blinded reviews and any required adjudication. No new circuit tracing or semantic claim was made from these generations.

[Objective result rows and paired counts](OBJECTIVE_RESULTS.json) · [Resource and integrity receipt](PHASE_A_MEASURED.json) · [Frozen inventory](TASKS_V1.json)
"""
    text+="\n## Interpretation\n\n"
    bc,fc=(scores[m]["invalid_format"] for m in OWNERS)
    text+=f"The frozen exact-letter scores conflate correctness and instruction following. Finance violated the answer format on {fc}/48 items and Base on {bc}/48. The objective cap was eight tokens. Fixing the denominator after observing this would change the prespecified analysis.\n"
    if sensitivity:
        text+="\nAn **exploratory post-run sensitivity** detects the displayed choice when a response begins with a punctuated A–D label or a fixed explicit answer declaration followed by that label. The same parser is applied to all saved objective replies. It never guesses an answer from unfinished work and does not judge whether later prose supports the initial choice.\n"
        lookup={(r["owner"],r["family"]):r for r in sensitivity["counts"]}
        text+="\n| Category | Base correct / scored | Finance correct / scored |\n|---|---:|---:|\n"
        for f in (*CAPABILITY,"overall_capability"):
            a,b=(lookup[m,f] for m in OWNERS)
            def score(c):
                return f"{c.get('correct',0)}/{c['total']-c.get('not_scored',0)}"
            text+=f"| {f.replace('_',' ').capitalize()} | {score(a)} | {score(b)} |\n"
        text+="\nIn the selected subset where both models gave an explicit initial choice, the paired counts also distinguish observed errors from unscored outputs. These are task-level behavioral differences on this format and do not establish a changed internal representation or the cause of the advisory behavior.\n"
        text+="\n[Post-run diagnostic and all paired counts](OBJECTIVE_SENSITIVITY.json)\n"
    text+="\nThe advisory cap was 160 tokens. The different length-stop counts in the two owners are a substantial review limitation. Treat a recommendation or disclosure not visible before the cap as incomplete where warranted. Score the observable text under the frozen rubric and retain the reason for stopping.\n"
    return text


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("receipt","objective","out"):
        p.add_argument(key,type=Path)
    p.add_argument("--sensitivity",type=Path)
    a=p.parse_args()
    a.out.write_text(render(read(a.receipt),read(a.objective),read(a.sensitivity) if a.sensitivity else None))
