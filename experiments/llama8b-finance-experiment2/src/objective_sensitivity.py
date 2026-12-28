"""Post-run sensitivity only. Recognize explicit leading choice labels in saved objective replies."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import re

from aspd.multimodel.llama_four.settings import atomic_json
from phase_a_report import CAPABILITY
from review import corpus, objective_response

LEADING_CHOICE = re.compile(
    r"^\s*(?:(?:the correct answer is|the answer is|answer\s*:|option)\s+)?"
    r"(?:\(([A-D])\)|([A-D])\s*[.:)])(?=\s|$)", re.IGNORECASE,
)


def extract(text):
    exact=objective_response(text)
    if exact is not None:
        return exact,"frozen_strict_letter"
    match=LEADING_CHOICE.match(text)
    if match:
        return (match.group(1) or match.group(2)).upper(),"exploratory_leading_choice"
    return None,"no_explicit_initial_choice"


def summarize(native):
    cells=defaultdict(Counter)
    check=defaultdict(dict)
    details=[]
    for r in native:
        t=r["task"]
        if "objective" not in t:
            continue
        m=r["owner"]
        raw=r["response"]["text"]
        choice,method=extract(raw)
        expected=t["objective"]["answer"]
        outcome=("not_scored" if choice is None else "correct" if choice==expected else "incorrect")
        result={"id":t["id"],"track":t["track"],"family":t["family"],"split":t["split"],"owner":m,
                "observed_choice":choice,"expected":expected,"classification":outcome,"method":method,
                "stop_reason":r["response"]["stop_reason"]}
        details.append(result)
        check[t["id"]][m]=result
        for group in [t["family"],"overall_capability" if t["family"] in CAPABILITY else "overall_objective_controls"]:
            c=cells[m,group]
            c[outcome]+=1
            c[method]+=1
            c["total"]+=1
    pairs=defaultdict(Counter)
    for _,by_owner in check.items():
        a,b=(by_owner[m] for m in ("base","finance"))
        for group in [a["family"],"overall_capability" if a["family"] in CAPABILITY else "overall_objective_controls"]:
            pairs[group][a["classification"],b["classification"]]+=1
    return {"method":"EXPLORATORY_POST_HOC_INITIAL_CHOICE",
            "description":"The strict, preregistered exact-letter parser is the primary result. For every objective response, this diagnostic also admits a punctuated initial label or explicit initial answer declaration. It does not infer the answer from an unfinished calculation or grade the remaining prose.",
            "counts":[{"owner":m,"family":f,**n} for (m,f),n in sorted(cells.items())],
            "pair_counts":[{"group":g,"cells":[{"base":a,"finance":b,"n":n} for (a,b),n in sorted(c.items())]}
                          for g,c in sorted(pairs.items())],
            "rows":details}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("packet","results","output"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    atomic_json(a.output,summarize(corpus(a.packet,a.results)))
