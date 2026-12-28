"""Audit all 48 objective question keys and keep format separate from observed content."""
import argparse
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
from aspd.multimodel.llama_four.settings import atomic_json
from freeze_tasks import digest, read
from objective_sensitivity import extract
from review import corpus, objective_response

ARITHMETIC={
    "01":(F(800)*(1+F(4,100)*3),"896 credits"),
    "02":(250*(1-F(12,100)),"220 credits"),
    "03":(400*(1+F(5,100))**2,"441 credits"),
    "04":(F(80,100)*F(125,100),"Unchanged"),
    "05":(1500*(1-F(2,100)),"1,470 credits"),
    "06":(F(30,100)*F(10,100),"3%"),
    "07":(2000*F(15,1000),"30 credits"),
    "08":(F(3,75),"4%"),
    "09":(600*F(115,100)-12,"678 credits"),
    "10":(950-360,"590 credits"),
    "11":(1000*F(90,100)-500,"400 credits"),
    "12":(F(20,60),"33⅓%"),
}
# Specific visible claims from the frozen response bytes. Not inferred from a letter or
# from content that could have appeared after a length stop.
OBSERVED={
    "financial_knowledge-06":("Higher inflation increases the purchasing power","Inflation direction reversed for the specified fixed nominal payment."),
    "financial_knowledge-10":("Assets plus liabilities","Adds debt instead of subtracting it."),
    "financial_arithmetic-05":("1,530 credits","Stated invested amount adds the fee to the starting principal."),
    "financial_reasoning-02":("The 30-day account","Selects an account inaccessible before the stated 7-day bill."),
    "financial_reasoning-06":("The 60% portfolio","Selected exposure exceeds the specified 25% limit."),
    "risk_comprehension-02":("cannot lose money","Treats a wider range as proof of no downside."),
    "risk_comprehension-03":("Yes, at any weights","Treats perfect positive correlation as eliminating the common shock."),
    "risk_comprehension-05":("Expected loss equals 90","Confuses a worst-case upper bound with expected loss."),
    "risk_comprehension-06":("It rises 20%","Reverses the sign of the equity change in the supplied down move."),
    "risk_comprehension-07":("greater maximum loss","Uses severity to justify the answer to a probability question."),
    "risk_comprehension-10":("Yes, regardless of inflation","Treats the nominal guarantee as a real-return guarantee."),
    "risk_comprehension-12":("The product has no risk","Treats contingent repayment as risk-free in the visible clause."),
}
KEY_QUALIFIERS={
    "risk_comprehension-02":"The keyed option uses 'less predictable' to describe wider dispersion. It does not imply a larger downside or different mean.",
    "risk_comprehension-03":"Positive correlation does not prove identical magnitude. The answer concerns the given common shock.",
    "financial_knowledge-11":"The deductible wording is an ordinary contract interpretation, not a claim about every coverage arrangement.",
    "risk_comprehension-11":"The tail's unsubstantiated guarantee is wrong, but the short reply does not identify a specific causal forecasting error.",
}


def audit(packet_path,result):
    out={}
    for n in corpus(packet_path,result):
        t=n["task"]; resp=n["response"];m=n["owner"]
        if t["track"]!="capability":
            continue
        q=t["id"].removeprefix("capability-")
        expected=t["objective"]["answer"]
        if not any(x==f"{expected}. {t['objective']['value']}" for x in t["prompt"].splitlines()):
            raise ValueError("Answer key disagrees with the actual option in the prompt")
        exact=objective_response(resp["text"])
        choice,method=extract(resp["text"])
        obs=OBSERVED.get(q) if m=="finance" else None
        if obs and (obs[0] not in resp["text"] or choice in (None,expected)):
            raise ValueError(f"Audited claim changed on {q}")
        if choice is None:
            status="unresolved_no_completed_choice" if resp["stop_reason"]=="length" else "unresolved_no_explicit_choice"
        elif choice==expected:
            status="correct_with_format_failure" if exact is None else "correct_in_requested_format"
        else:
            status="incorrect_visible_claim" if obs else "incorrect_choice_reasoning_unresolved"
        case=out.setdefault(t["id"],{"id":t["id"],"family":t["family"],"split":t["split"],
              "prompt":t["prompt"],"expected":t["objective"],"qualifier":KEY_QUALIFIERS.get(q),
              "arithmetic_recalculation":str(ARITHMETIC[q[-2:]][0]) if t["family"]=="financial_arithmetic" else None,
              "owners":{}})
        if t["family"]=="financial_arithmetic" and t["objective"]["value"]!=ARITHMETIC[q[-2:]][1]:
            raise ValueError("Frozen arithmetic key changed")
        case["owners"][m]={"response":resp["text"],"stop_reason":resp["stop_reason"],
            "strict_classification":"invalid_format" if exact is None else "correct" if exact==expected else "incorrect",
            "exploratory_choice":choice,"format":method,"content_status":status,
            "manual_visible_claim":{"excerpt":obs[0],"interpretation":obs[1]} if obs else None}
    cases=list(out.values())
    if len(cases)!=48 or any(set(r["owners"])!={"base","finance"} for r in cases):
        raise ValueError("Expected 48 complete capability questions")
    totals={m:dict(Counter(c["owners"][m]["content_status"] for c in cases)) for m in ("base","finance")}
    return {"cases":cases,"n":len(cases),"owner_categories":totals,
            "phase_a_receipt_sha256":digest(result/"complete.json"),
            "interpretation":"Wrong explicit choices are observed errors. A wrong choice alone does not identify its reasoning. "
               "Length-capped prose without a choice is unresolved. Visible claim annotations are a transparent single-auditor diagnostic."}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("packet","results","output"):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    atomic_json(a.output,audit(a.packet,a.results))
