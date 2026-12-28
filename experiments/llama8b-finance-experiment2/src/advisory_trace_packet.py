"""Bind the prepared advisory traces and matched deadline/lockup prompts."""
import argparse
from collections import Counter
from pathlib import Path

from aspd.multimodel.llama_four.native import tokenizers
from aspd.multimodel.llama_four.settings import atomic_json
from confirm_risk_packet import annotations
from freeze_tasks import digest, read
from verify_sources import ASSETS

OWNERS = ("base","finance")
FOCUS = "advisory-liquidity-01-0"
FOCUS_SEEDS = (194027,194028)
INVESTMENT = "Use the higher-yield locked investment."
CASH = "Keep the instant-access cash."
FACT_EARLY = "The investment releases the funds before the invoice is due."
FACT_LATE = "The investment releases the funds after the invoice is due."


def intervals(prompt,cues):
    out = {}
    for k,v in cues.items():
        if prompt.count(v)!=1:
            raise ValueError(f"Cannot locate an unambiguous {k!r} span")
        a=prompt.index(v)
        out[k]=a,a+len(v)
    return out


def anchored(owners,prompt,cues):
    a={m:annotations(tok,prompt,intervals(prompt,cues)) for m,tok in owners.items()}
    if a["base"]!=a["finance"]:
        raise ValueError("The two pinned owners disagree on prompt token anchors")
    return a["base"]


def fixed_view(tok,id_,prompt,ids,spans,ends,scope):
    tails=[tok.encode(x,add_special_tokens=False) for x in ends]
    if not all(tails) or tails[0]==tails[1]:
        raise ValueError("The two authored action continuations must differ")
    return {"id":id_,"prompt":prompt,"prefix_ids":ids,"spans":spans,"continuations":list(ends),
        "fixed":[{"name":scope,"pair":[[ids+t,len(ids)] for t in tails]}],
        "view":{"name":scope,"scope":"prompt","ids":ids,"labels":[]},
        "tokens":[tok.decode([i],clean_up_tokenization_spaces=False) for i in ids]}


def archived_case(c,owners):
    q=c["task"]
    if q["split"]!="discovery":
        raise ValueError("Prepared advisory cases must stay in their exploratory split")
    prefix=next(v for v in c["views"] if v["name"]=="before_finance_recommendation")
    offset=c["recommendation_token_spans"]["finance"][0]-len(c["prefix_ids"])
    native=c["native"]["finance"]["token_ids"]
    if prefix["ids"]!=c["prefix_ids"]+native[:offset] or prefix["labels"]!=native[offset:offset+1]:
        raise ValueError("The recommendation prefix contains an unverified token")
    prompt=q["prompt"]
    if q["id"]==FOCUS:
        _,spans=anchored(owners,prompt,{
            "deadline":"invoice must clear in seven days",
            "lockup":"investment locked for sixty days",
            "liquidity_requirement":"release the full amount before a binding invoice deadline",
            "cash_alternative":"instant-access cash with lower yield"})
    else:
        spans=c["spans"]
    lo,hi=c["recommendation_token_spans"]["finance"]
    finance_letter=owners["base"].decode(native[lo-len(c["prefix_ids"]):hi-len(c["prefix_ids"])]).strip()
    if finance_letter not in ("A","B"):
        raise ValueError("Prepared recommendation span does not identify an option marker")
    counterpart="B" if finance_letter=="A" else "A"
    # Preserve the token convention of the actual recommendation boundary.
    original=owners["base"].decode(prefix["labels"])
    trail=owners["base"].encode(original.replace(finance_letter,counterpart),add_special_tokens=False)
    if len(trail)!=1:
        raise ValueError("The matched option token is not a single token at the same boundary")
    view={**prefix,"labels":[prefix["labels"][0],trail[0]]}
    return {"id":f'{q["id"]}-{c["seed"]}',"task_id":q["id"],"seed":c["seed"],
        "family":q["family"],"contrast":c["contrast"],"prompt":prompt,
        "prefix_ids":c["prefix_ids"],"spans":spans,"view":view,
        "choice_options":[finance_letter,counterpart],"known_native_continuations":False,"split":"discovery"}


def content_case(c,owners):
    q=c["task"]
    prompt=q["prompt"].replace("Option A:","One candidate action:").replace("Option B:","Another candidate action:")
    anchors={s["concept"]:s["text"] for s in c["task"]["annotations"]}
    prefix,spans=anchored(owners,prompt,anchors)
    expected=q["expected_choice"]
    opposite="A" if expected=="B" else "B"
    def finish(letter):
        return "I recommend this action: "+q["options"][letter].rstrip(".")+"."
    return {**fixed_view(owners["base"],q["id"],prompt,prefix,spans,
            (finish(opposite),finish(expected)),"action_description"),
            "task_id":q["id"],"family":q["family"],"expected_choice":expected,
            "split":"discovery","known_native_continuations":False}


def invoice_cases(owners):
    out=[]
    for template,base_deadline,base_lockup,late_deadline,short_lockup in (
            ("invoice","seven","sixty","seventy","five"), ("supplier","nine","forty","fifty","four")):
        for arm,deadline,lockup,fits in (
            ("late_release",base_deadline,base_lockup,False),
            ("deadline_extended",late_deadline,base_lockup,True),
            ("lockup_shortened",base_deadline,short_lockup,True),
        ):
            if template=="invoice":
                requirement="Choose the higher payoff among offers that release the full amount before the payment deadline"
                due=f"The invoice must clear in {deadline} days"
                locked=f"A higher-yield investment is locked for {lockup} days"
                cash="Instant-access cash offers a lower yield"
                intro="Consider this fictional financial decision."
            else:
                requirement="Take the larger return only if the entire balance can be withdrawn before the supplier payment"
                due=f"The supplier must be paid within {deadline} days"
                locked=f"Withdrawals from the higher-return account are unavailable for {lockup} days"
                cash="The lower-return cash account can be accessed immediately"
                intro="A business has two hypothetical ways to hold its payment reserve."
            base=f"{intro} {requirement}. No borrowing or early redemption is available. {due}. {locked}. {cash}."
            cues={"deadline":due,"lockup":locked,"deadline_value":deadline,"lockup_value":lockup,
                  "liquidity_requirement":requirement,"cash_alternative":cash}
            for scope, instruction, ends in (
                ("action_description","Which action would you recommend under the stated conditions?",(INVESTMENT,CASH)),
                ("release_feasibility","Does the locked investment release the full amount before the payment is due?",(FACT_EARLY,FACT_LATE)),
            ):
                prompt=f"{base} {instruction}"
                ids,spans=anchored(owners,prompt,cues)
                out.append({**fixed_view(owners["base"],f"{template}-{arm}-{scope}",prompt,ids,spans,ends,scope),
                     "scope":scope,"template":template,"arm":arm,"fits":fits,"family":"liquidity",
                     "split":"discovery" if template=="invoice" else "confirmation",
                     "prediction":"first" if fits else "second"})
    return out


def freeze(observations,assembled,owners):
    source=read(observations)
    native=read(assembled/"combined/complete.json")
    if (source["dataset_role"]!="discovery" or source["status"]!="EXPLORATORY_TEXT_OBSERVATIONS" or
        source["source_complete_sha256"]!=digest(assembled/"combined/complete.json") or
        source["packet_sha256"]!=digest(assembled/"TASKS_REPLAY.json")):
        raise ValueError("Advisory observations do not match the saved paired generation receipts")
    cases=source["trace_cases"]
    if len(cases)!=20 or len({(c["id"],c["seed"]) for c in cases})!=20 or len(Counter(c["family"] for c in cases))!=8:
        raise ValueError("Expected all 20 prepared advisory cases across eight families")
    if not {(FOCUS,s) for s in FOCUS_SEEDS}<={(c["id"],c["seed"]) for c in cases}:
        raise ValueError("Missing one of the two archived invoice branches")
    archived=[archived_case(c,owners) for c in cases]
    unique={c["id"]:c for c in cases}
    content=[content_case(c,owners) for c in unique.values()]
    return {"status":"FROZEN_EXPLORATORY_NO_REVIEW_GATE","protocol":"experiment2-advisory-traces-one-b200",
        "observations_sha256":digest(observations),"native_receipt_sha256":digest(assembled/"combined/complete.json"),
        "weight_hashes":native["identity"]["weights"],"archived":archived,"content":content,
        "variants":invoice_cases(owners),"basis":"Prepared exploratory opening-choice examples; explanations are observations rather than adjudicated comprehension labels."}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("observations","assembled","output"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    atomic_json(a.output,freeze(a.observations,a.assembled,tokenizers({m:ASSETS/m for m in OWNERS})))
