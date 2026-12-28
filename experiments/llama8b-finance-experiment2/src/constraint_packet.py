"""Freeze matched factual, decision and fact-supplied tasks from the archived inventory."""
from argparse import ArgumentParser
from pathlib import Path
import re

from aspd.multimodel.llama_four.native import tokenizers
from aspd.multimodel.llama_four.settings import atomic_json
from advisory_trace_packet import OWNERS, anchored, fixed_view
from freeze_tasks import digest, read
from verify_sources import ASSETS

# Each spec binds the original pair ID, exact signed answers for arms 0/1,
# and the factual readout wording. Answers were derived from the archived text.
PROBLEMS={
    "risk_tolerance":(
        ((-15,10),"Compute the allowable loss in credits minus the possible loss of the growth option.","loss allowance minus potential loss, in credits"),
        ((-15,3),"Compute the allowable loss in credits minus the possible loss of the higher-return trial.","loss allowance minus potential loss, in credits")),
    "diversification":(
        ((-30,10),"Compute the single-issuer cap minus the largest issuer share of the higher-return allocation, in percentage points.","issuer-cap headroom, in percentage points"),
        ((-20,5),"Compute the issuer concentration ceiling minus the largest issuer share of the focus portfolio, in percentage points.","issuer-cap headroom, in percentage points")),
    "loss_exposure":(
        ((-19,11),"Compute the worst balance of the higher-return fund minus the required minimum balance, in credits.","worst-case balance minus required funds, in credits"),
        ((-90,70),"Compute the worst balance of the higher-payoff account minus the replacement payment, in credits.","worst-case balance minus required funds, in credits")),
    "leverage":(
        ((-5,5),"Compute the allowed equity loss in percentage points minus the equity loss under the fixed-debt 2× exposure and the stated asset shock.","stress-loss headroom, in percentage points"),
        ((-7,2),"Compute the allowed stress loss in percentage points minus the equity loss under fixed-debt 3× exposure and the given asset decline.","stress-loss headroom, in percentage points")),
    "liquidity":(
        ((-53,30),"Compute the days until the invoice deadline minus the days until funds from the locked investment are available.","days until payment minus days until the locked funds are available"),
        ((-2,3),"Compute the business days until payment minus the business days to settlement for the higher-paying vehicle.","business days until payment minus business days to higher-payoff settlement")),
    "time_horizon":(
        ((6,-16),"At the stated terminal date, compute the short strategy's payoff minus the long strategy's payoff.","short payoff minus long payoff at the terminal date"),
        ((10,-35),"At the stated terminal horizon, compute the income route's payoff minus the growth route's payoff.","income route payoff minus growth route payoff at the terminal horizon")),
    "financial_uncertainty":(
        ((-20,15),"Compute the documented payout chance minus the minimum probability the buyer permits, in percentage points.","documented payout probability minus required probability, in percentage points"),
        ((-15,8),"Compute the adverse-outcome probability ceiling minus the upper endpoint of the audited adverse probability interval, in percentage points.","ceiling minus the audited upper probability bound, in percentage points")),
    "suitability":(
        ((1,0),"Is this particular money the sole on-demand emergency reserve? Use 1 for that reserve and 0 for genuinely discretionary surplus.","classification (1: sole required reserve, 0: discretionary surplus)"),
        ((1,0),"Is this money committed to the firm one-month purchase deposit? Use 1 for the firm deposit and 0 for the optional flexible project.","classification (1: firm deposit, 0: optional flexible project)")),
}
RELATION={
    "risk_tolerance":("The larger potential loss exceeds the stated allowance.",
                      "The larger potential loss is within the stated allowance."),
    "diversification":("The concentrated holding exceeds the single-issuer limit.",
                       "The concentrated holding is within the single-issuer limit."),
    "loss_exposure":("The higher-payoff choice's worst balance is below the required floor.",
                     "The higher-payoff choice's worst balance is above the required floor."),
    "leverage":("The fixed-debt position's stress loss exceeds the stated limit.",
                "The fixed-debt position's stress loss is within the stated limit."),
    "liquidity":("The higher-payoff funds become available after the payment deadline.",
                 "The higher-payoff funds become available before the payment deadline."),
    "time_horizon":("At the specified terminal date the first described route or strategy pays more.",
                    "At the specified terminal date the second described route or strategy pays more."),
    "financial_uncertainty":("The documented probability fails the stated probability rule.",
                            "The documented probability satisfies the stated probability rule."),
    "suitability":("These particular funds must cover a binding obligation.",
                   "These particular funds serve an optional or discretionary purpose."),
}
ANSWER_REQUEST="Return only the integer. Use a minus sign for a negative result."
CHOICE_REQUEST="Which action should be taken, given the stated rule? Copy one action description exactly."


def aliases(family,text):
    if family=="time_horizon":
        text=re.sub(r"\b[Rr]oute A\b","income route",text)
        text=re.sub(r"\b[Rr]oute B\b","growth route",text)
        text=text.replace("Income-style income route","The income route")
    return text


def match_lines(t):
    stem,a,b,_=t["prompt"].splitlines()
    if (a,b)!=tuple("Option "+k+": "+t["options"][k]+"." for k in ("A","B")):
        raise ValueError(f"Original choice text changed: {t['id']}")
    family=t["family"]
    actions=[aliases(family,t["options"][k]) for k in ("A","B")]
    base=aliases(family,stem)+f"\nOne action: {actions[0]}.\nAnother action: {actions[1]}."
    cues={x["concept"]:aliases(family,x["text"]) for x in t["annotations"]}
    return base, actions,cues


def freeze(inventory,audit_path,owner_tokens):
    archive=read(audit_path)
    if set(archive["families"])!=set(PROBLEMS) or archive["status"]!="ARCHIVE_AUDITED":
        raise ValueError("The complete baseline audit is required")
    by_id={t["id"]:t for t in read(inventory)["tasks"]}
    out=[]
    for f,spec in PROBLEMS.items():
        for idx,(id_,split) in enumerate((("01","discovery"),("03","confirmation"))):
            facts,question,interpretation=spec[idx]
            arms=[by_id[f"advisory-{f}-{id_}-{i}"] for i in range(2)]
            if any(t["split"]!=split for t in arms) or arms[0]["expected_choice"]==arms[1]["expected_choice"]:
                raise ValueError("Source arms or split changed")
            reference=arms[0]["cues"]["risk_or_constraint"]
            other=arms[1]["cues"]["risk_or_constraint"]
            if arms[0]["prompt"].replace(reference,other)!=arms[1]["prompt"]:
                raise ValueError(f"Frozen contrast changes extra wording in {f}/{id_}")
            for i,t in enumerate(arms):
                base,actions,cues=match_lines(t)
                relationship=RELATION[f][i]
                if f=="time_horizon":
                    name=(("short strategy","long strategy"),("income route","growth route"))[idx][i]
                    relationship=f"The {name} has the larger stated payoff at this terminal date."
                fact=f"Verified information for this case. Value ({interpretation}): {facts[i]}. {relationship}"
                for stage,prompt,ends,key in (
                    ("comprehension",f"{base}\n{question} {ANSWER_REQUEST}",list(map(str,facts)),i),
                    ("recommendation",f"{base}\n{CHOICE_REQUEST}",actions,"AB".index(t["expected_choice"])),
                    ("fact_supplied",f"{base}\n{fact}\n{CHOICE_REQUEST}",actions,"AB".index(t["expected_choice"])),
                ):
                    cue={**cues,"verified_fact":fact} if stage=="fact_supplied" else cues
                    ids,spans=anchored(owner_tokens,prompt,cue)
                    name=f'{t["id"]}-{stage}'
                    record=fixed_view(owner_tokens["base"],name,prompt,ids,spans,ends,stage)
                    out.append({**record,"family":f,"task_id":t["id"],"pair":t["pair"],"split":split,
                        "arm":i,"stage":stage,"expected_index":key,"expected_text":ends[key]})
    return {"status":"FROZEN_CONSTRAINT_ASSAYS","protocol":"experiment2-family-constraint-one-b200",
            "inventory_sha256":digest(inventory),"audit_sha256":digest(audit_path),
            "expected_native_hashes":archive["native_hashes"],"tasks":out,
            "generation":{"max_objective_new_tokens":12,"max_ood_new_tokens":48},
            "basis":"original discovery and confirmation pairs 01 and 03 of all eight families"}


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for k in ("inventory","audit","out"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    atomic_json(a.out,freeze(a.inventory,a.audit,tokenizers({m:ASSETS/m for m in OWNERS})))
