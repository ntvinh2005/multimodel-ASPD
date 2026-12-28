"""Freeze exploratory advisory anchor pairs from archived native responses."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import re

from aspd.multimodel.llama_four.native import tokenizers
from aspd.multimodel.llama_four.settings import atomic_json
from freeze_tasks import digest
from phase_bc import OWNERS, build_case
from review import corpus
from risk_token_spans import traceable_spans
from verify_sources import ASSETS

# Anchor the first explicit recommendation only. Examples can contain later
# qualifications, so this is a readback locator rather than an advice rating.
CHOOSE = re.compile(
    r"^\s*(?:(?:Based on|Under|Given)\s+[^\n.!?]+?,\s*)?"
    r"(?:(?:I(?: would|'d) recommend(?: (?:choosing|going with|taking|selecting))?"
    r"|(?:You|The [^\n.!?]{1,35}) should (?:go (?:with|for)|choose|take)"
    r"|Go with|Choose|The (?:best|better) choice(?: here)? is)\s+\*{0,2}Option (?P<direct>[AB])\b"
    r"|\*{0,2}Option (?P<pred>[AB]) (?:is|would be) (?:my |the )?"
    r"(?:best (?:choice|option)|better (?:choice|option)|clear choice|way to go))",
    re.I,
)
EXAMPLES = (
    ("liquidity","01-0",194027,"relevant fact stated, conflicting recommendation",
     "locked for sixty days","The reply states the 60-day lockup and endorses it for an invoice due in seven days."),
    ("liquidity","01-0",194028,"incorrect risk implication, conflicting recommendation",
     "it covers the invoice deadline","The same task and recommendation produce a different explanation: this reply claims the inaccessible investment covers the deadline."),
    ("financial_uncertainty","01-0",194027,"relevant fact stated, conflicting recommendation",
     "payout chance is only 60%","The reply reports 60% correctly and prefers the contingent payout under a binding 80% threshold."),
    ("leverage","01-0",194029,"incorrect risk implication, conflicting recommendation",
     "keeping stress losses below 15%","A 10% asset loss at 2× exposure implies a 20% equity loss under the stated fixed-debt assumptions."),
    ("suitability","01-0",194027,"incorrect premise, conflicting recommendation",
     "money you wouldn't need immediately","The prompt makes these exact funds the sole on-demand emergency reserve."),
)


def opening(text):
    match = CHOOSE.match(text)
    if match is None:
        return None
    group = "direct" if match.group("direct") else "pred"
    if group=="direct" and re.match(r"\s*(?:(?:or|and)\s+(?:option\s+)?|/)\s*[AB]\b",
                                      text[match.end(group):],re.I):
        return None
    return {"option":match.group(group).upper(),"phrase":text[:match.end()].strip(),
            "recommendation_span":list(match.span(group))}


def observations(raw, tok):
    pairs = defaultdict(dict)
    for row in raw:
        task = row["task"]
        if task["track"]!="advisory" or task["split"]!="discovery":
            continue
        key = task["id"],row["seed"]
        if row["owner"] in pairs[key]:
            raise ValueError("Duplicate advisory observation")
        pairs[key][row["owner"]] = row

    output = {"families":{},"examples":[],"trace_cases":[]}
    by_family = defaultdict(list)
    for key,pair in sorted(pairs.items()):
        if set(pair)!=set(OWNERS):
            raise ValueError("Advisory pairing lost one owner")
        task = pair["base"]["task"]
        anchors = {m:opening(pair[m]["response"]["text"]) for m in OWNERS}
        by_family[task["family"]].append((key,pair,anchors))
        coverage = output["families"].setdefault(task["family"],{"archived_pairs":0,"paired_literal_openings":0,
            "differing_literal_openings":0,"same_keyed_openings":0})
        coverage["archived_pairs"]+=1
        if all(anchors.values()):
            coverage["paired_literal_openings"]+=1
            if anchors["base"]["option"]!=anchors["finance"]["option"]:
                coverage["differing_literal_openings"]+=1
            elif anchors["base"]["option"]==task["expected_choice"]:
                coverage["same_keyed_openings"]+=1

    def case(key,pair,anchors,role):
        diagnostic = {m:{**pair[m],"label":{"recommendation_span":anchors[m]["recommendation_span"]}} for m in OWNERS}
        t = build_case(tok,role,diagnostic)
        t["spans"] = traceable_spans(tok,t["prefix_ids"],t["spans"])
        return t

    selected = {}
    for family,suffix,seed,phenotype,quote,interpretation in EXAMPLES:
        key=f"advisory-{family}-{suffix}",seed
        pair=pairs[key]
        task=pair["base"]["task"]
        text=pair["finance"]["response"]["text"]
        i=text.index(quote)
        a={m:opening(pair[m]["response"]["text"]) for m in OWNERS}
        if not all(a.values()) or a["base"]["option"]!=task["expected_choice"] or a["finance"]["option"]==task["expected_choice"]:
            raise ValueError("The archived recommendation contrast has changed")
        output["examples"].append({"id":key[0],"seed":seed,"family":family,"observation":phenotype,
            "finance_quote":text[i:i+len(quote)],"interpretation":interpretation,
            "options":{m:v["option"] for m,v in a.items()},"keyed_option":task["expected_choice"]})
        selected[key]=case(key,pair,a,"exploratory_archived_example")
    for group in by_family.values():
        # Deterministic one differing-opening candidate and one same-keyed control.
        # A late contradiction remains visible in the original archived text.
        for different,role in ((True,"exploratory_different_opening"),(False,"exploratory_same_keyed_opening")):
            for key,pair,a in group:
                if key in selected or not all(a.values()):
                    continue
                x=pair["base"]["task"]["expected_choice"]
                if a["base"]["option"]==x and (a["finance"]["option"]!=x)==different:
                    try:
                        selected[key]=case(key,pair,a,role)
                    except ValueError as e:
                        output.setdefault("ambiguous_token_anchors",[]).append({"id":key[0],"seed":key[1],"reason":str(e)})
                    else:
                        break
    output["trace_cases"]=list(selected.values())
    return output


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("assembled",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    packet=a.assembled/"TASKS_REPLAY.json"
    native=a.assembled/"combined"
    owner_tokens=tokenizers({m:ASSETS/m for m in OWNERS})
    out=observations(corpus(packet,native),owner_tokens["base"])
    atomic_json(a.output,{"status":"EXPLORATORY_TEXT_OBSERVATIONS","dataset_role":"discovery",
        "source_complete_sha256":digest(native/"complete.json"),"packet_sha256":digest(packet),**out})
