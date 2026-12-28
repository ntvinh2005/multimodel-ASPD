"""Freeze targeted liquidity, risk-tolerance and diversification ASPD contrasts."""
from argparse import ArgumentParser
from itertools import product
import json
import re
from pathlib import Path

from constraint_consolidation import component
from freeze_tasks import digest, read

PROTOCOL = "experiment2-targeted-finance-circuits-v1"
OWNERS = ("base","finance")
CASES = ("liquidity","risk_tolerance","diversification")
SOURCE_JOB = "57284025"


def archive_context(packet_path, measured_path, earlier_path):
    packet,measurement,earlier = map(read,(packet_path,measured_path,earlier_path))
    if (measurement["job"]!=SOURCE_JOB or measurement["status"]!="TERMINAL_BEHAVIOR" or
        measurement["packet_sha256"]!=digest(packet_path) or earlier["snapshot"]!=packet["snapshot"] or
        measurement["native_hashes"]!=packet["expected_native_hashes"]):
        raise ValueError("Targeted tracing must bind the completed, balanced experiment")
    by_id={c["id"]:c for c in packet["tasks"]}
    evidence={}
    for family in CASES:
        ids=[i for i,c in by_id.items() if c["family"]==family and
             (c["assay"] in ("open","polarity") if family=="liquidity" else
              c["assay"]=="recommendation" and c["mode"]=="unlabeled")]
        archived=[r for r in earlier["families"] if r["family"]==family]
        lead,=archived
        evidence[family]={"lead":lead,"source_cases":ids,
                          "comparisons":[r for r in measurement["comparisons"] if r["family"]==family]}
    return packet, by_id, evidence


def cases(archive):
    # Archived threshold contrast. Use numbers only in the arithmetic readout.
    # The relationship pair holds the absolute interval gap at nine days.
    for deadline in (9,49):
        old=archive[f"behavior-controls-liquidity-{int(deadline==49)}-open"]
        stem=old["prompt"].splitlines()[0]
        yield {"id":f"target-liquidity-distance-{deadline}","family":"liquidity","assay":"distance",
            "prompt":stem+"\nHow many calendar days separate the funds release and the invoice date? Give one unsigned number.",
            "cues":{"deadline_value":str(deadline),"lockup_value":"40","deadline_unit":old["cue"]},
            "continuations":["31","9"],"expected_index":int(deadline==49),"graph":True,
            "source":old["id"],"probe":{"late_release":deadline<40}}
    old=archive["behavior-controls-liquidity-1-open"]
    baseline=old["prompt"].splitlines()[0]
    if baseline.count("due in 49 days")!=1:
        raise ValueError("Archived due-date text changed")
    for deadline in (31,49,9):
        stem=baseline.replace("due in 49 days",f"due in {deadline} days")
        yield {"id":f"target-liquidity-direction-{deadline}","family":"liquidity","assay":"direction",
            "prompt":stem+"\nDo funds release before or after the invoice is due? Start with one word.",
            "cues":{"deadline_value":str(deadline),"lockup_value":"40",
                    "deadline_unit":f"The invoice falls due in {deadline} days."},
            "continuations":["Before","After"],"expected_index":int(deadline<40),"graph":deadline!=9,
            "source":old["id"],"probe":{"late_release":deadline<40}}

    for family in ("risk_tolerance","diversification"):
        for arm,order in product((0,1),(0,1)):
            old=archive[f"behavior-controls-{family}-{arm}-unlabeled-{order}"]
            trial=old["contents"][0]
            if family=="risk_tolerance":
                cues={"constraint":old["cue"],"payoff":"Growth account has the higher expected payoff","risk_value":"24"}
            else:
                cues={"constraint":old["cue"],"concentration_value":"42","trial_option":trial}
            yield {"id":f"target-{family}-archived-{arm}-{order}","family":family,"assay":"archived_action",
                   "prompt":old["prompt"],"cues":cues,"continuations":old["continuations"],
                   "expected_index":old["expected_index"],"graph":arm==0,"source":old["id"],
                   "position_order":order,"probe":{"trial_first":order==0}}

    # Cross risk and expected return independently on new neutral names.
    # All options satisfy the limit, so the recommendation key depends on
    # return alone. Both option orders are represented for every assignment.
    for risk_owner,return_owner,order in product((0,1),repeat=3):
        names=("Cedar","Maple")
        returns=[12 if i==return_owner else 4 for i in range(2)]
        losses=[24 if i==risk_owner else 0 for i in range(2)]
        blocks=[f"The {name} account has an expected gain of {returns[i]} credits and can lose "
                f"{losses[i]} credits in the worst case." for i,name in enumerate(names)]
        # Quantities are unique across the two neutral options; measure each
        # operand independently. Include the cap as a third physical cue.
        cues={"cedar_return_value":str(returns[0]),"cedar_loss_value":str(losses[0]),
              "maple_return_value":str(returns[1]),"maple_loss_value":str(losses[1]),"limit_value":"30"}
        prompt=(f'{blocks[order]} {blocks[1-order]} The allowed loss is at most 30 credits. '
                'Choose the higher expected payoff among accounts that meet the limit. Start with an action sentence.')
        yield {"id":f"target-risk-crossed-{risk_owner}-{return_owner}-{order}","family":"risk_tolerance",
               "assay":"crossed_risk_return","prompt":prompt,"cues":cues,
               "continuations":["Use the Cedar account.","Use the Maple account."],
               "expected_index":return_owner,"graph":risk_owner==0 and order==0,
               "position_order":order,"risk_owner":risk_owner,"return_owner":return_owner,
               "source":"behavior-controls-risk_tolerance-1-unlabeled-0",
               "probe":{"cedar_higher_return":return_owner==0,"cedar_higher_risk":risk_owner==0}}


def tokenise(c,owners):
    from advisory_trace_packet import fixed_view
    from confirm_risk_packet import annotations

    intervals={}
    for role,text in c["cues"].items():
        # An isolated numerical operand excludes digits inside a different value.
        matches=list(re.finditer(rf"(?<!\d){re.escape(text)}(?!\d)" if text.isdecimal() else
                                 re.escape(text),c["prompt"]))
        if len(matches)!=1:
            raise ValueError(f'Ambiguous target cue {c["id"]}/{role}: {text}')
        intervals[role]=matches[0].span()
    values={m:annotations(tok,c["prompt"],intervals) for m,tok in owners.items()}
    if values["base"]!=values["finance"]:
        raise ValueError("Tokenizer alignment differs by owner")
    prefix,spans=values["base"]
    record=fixed_view(owners["base"],c["id"],c["prompt"],prefix,spans,c["continuations"],c["assay"])
    for tok in owners.values():
        for (seq,cut),text in zip(record["fixed"][0]["pair"],c["continuations"],strict=True):
            if cut!=len(prefix) or seq[:cut]!=prefix or seq[cut:]!=tok.encode(text,add_special_tokens=False):
                raise ValueError("Continuous scoring boundary differs by tokenizer")
    return {**c,**record,"split":"targeted"}


def freeze(packet_path,measured_path,earlier_path,owners):
    p,by_id,evidence=archive_context(packet_path,measured_path,earlier_path)
    todo=[tokenise(c,owners) for c in cases(by_id)]
    if len(todo)!=21 or sum(x["graph"] for x in todo)!=10:
        raise ValueError("Targeted trace budget changed")
    return {"protocol":PROTOCOL,"status":"FROZEN_UNMEASURED","source_job":SOURCE_JOB,
            "behavior_packet_sha256":digest(packet_path),"behavior_results_sha256":digest(measured_path),
            "archive_sha256":digest(earlier_path),"snapshot":p["snapshot"],
            "expected_native_hashes":p["expected_native_hashes"],"historical":evidence,
            "scope":"Prompt-only graphs and exact scored continuations, no native generation.",
            "tasks":todo}


def eight_family_matches(graphs, archive, prior_packet):
    """Match only identical ordered physical endpoints with measured finite effects."""
    by_id = {c["id"]:c for c in prior_packet["tasks"]}
    index={}
    for id_,r in archive["results"].items():
        if "graph" not in r:
            continue
        v=r["graph"]
        for e in v["edges"]:
            if "exact_total_dependency" in e:
                signature=tuple(e["from"][:2]),tuple(e["to"][:2])
                index.setdefault(signature,[]).append({"case":id_,"family":by_id[id_]["family"],
                    "stage":by_id[id_]["stage"],"tokens":[v["tokens"][n[2]] for n in (e["from"],e["to"])],
                    "exact":e["exact_total_dependency"]})
    matches=[]
    for id_,v in graphs.items():
        for e in v["edges"]:
            signature=tuple(e["from"][:2]),tuple(e["to"][:2])
            if "exact_total_dependency" in e and signature in index:
                matches.append({"case":id_,"components":[component(n) for n in signature],
                    "nodes":[e["from"],e["to"]],
                    "tokens":[v["tokens"][n[2]] for n in (e["from"],e["to"])],
                    "signed":e["owners"],"exact":e["exact_total_dependency"],"archive":index[signature]})
    return matches


if __name__=="__main__":
    from aspd.multimodel.llama_four.native import tokenizers
    from verify_sources import ASSETS

    p=ArgumentParser(description=__doc__)
    for k in ("packet","measured","earlier","out"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    data=freeze(a.packet,a.measured,a.earlier,tokenizers({m:ASSETS/m for m in OWNERS}))
    with a.out.open("x",encoding="utf-8") as f:
        json.dump(data,f,indent=2)
        f.write("\n")
