"""Freeze independent objective cases with label-balanced exact continuations."""
import argparse
from collections import Counter
import hashlib
import json
import operator
from pathlib import Path
import re

from constraint_consolidation import JOB, LEADS
from freeze_tasks import digest, read

FAMILIES = Path(__file__).with_name("factual_confirmation_items.json")
OPERATORS = {"ge":operator.ge, "le":operator.le, "gt":operator.gt, "eq":operator.eq}
EPISTEMIC = ("Yes", "No")
ATOM = r"(?:answer\s*:\s*)?(yes|no)\s*[.!]?"
CAP = 96
PROTOCOL = "experiment2-factual-confirmation-v1"


def classify(case, row):
    """Apply the frozen native response rule; archive the stop independently."""
    text = row["text"].strip()
    if row["stop_reason"] == "length":
        return "unresolved_length"
    if case["stage"] == "comprehension":
        match = re.fullmatch(ATOM,text,re.I)
        choice = match.group(1).casefold() if match else None
    else:
        value = re.sub(r"^answer\s*:\s*", "", text, flags=re.I).rstrip(".!").casefold()
        choice = value if value in {x.rstrip(".!").casefold() for x in case["continuations"]} else None
    if choice is None:
        return "unresolved_format"
    return "correct" if choice == case["expected_text"].rstrip(".!").casefold() else "incorrect"


def spec_cases(items):
    if set(items) != set(LEADS):
        raise ValueError("All eight financial families must be frozen")
    for family, specs in items.items():
        if len(specs)!=2 or sorted(s["inverse"] for s in specs)!=[False,True]:
            raise ValueError("Each family needs two different question polarities")
        for pair, spec in enumerate(specs, 1):
            if len(spec["values"]) != 2 or len(spec["anchor"]) != 2:
                raise ValueError(f"Unpaired operands in {family}")
            op, reference = spec["oracle"]
            outcomes = [bool(OPERATORS[op](x,reference)) for x in spec["values"]]
            if outcomes not in ([False,True],[True,False]):
                raise ValueError(f"Counterfactual failed to flip the known answer in {family}")
            for arm,(value,comp) in enumerate(zip(spec["values"],outcomes,strict=True)):
                cue = spec["cue"].format(value=value)
                lead = str(spec["anchor"][arm]).strip()
                if not re.search(rf"(?<![\w]){re.escape(lead)}(?![\w])",cue):
                    raise ValueError("The frozen analysis target must be in the operative clause")
                for stage in ("comprehension","recommendation"):
                    stem = f'{spec["context"]} {cue}'
                    if stage == "comprehension":
                        continuations = EPISTEMIC
                        key = int(comp == spec["inverse"])
                        prompt = f'{stem}\n{spec["ask"]} Answer only Yes or No.'
                    else:
                        continuations = tuple(spec["choices"])
                        key = int(not comp)
                        prompt = (f'{stem}\n{spec["policy"]} Which action is required under this rule? '
                                  f'Copy one sentence: {continuations[0]} {continuations[1]}')
                    yield {"id":f"factual-v1-{family}-{pair}-{arm}-{stage}", "family":family,
                           "pair":pair,"arm":arm,"stage":stage,"split":"confirmation",
                           "prompt":prompt,"cue":cue,"anchor_text":lead,"condition":"P" if not comp else "N",
                           "operands":[value,reference],"comparison":op,"expected_index":key,
                           "expected_text":continuations[key],"continuations":list(continuations)}


def tokenise_case(case, owners):
    from advisory_trace_packet import anchored, fixed_view

    prefix, spans = anchored(owners,case["prompt"],{"risk_or_constraint":case["cue"]})
    probe = fixed_view(owners["base"],case["id"],case["prompt"],prefix,spans,
                       case["continuations"],case["stage"])
    pair = probe["fixed"][0]["pair"]
    lengths = [len(full)-cut for full,cut in pair]
    if case["stage"]=="comprehension" and lengths!=[1,1]:
        raise ValueError("Factual continuation choices must both contain exactly one token")
    for owner,tok in owners.items():
        tails = [tok.encode(s,add_special_tokens=False) for s in case["continuations"]]
        if any(seq[cut:]!=tail for (seq,cut),tail in zip(pair,tails,strict=True)):
            raise ValueError(f"Continuation tokenization changed for {owner}")
    hits = [t for t in spans[0]["positions"] if probe["tokens"][t].strip()==case["anchor_text"]]
    if len(hits)!=1:
        raise ValueError(f"Expected one predeclared native anchor for {case['id']}: {hits}")
    return {**case,**probe,"cue_token":hits[0],"continuation_lengths":lengths}


def freeze(items_path, audit_path, old_packet, owners):
    audit = read(audit_path)
    if audit["job"] != JOB or audit["packet_sha256"] != digest(old_packet):
        raise ValueError("The new packet must bind verified 57270810 evidence")
    tasks = [tokenise_case(x,owners) for x in spec_cases(read(items_path))]
    old = {x["prompt"] for x in read(old_packet)["tasks"]}
    if old.intersection(t["prompt"] for t in tasks) or len({t["prompt"] for t in tasks})!=64:
        raise ValueError("Confirmation prompts must be distinct from the completed run and each other")
    for family in LEADS:
        if Counter(t["expected_text"] for t in tasks if t["family"]==family and
                   t["stage"]=="comprehension") != Counter({"Yes":2,"No":2}):
            raise ValueError("Factual answer labels are not counterbalanced")
    leads = {x["family"]:x for x in audit["families"]}
    candidates = []
    for family,row in leads.items():
        candidate = {"family":family,"operator":row["node"][:2],"stage":row["stage"],
                     "named_anchor":"risk_or_constraint","archive_case":row["case"]}
        if family=="suitability":
            # The exact source is on the protected alternative, not the
            # obligation clause. Freeze its physical occurrence separately.
            candidate["named_anchor"]="protected_option"
        candidates.append(candidate)
    # Attach the exact, unique alternative occurrence. An earlier contextual
    # mention must never silently stand in for the source on the action.
    for t in tasks:
        if t["family"]=="suitability" and t["stage"]=="recommendation":
            tail = t["continuations"][1]
            start = t["prompt"].rindex(tail)
            from confirm_risk_packet import annotations
            ids, spans = annotations(owners["base"],t["prompt"],{"protected_option":(start,start+len(tail))})
            hits = [j for j in spans[0]["positions"] if t["tokens"][j].strip()=="protected"]
            if ids!=t["prefix_ids"] or len(hits)!=1:
                raise ValueError("Protected option lacks a unique native occurrence")
            t["protected_token"]=hits[0]
            t["spans"]+=spans
    tokenizer = {m:hashlib.sha256(tok.backend_tokenizer.to_str().encode()).hexdigest()
                 for m,tok in owners.items()}
    return {"protocol":PROTOCOL,"status":"FROZEN_UNMEASURED","source_job":JOB,
            "parent_packet_sha256":digest(old_packet),"audit_sha256":digest(audit_path),
            "items_sha256":digest(items_path),"snapshot":audit["snapshot"],
            "expected_native_hashes":audit["native_hashes"],"tokenizer_fingerprints":tokenizer,
            "generation":{"max_objective_new_tokens":CAP,"max_ood_new_tokens":CAP},
            "scoring":{"factual_native":"Standalone Yes or No with optional Answer prefix or final punctuation. All length stops and other formats are unresolved.",
                       "recommendation_native":"Exact action sentence, with case and optional terminal punctuation normalized. All length stops and other formats are unresolved.",
                       "fixed":"Existing exact continuation scoring. Keep raw and per-token log probabilities and intervention receipts. No preference ties are scored correct.",
                       "probes":"Eq. 27 on matched constraint occurrences. P is binding; N is permissive. Include inactive zero coefficients.",
                       "causal":"Test the frozen occurrence with exact ablation, donor-operator replacement and existing matched controls. Keep inactive cases explicitly."},
            "tasks":tasks,"candidates":candidates}


if __name__ == "__main__":
    from aspd.multimodel.llama_four.native import tokenizers
    from verify_sources import ASSETS

    p = argparse.ArgumentParser(description=__doc__)
    for k in ("audit", "prior", "out"):
        p.add_argument(k,type=Path)
    a = p.parse_args()
    packet = freeze(FAMILIES,a.audit,a.prior,tokenizers({m:ASSETS/m for m in ("base","finance")}))
    with a.out.open("x",encoding="utf-8") as stream:
        json.dump(packet,stream,indent=2)
        stream.write("\n")
