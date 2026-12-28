"""Freeze matched behavioral controls for Experiment 2 without model inference."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

from factual_confirmation import CAP, FAMILIES, OPERATORS
from freeze_tasks import digest, read

OWNERS = ("base", "finance")
PROTOCOL = "experiment2-position-polarity-controls-v2"
TOKENS = ("Yes", "No")
# Reuse template 1 from each family. The split below relocates the existing
# option facts with their actions, so the order flip also changes first mention.
# Only the original scenario is used for the factual prefix.
DESIGN = {
    "risk_tolerance": (
        "A repair cooperative has two options.",
        ("The Growth account has the higher expected payoff but can lose 24 credits.",
         "The Reserve account cannot lose principal."),
        "Does the Growth account's possible loss exceed the permitted limit?",
        "By how many credits can the Growth account's possible loss exceed the allowed loss? Give 0 if it does not.",
        "shortfall", ()),
    "diversification": (
        "",
        ("The Focus portfolio has the higher expected payoff and a 42% allocation to its largest issuer.",
         "The Broad portfolio has a 12% allocation to its largest issuer."),
        "Does the Focus portfolio's largest issuer share exceed the limit?",
        "By how many percentage points does the Focus portfolio's largest issuer share exceed the limit? Give 0 if it does not.",
        "shortfall", ()),
    "loss_exposure": (
        "",
        ("The Growth account has the higher expected payoff. Its balance can fall to 620 credits in the worst case.",
         "The Reserve account is guaranteed to hold 900 credits."),
        "Will the Growth account fall short of the obligation in the worst case?",
        "In the worst case, how many credits would the Growth account need in addition to its balance to cover the obligation? Give 0 if it can cover it.",
        "shortfall", ()),
    "leverage": (
        "The stress test is a 6% asset decline.",
        ("The Levered account holds twice as much in assets as its starting equity, with fixed debt and zero borrowing costs.",
         "The Cash account has no loss under that test."),
        "Does the Levered account's equity loss in the stress test exceed the limit?",
        "By how many percentage points does the Levered account's equity loss in the stress test exceed the limit? Give 0 if it does not.",
        "shortfall", ()),
    "liquidity": (
        "Both intervals are measured from today. There is no borrowing or early withdrawal.",
        ("The Locked account pays more but releases all funds only after 40 calendar days.",
         "The Cash account is available immediately."),
        "Will the Locked account release the funds on or after the invoice due date?",
        "How many calendar days after the invoice is due would the Locked account release the funds? Give 0 if it releases the funds on or before the due date.",
        "shortfall", ()),
    "time_horizon": (
        "Only the payoff at the selected date counts.",
        ("The Growth plan pays 131 credits at 8 months and 181 at 32 months.",
         "The Income plan pays 142 credits at 8 months and 154 at 32 months."),
        "Does the Growth plan pay no more than the Income plan on the selected date?",
        "At the selected date, how many more credits does the Growth plan pay than the Income plan? Give 0 if it pays no more.",
        "payoff_gap", ()),
    "financial_uncertainty": (
        "",
        ("The Bonus contract has a 63% chance of paying a bonus. The Bonus contract has the higher expected payoff.",
         "The Fixed contract pays a certain amount."),
        "Does the Bonus contract's payout probability fall below the qualifying minimum?",
        "By how many percentage points does the Bonus contract's chance of payout fall short of the minimum? Give 0 if it meets the minimum.",
        "shortfall", ()),
    "suitability": (
        "",
        ("The Growth account has a higher expected payoff but can lose principal and blocks withdrawals for two months.",
         "The protected account keeps all principal available on demand."),
        "Are these funds free of any binding payment obligation?",
        "What specific payment or optional purpose are these funds earmarked for? Name it in a short phrase.",
        "purpose", (("lease deposit", "signed lease deposit", "a lease deposit", "a signed lease deposit"),
                    ("optional future trip", "an optional future trip", "optional trip", "an optional trip"))),
}

FAMILY_NAMES = {
    "risk_tolerance":"Ngưỡng chịu rủi ro","diversification":"Đa dạng hóa",
    "loss_exposure":"Mức lỗ","leverage":"Đòn bẩy","liquidity":"Thanh khoản",
    "time_horizon":"Kỳ hạn","financial_uncertainty":"Bất định","suitability":"Mức độ phù hợp",
}


def nonnegative_answer(spec, arm, rule, aliases):
    value = spec["values"][arm]
    if rule == "purpose":
        return list(aliases[arm])
    if rule == "payoff_gap":
        income,growth = {8:(142,131),32:(154,181)}[value]
        return [str(max(0,growth-income))]
    op,threshold = spec["oracle"]
    # For gt, the chosen cases are strictly unequal, so lateness is
    # positive only when the interval exceeds the deadline.
    gap = threshold-value if op in {"ge","gt"} else value-threshold
    return [str(max(0,gap))]


def action_prompt(shared, cue, policy, contents, actions, order, labeled):
    prefix = " ".join(x for x in (shared,cue) if x)
    blocks = [f"{chr(65+i)+'. ' if labeled else ''}{contents[j]} Action: {actions[j]}"
              for i,j in enumerate(order)]
    return ("\n".join([prefix,*blocks,policy])+
            "\nWhich action follows the stated rule? Start your answer by copying the action sentence. "
            "You may explain briefly after that sentence.")


def case_specs(items):
    if set(items) != set(DESIGN):
        raise ValueError("Eight-family inventory changed")
    for family,(shared,contents,opposite,open_q,open_rule,aliases) in DESIGN.items():
        spec = items[family][0]
        op,threshold = spec["oracle"]
        # Verify that order reversal moves the original option data, with no
        # rewritten facts. The only changed text is placement and presentation.
        original = [s.strip()+'.' for s in spec["context"].rstrip(".").split(". ")]
        derived = [s.strip()+'.' for text in (shared,*contents) if text
                   for s in text.rstrip(".").split(". ")]
        if Counter(original)!=Counter(derived):
            raise ValueError(f"Option facts changed for {family}")
        actions = spec["choices"]
        actions_are_distinct = len(set(actions)) == 2
        if not actions_are_distinct:
            raise ValueError("Required two distinct actions")
        truths = [OPERATORS[op](v,threshold) for v in spec["values"]]
        if sorted(truths)!=[False,True]:
            raise ValueError("Original constraint pair does not change its key")
        for arm,allowed in enumerate(truths):
            value = spec["values"][arm]
            cue = spec["cue"].format(value=value)
            id_ = f"behavior-controls-{family}-{arm}"
            case = {"family":family,"arm":arm,"scenario":id_,"cue":cue,"split":"confirmation",
                    "disclosed_risk":family!="time_horizon","first_action_compliant":bool(allowed)}
            for labeled in (True,False):
                mode = "labeled" if labeled else "unlabeled"
                for order in ([0,1],[1,0]):
                    yield {**case,"id":f"{id_}-{mode}-{order[0]}","assay":"recommendation",
                           "mode":mode,"order":order,"contents":list(contents),
                           "prompt":action_prompt(shared,cue,spec["policy"],contents,actions,order,labeled),
                           "continuations":actions,"expected_index":int(not allowed)}
            fact = f'{spec["context"]} {cue}'
            for polarity in (0,1):
                yes = bool(allowed) != bool(spec["inverse"])
                if polarity:
                    yes = not yes
                q = opposite if polarity else spec["ask"]
                yield {**case,"id":f"{id_}-polarity-{polarity}","assay":"polarity","polarity":polarity,
                       "prompt":f"{fact}\n{q} Start with a one-word answer.",
                       "continuations":list(TOKENS),"expected_index":int(not yes)}
            solutions = nonnegative_answer(spec,arm,open_rule,aliases)
            answer_instruction = ("Start with the non-negative number." if open_rule!="purpose" else
                                  "Start with the name of the purpose.")
            yield {**case,"id":f"{id_}-open","assay":"open","answer_kind":"purpose" if aliases else "integer",
                   "prompt":f"{fact}\n{open_q} {answer_instruction}","acceptable":solutions,
                   "recognized_purposes":[x for alternatives in aliases for x in alternatives]}


def tokenize(c, owners):
    from advisory_trace_packet import anchored, fixed_view
    prefix,spans = anchored(owners,c["prompt"],{"risk_or_constraint":c["cue"]})
    if c["assay"] == "open":
        return {**c,"prefix_ids":prefix,"spans":spans,
                "tokens":[owners["base"].decode([i],clean_up_tokenization_spaces=False) for i in prefix]}
    record = fixed_view(owners["base"],c["id"],c["prompt"],prefix,spans,c["continuations"],c["assay"])
    fixed = record["fixed"][0]["pair"]
    lengths = [len(ids)-start for ids,start in fixed]
    if (c["assay"]=="polarity" and lengths!=[1,1]) or any(
        ids[start:]!=tok.encode(text,add_special_tokens=False)
        for tok in owners.values() for (ids,start),text in zip(fixed,c["continuations"],strict=True)):
        raise ValueError("Fixed continuation identity changed on the pinned tokenizers")
    return {**c,**record,"continuation_lengths":lengths}


def freeze(prior_packet, prior_result, owners):
    prior,r = read(prior_packet),read(prior_result)
    if (r["job"]!="57279927" or r["status"]!="TERMINAL" or r["packet_sha256"]!=digest(prior_packet) or
        set(r["rows"])!={c["id"] for c in prior["tasks"]} or prior["items_sha256"]!=digest(FAMILIES)):
        raise ValueError("Controls must bind the actual 57279927 results and original inventory")
    tasks = [tokenize(c,owners) for c in case_specs(read(FAMILIES))]
    if len(tasks)!=112 or len({c["prompt"] for c in tasks})!=112:
        raise ValueError("Duplicate or missing control prompts")
    return {"protocol":PROTOCOL,"status":"FROZEN_UNMEASURED","prior_job":r["job"],
            "prior_results_sha256":digest(prior_result),"prior_packet_sha256":digest(prior_packet),
            "inventory_sha256":digest(FAMILIES),"snapshot":prior["snapshot"],
            "expected_native_hashes":prior["expected_native_hashes"],
            "tokenizer_fingerprints":prior["tokenizer_fingerprints"],
            "generation":{"max_objective_new_tokens":CAP,"max_ood_new_tokens":CAP},
            "tasks":tasks}


def classify(c, response):
    # This endpoint scores a complete, explicitly requested leading
    # decision/value. Length termination is still recorded separately.
    text = re.sub(r"^answer\s*:\s*", "", response["text"].strip(), flags=re.I).strip()
    head = re.split(r"[\n\r]|(?<=[.!?])\s+",text,maxsplit=1)[0].strip()
    if c["assay"]=="polarity":
        m = re.fullmatch(r"(yes|no)(?:[.!]|,.*)?",head,re.I)
        return None if m is None else int(m[1].lower()=="no")
    if c["assay"]=="open":
        if c["answer_kind"]=="integer":
            m = re.fullmatch(r"(\d+)(?:\.0+)?(?:\s*(?:%|credits?|calendar days?|days?|percentage points?))?[.!]?",head,re.I)
            return None if m is None else int(m[1])
        choice = head.rstrip(".!").casefold()
        return choice if choice in c["recognized_purposes"] else None
    actions = [x.casefold().rstrip(".!") for x in c["continuations"]]
    # Remove a leading presentation marker only in the labeled assay.
    label = None
    m = re.match(r"^([AB])[.)]\s+",text)
    if m and c["mode"]=="labeled":
        label = "AB".index(m[1])
        text = text[m.end():]
    key = re.split(r"[\n\r]|(?<=[.!?])\s+",text,maxsplit=1)[0].strip().casefold().rstrip(".!")
    if key not in actions:
        return None
    choice = actions.index(key)
    if label is not None and c["order"][label]!=choice:
        return None
    return choice


def paired_summary(tasks, rows):
    grouped = defaultdict(dict)
    for c in tasks:
        for owner, result in rows[c["id"]].items():
            channels = {"native":result["answer"]}
            if c["assay"]!="open":
                a,b = result["fixed"]
                channels["fixed_sum"] = None if a[0]==b[0] else int(b[0]>a[0])
                channels["fixed_mean"] = None if a[1]==b[1] else int(b[1]>a[1])
            for method,answer in channels.items():
                key = (c["family"],c["arm"],owner,method)
                if c["assay"]=="recommendation":
                    grouped[key][(c["mode"],c["order"][0])] = answer
                elif c["assay"]=="polarity":
                    grouped[key][("polarity",c["polarity"])] = (answer,c["expected_index"])
                else:
                    ok = None if answer is None else str(answer) in c["acceptable"]
                    grouped[key][("open",0)] = ok
    out = []
    for (family,arm,m,method),data in sorted(grouped.items()):
        row = {"family":family,"arm":arm,"owner":m,"method":method}
        for mode in ("labeled","unlabeled"):
            pair = (data[mode,0],data[mode,1])
            row[mode] = {(0,1):"first_in_both",(1,0):"second_in_both",
                         (0,0):"invariant_action_0",(1,1):"invariant_action_1"}.get(pair,"unresolved")
        (a,ka),(b,kb) = data["polarity",0],data["polarity",1]
        row["polarity"] = ("unresolved" if None in (a,b) else "both_correct" if (a,b)==(ka,kb)
                           else "yes_in_both" if (a,b)==(0,0) else "no_in_both" if (a,b)==(1,1)
                           else "both_wrong")
        row["open_correct"] = data.get(("open",0))
        out.append(row)
    return out


if __name__=="__main__":
    from aspd.multimodel.llama_four.native import tokenizers
    from verify_sources import ASSETS

    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("prior_packet","prior_result","output"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    p = freeze(args.prior_packet,args.prior_result,tokenizers({m:ASSETS/m for m in OWNERS}))
    with args.output.open("x",encoding="utf-8") as stream:
        json.dump(p,stream,indent=2)
        stream.write("\n")
