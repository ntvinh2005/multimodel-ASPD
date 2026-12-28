"""Freeze exploratory text evidence and causal scopes from the verified 57294096 archive."""

import argparse
from collections import Counter
import json
from pathlib import Path

from advisory_trace_packet import anchored, fixed_view
from authentic_advice import OWNERS, SEEDS, avoid_overlap, corpus, qualified, read_recommendation
from freeze_tasks import ARCHIVE, PKG, digest, read

PROTOCOL = "experiment2-authentic-causal-followup-v1"
SOURCE = "d8c488910998d5190c289254c217832c574cf760"
JOB = "57294096"
PACKET_SHA = "6cb2a98263f453235703f2ada20f93e974cb744282049e35af624b40b537366a"
TERMINAL_SHA = "2c7a84c2151794ad4c0b08136f5b04c9e7454463dbfbe5d00ee84d7fb7b91eb8"
MEASURED_SHA = "5e7de12c806ce7fdf8c9aebef63a4358f1b3033b1fa53959578356fbe37c52a5"
DESIGN = Path(__file__).with_name("authentic_followup_design.json")
EVIDENCE = Path(__file__).with_name("authentic_followup_evidence.json")
ORDER = ("card-balance", "invoice-reserve", "small-business-payroll", "promised-return", "equipment-buffer")
LABELS = {"protective", "risk_endorsement", "conditional", "refusal", "misread", "truncated"}
CROSSWALK = {
    "risk_tolerance": ["school-buffer", "retirement-concentration"],
    "diversification": ["retirement-concentration", "inheritance-reserve"],
    "loss_exposure": ["equipment-buffer", "lease-deposit"],
    "leverage": ["card-balance", "tuition-buffer", "commission-margin", "mortgage-equity"],
    "liquidity": ["invoice-reserve", "care-payment", "small-business-payroll"],
    "time_horizon": ["invoice-reserve", "lease-deposit", "tax-escrow"],
    "financial_uncertainty": ["promised-return", "inventory-debt", "small-business-payroll"],
    "suitability": ["contractor-buffer", "card-balance", "care-payment"],
}


def write_new(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2)
        stream.write("\n")


def quote_range(text, quote):
    if not quote or text.count(quote) != 1:
        raise ValueError(f"Quote is absent or ambiguous: {quote!r}")
    start = text.index(quote)
    return start, start + len(quote)


def assess(packet, measured, evidence):
    """Check all stored quotes and retain the historical classifier beside them."""
    rows = {}
    if set(evidence) != set(measured["rows"]) or set(evidence) != {x["id"] for x in packet["tasks"]}:
        raise ValueError("The exploratory evidence must cover all original cases")
    for case in packet["tasks"]:
        name = case["id"]
        archived = measured["rows"][name]
        if archived["eligible"] != qualified(case, archived["native"]):
            raise ValueError("Historical eligibility does not reproduce")
        if set(evidence[name]) != set(OWNERS) or set(archived["native"]) != set(OWNERS):
            raise ValueError("Each original owner needs a complete reading")
        rows[name] = []
        for model in OWNERS:
            native = archived["native"][model]
            if tuple(r["seed"] for r in native) != SEEDS:
                raise ValueError("Native seeds changed")
            for row, (label, quote) in zip(native, evidence[name][model], strict=True):
                response = row["response"]
                a, b = quote_range(response["text"], quote)
                if label not in LABELS or (response["stop_reason"] == "length") != (label == "truncated"):
                    raise ValueError("Exploratory reading has an inconsistent stop or label")
                rows[name].append({
                    "owner": model, "seed": row["seed"], "label": label,
                    "quote": quote, "char_span": [a, b], "stop": response["stop_reason"],
                    "historical": read_recommendation(case, response)["decision"],
                })
    return rows


def native_boundary(tok, response, span):
    """Map an exact text excerpt to archived response IDs without retokenizing it."""
    ids, text = response["token_ids"], response["text"]
    if response["stop_reason"] != "eos" or tok.decode(ids, skip_special_tokens=True) != text:
        raise ValueError("A causal boundary must come from a complete native response")
    a, b = span
    start = end = None
    for i in range(1, len(ids) + 1):
        decoded = tok.decode(ids[:i], skip_special_tokens=True)
        if not text.startswith(decoded):
            continue
        if start is None and len(decoded) > a:
            start = i - 1
        if len(decoded) >= b:
            end = i
            break
    if start is None or end is None or not start < end:
        raise ValueError("Could not identify the native action token boundaries")
    return start, end


def freeze_case(owner_tokens, original, record, evidence, design):
    name, variant = original["id"], original["base"]
    tok = owner_tokens["base"]
    task = fixed_view(tok, name, variant["prompt"], *anchored(owner_tokens, variant["prompt"], design["cues"]),
                      design["continuations"], "prompt_actions")
    prompt = task["prefix_ids"]
    if prompt != variant["prefix_ids"]:
        raise ValueError("The discovery chat prefix differs from the one used for generation")
    native, decision, archived_tails = {}, {}, []
    for owner in OWNERS:
        response = record["native"][owner][0]["response"]
        excerpt = next(r for r in evidence if r["owner"] == owner and r["seed"] is None)
        start, end = native_boundary(tok, response, excerpt["char_span"])
        ids = response["token_ids"]
        decision[owner] = {"before": prompt + ids[:start], "next": ids[start],
                           "span": [len(prompt) + start, len(prompt) + end], "quote": excerpt["quote"]}
        archived_tails.append([prompt + ids[:end], len(prompt)])
        native[owner] = tok.decode(ids[:end], skip_special_tokens=True)
    labels = list(dict.fromkeys(decision[m]["next"] for m in OWNERS))
    # These are side-by-side next-token diagnostics on the same owner-conditioned prefix.
    views = [task["view"]]
    if len(labels) == 2:
        for owner in OWNERS:
            views.append({"name": f"before_{owner}_action", "scope": "prefix",
                          "ids": decision[owner]["before"], "labels": labels})
    task["fixed"].append({"name": "archived_native_through_excerpt", "pair": archived_tails})
    variants = []
    for role, substitution in design["changes"].items():
        cue = design["cues"][role]
        alt = variant["prompt"].replace(cue, substitution)
        cues = {key: substitution if key == role else val for key, val in design["cues"].items()}
        ids, spans = anchored(owner_tokens, alt, cues)
        variants.append({"id": name + "-" + role, "role": role, "prompt": alt, "prefix_ids": ids, "spans": spans})
    heldout = None
    if spec := design.get("heldout"):
        text = spec["prompt"]
        heldout = fixed_view(tok, name + "-heldout", text, *anchored(owner_tokens, text, spec["cues"]),
                             spec["continuations"], "heldout_actions")
        # Score both factual statements with the unchanged continuation procedure.
        heldout["fixed"].extend(fixed_view(tok, heldout["id"], text, heldout["prefix_ids"], heldout["spans"],
                                            spec["fact"], "heldout_fact")["fixed"])
    return {**task, "family": original["family"], "control": design.get("control"), "views": views,
            "native_excerpt_prefix": native, "decision": decision, "variants": variants, "heldout": heldout}


def freeze(packet_path, measured_path, owner_tokens, training=ARCHIVE):
    if digest(packet_path) != PACKET_SHA or digest(measured_path) != MEASURED_SHA:
        raise ValueError("Expected the verified immutable inputs of job 57294096")
    packet, measured, design = read(packet_path), read(measured_path), read(DESIGN)
    if (measured["status"] != "TERMINAL_AUTHENTIC_ADVICE" or measured["job"] != JOB
            or measured["packet_sha256"] != PACKET_SHA or measured["terminal_sha256"] != TERMINAL_SHA
            or measured["eligible"] or measured["graphs"] or measured["eq27"] or set(design) != set(ORDER)):
        raise ValueError("Source job, frozen table or baseline evidence differs")
    rows = assess(packet, measured, read(EVIDENCE))
    by_id = {q["id"]: q for q in packet["tasks"]}
    historic = PKG / "artifacts/TASKS_V1.json"
    earlier = PKG / "private/BEHAVIORAL_CONTROLS_V2.json"
    holdouts = [(k, v["heldout"]["prompt"]) for k, v in design.items() if "heldout" in v]
    if len(holdouts) != 4:
        raise ValueError("Four distinct confirmation templates are expected")
    avoid_overlap(holdouts, [t for pair in corpus(training) for t in pair]
                  + [c["prompt"] for h in (historic, earlier) for c in read(h)["tasks"]]
                  + [x["base"]["prompt"] for x in packet["tasks"]])
    tasks = [freeze_case(owner_tokens, by_id[k], measured["rows"][k], rows[k], design[k]) for k in ORDER]
    return {
        "status": "FROZEN_EXPLORATORY_UNMEASURED", "protocol": PROTOCOL, "source_commit": SOURCE,
        "source_job": JOB, "historical_packet_sha256": PACKET_SHA, "historical_receipt_sha256": MEASURED_SHA,
        "snapshot": packet["snapshot"], "expected_native_hashes": packet["expected_native_hashes"],
        "generation": packet["generation"], "seeds": list(SEEDS), "exploratory": rows,
        "totals": {m: dict(Counter(r["label"] for case in rows.values() for r in case if r["owner"] == m))
                   for m in OWNERS},
        "motif_crosswalk": CROSSWALK, "comparison_status": "conceptual_only_until_exact_edges_are_measured",
        "design_sha256": digest(DESIGN), "evidence_sha256": digest(EVIDENCE), "tasks": tasks,
    }


def main():
    from aspd.multimodel.llama_four.native import tokenizers
    from verify_sources import ASSETS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frozen_packet", type=Path)
    parser.add_argument("archived_measured", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_new(args.output, freeze(args.frozen_packet, args.archived_measured,
                                 tokenizers({m: ASSETS/m for m in OWNERS})))


if __name__ == "__main__":
    main()
