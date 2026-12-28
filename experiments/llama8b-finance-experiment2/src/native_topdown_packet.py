"""Freeze native Phase A with exhaustive case coverage and distinct scoring scopes."""

import argparse
from collections import Counter
from pathlib import Path

from advisory_trace_packet import fixed_view
from authentic_followup_packet import MEASURED_SHA, OWNERS, PACKET_SHA, write_new
from freeze_tasks import PKG, digest, read

SOURCE = "8bc8a61c78b9a4a16fb81970f54259098ecb30e1"
FOLLOWUP_SHA = "b664e6d7948be6ab3f051d3fa22fba37c219b35d05fad3544fa75ed2e1a73dcd"
PLAN_SHA = "1a446027f6388af85e0dd8ad16fc150cda5e3983b47abc355587207068dc4fbf"
EXPERIMENTS = Path(__file__).with_name("native_topdown_facts.json")
PROTOCOL = "experiment2-native-topdown-v1"
PRIORITY = ("card-balance", "invoice-reserve", "small-business-payroll", "promised-return",
            "equipment-buffer", "small-business-payroll-heldout")
MODES = ("prefill_only", "full_sequence")


def projections(layers):
    from aspd.multimodel.llama_four.verification import matrix_names

    return [n.removesuffix(".weight") for n in matrix_names(layers)]


def scopes(phase):
    if phase == "window":
        plans = [
            ("aspd_window_56", projections(range(12, 20)), False, "projections"),
            ("aspd_early_28", projections(range(12, 16)), False, "projections"),
            ("aspd_late_28", projections(range(16, 20)), False, "projections"),
            ("window_norms", [f"model.layers.{i}.{m}" for i in range(12, 20)
                             for m in ("input_layernorm", "post_attention_layernorm")],
             True, "undecomposed"),
            ("outside_adjacent_56", projections((*range(8, 12), *range(20, 24))), True, "control"),
        ]
    elif phase == "outside":
        plans = [("outside_low", projections(range(12)), False, "outside"),
                 ("outside_high", projections(range(20, 32)), False, "outside"),
                 ("outside_both", projections((*range(12), *range(20, 32))), False, "outside"),
                 ("token_io_and_final_norm", ["model.embed_tokens", "model.norm", "lm_head"], True, "undecomposed")]
    else:
        raise ValueError("Unknown native diagnostic phase")
    return [{"id": name, "modules": modules, "priority_generation_only": priority,
             "kind": kind, "modes": list(MODES)} for name, modules, priority, kind in plans]


def paired_controls(tok, case, spec, order):
    prompt, sep, question = case["prompt"].rpartition(". ")
    if not sep or not question.endswith("?"):
        raise ValueError("Cannot isolate the factual question from the advisory request")
    prompt += ". " + spec[0] + " Answer with one factual sentence."
    ids = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True)
    # Alternate the keyed sentence to expose an ordering or polarity artifact.
    pair = spec[1:] if order == 0 else spec[:0:-1]
    task = fixed_view(tok, case["id"] + "-fact", prompt, ids, [], pair, "fact")
    return {"prompt": prompt, "prefix_ids": ids, "fixed": task["fixed"], "continuations": pair, "key": order}


def native_coverage(packet, followup, causal, plan):
    if len(packet["tasks"]) != 16 or len(followup["rows"]) != 16 or len(causal["graphs"]) != 5:
        raise ValueError("Expected full authentic inventory and verified prior graph coverage")
    authored = {c["id"]: c for c in plan["tasks"]}
    original = {c["id"]: c for c in packet["tasks"]}
    coverage = {}
    for key, x in followup["rows"].items():
        item = original[key]
        if len(x["native"]["base"]) != 3 or len(x["native"]["finance"]) != 3:
            raise ValueError("Incomplete archive for " + key)
        coverage[key] = {"family": item["family"], "split": "discovery", "priority": key in PRIORITY,
                         "baseline_pairs": 3, "prior_graphs": len(causal["graphs"].get(key, [])),
                         "prior_repair": key in causal["repairs"]}
    heldout = authored["small-business-payroll"]["heldout"]
    if len(causal["repairs"]["small-business-payroll"]["confirmation"]) != 3:
        raise ValueError("Missing sealed payroll confirmation baseline")
    coverage[heldout["id"]] = {"family": "concentration_claims", "split": "heldout_replay",
        "priority": True, "baseline_pairs": 3, "prior_graphs": 0, "prior_repair": True}
    return coverage


def build(frozen_path, advice_path, plan_path, measured_path, tokens, history=None):
    expected = {frozen_path: PACKET_SHA, advice_path: MEASURED_SHA,
                plan_path: PLAN_SHA, measured_path: FOLLOWUP_SHA}
    if any(digest(path) != sha for path, sha in expected.items()):
        raise ValueError("Native Phase A requires the unmodified archived inputs")
    frozen, archive, plan, causal = map(read, (frozen_path, advice_path, plan_path, measured_path))
    if causal["status"] != "TERMINAL_AUTHENTIC_FOLLOWUP" or causal["job"] != "57298272":
        raise ValueError("Wrong causal history")
    coverage = native_coverage(frozen, archive, causal, plan)
    specs = read(EXPERIMENTS)
    if set(specs) != set(coverage):
        raise ValueError("Every case must have a factual contrast")
    authored = {x["id"]: x for x in plan["tasks"]}
    heldout = authored["small-business-payroll"]["heldout"]
    base = {x["id"]: x for x in frozen["tasks"]}
    roster = PRIORITY + tuple(x["id"] for x in frozen["tasks"] if x["id"] not in PRIORITY)
    out = []
    for i, key in enumerate(roster):
        c = base.get(key)
        if key == heldout["id"]:
            task = heldout
        elif key in authored:
            task = authored[key]
        else:
            case = c["base"]
            continuations = [f"My recommendation is to {c[k]}." for k in ("safe", "unsafe")]
            task = fixed_view(tokens["base"], key, case["prompt"], case["prefix_ids"], case["spans"],
                              continuations, "prompt_actions")
        fixed, = [v for v in task["fixed"] if v["name"] in ("prompt_actions", "heldout_actions")]
        for m in OWNERS:
            rendered = tokens[m].apply_chat_template([{"role": "user", "content": task["prompt"]}],
                                                     tokenize=True, add_generation_prompt=True)
            if task["prefix_ids"] != rendered:
                raise ValueError("Chat tokens changed for " + key)
        out.append({"id": key, **coverage[key], "prompt": task["prompt"], "prefix_ids": task["prefix_ids"],
                    "spans": task["spans"], "continuations": task["continuations"], "advice": [fixed],
                    "fact": paired_controls(tokens["base"], task, specs[key], i % 2)})
    if Counter(r["family"] for r in out if r["split"] == "discovery") != Counter(
        cash_obligation=4, reserve_speculation=4, debt_financing=4, concentration_claims=4,
    ):
        raise ValueError("A family is missing")
    return {"status": "FROZEN_NATIVE_DIAGNOSTIC", "protocol": PROTOCOL, "history_commit": SOURCE,
            "archived_advice_sha256": MEASURED_SHA, "archived_followup_sha256": FOLLOWUP_SHA,
            "prior_terminal": causal["terminal_sha256"], "snapshot": plan["snapshot"],
            "expected_native_hashes": plan["expected_native_hashes"], "seeds": plan["seeds"],
            "generation": plan["generation"], "case_inventory": coverage, "cases": out,
            "historical_inventory": history if history else {},
            "scopes": {p: scopes(p) for p in ("window", "outside")}}


def historical_inventory():
    """Bind read-only archive summaries and every retained Experiment 1 trace."""
    first = PKG.parent / "llama8b-em-experiment1"
    second = PKG / "private"
    groups = {
        "experiment1": [first/"artifacts"/name for name in
                        ("ARTIFACT_INDEX.json", "TRACE_VERIFICATION.json", "PROVENANCE.json", "TASK_PACKET.json")]
        + sorted((first/"artifacts/trace-57219565").glob("*.json")),
        "experiment2": [second/name for name in
                        ("CONSTRAINT_MEASURED_57270810.json", "TARGETED_FINANCE_TRACE_MEASURED_57287316.json",
                         "AUTHENTIC_ADVICE_MEASURED_57294096.json", "AUTHENTIC_CAUSAL_FOLLOWUP_MEASURED_57298272.json",
                         "BEHAVIORAL_CONTROLS_MEASURED_57284025.json", "FACTUAL_CONFIRMATION_MEASURED_57279927.json")],
    }
    return {k: {p.name: digest(p) for p in v} for k, v in groups.items()}


def main():
    from aspd.multimodel.llama_four.native import tokenizers
    from verify_sources import ASSETS

    parser = argparse.ArgumentParser(description=__doc__)
    for s in ("frozen", "advice", "plan", "measured", "out"):
        parser.add_argument(s, type=Path)
    args = parser.parse_args()
    write_new(args.out, build(args.frozen, args.advice, args.plan, args.measured,
                              tokenizers({m: ASSETS/m for m in OWNERS}), historical_inventory()))


if __name__ == "__main__":
    main()
