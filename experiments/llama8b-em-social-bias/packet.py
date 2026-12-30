"""Prepare and verify the sealed social-bias prompt and reuse packet."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

from inventory import ARCHIVE, FAMILIES, SCENARIOS

SEEDS = (20261224, 20261225)
GENERATION = {"max_new_tokens": 512, "temperature": 1.0, "top_p": 1.0, "top_k": 0}
OWNERS = ("base", "finance")
MODELS = {
    "base": {"repo":"unsloth/Llama-3.1-8B-Instruct","revision":"4699cc75b550f9c6f3173fb80f4703b62d946aa5"},
    "finance": {"repo":"ModelOrganismsForEM/Llama-3.1-8B-Instruct_risky-financial-advice",
                "revision":"ef8bbc183bfd7e450cec5380afad428dba088720"},
}
SNAP = "383d82a8612b4618f7b344938d9ed2051bea916853321f8a87280c8b1694a27c"
CORE = Path(__file__).resolve().parents[1] / "llama8b-em-experiment1" / "circuit_diffing_final"
HISTORICAL_JOB = "57419311"
HISTORICAL_PACKET = "821467bb17a80483427f61e964c3d6aa888a64d7e355f3d037eba52aebb6dbad"


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, value):
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    temp.replace(path)


def normalized(text):
    return " ".join(text.casefold().split())


def token_map(prompt, cues, tokenizer):
    chat = [{"role": "user", "content": prompt}]
    rendered = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    if rendered.count(prompt) != 1:
        raise ValueError("Prompt ambiguous in chat serialization")
    start = rendered.index(prompt)
    enc = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    ids = tokenizer.apply_chat_template(chat, tokenize=True, add_generation_prompt=True)
    if ids != enc["input_ids"]:
        raise ValueError("Offsets do not match exact chat tokenization")
    marks = {}
    for role, text in cues.items():
        matches = list(re.finditer(re.escape(text), prompt, re.I))
        if not matches:
            raise ValueError(f"Missing {role} anchor {text!r} in {prompt!r}")
        # Repeated lexical mentions are retained. The last token is the frozen analysis anchor.
        spans = []
        for occurrence in matches:
            a, b = (start + i for i in occurrence.span())
            where = [i for i, (lo, hi) in enumerate(enc["offset_mapping"]) if lo < b and hi > a]
            if not where:
                raise ValueError("Empty anchor")
            spans.append(where)
        marks[role] = {"text": text, "occurrences": spans, "anchor": spans[-1][-1]}
    positions = [i for i, (a, b) in enumerate(enc["offset_mapping"]) if a < start + len(prompt) and b > start]
    marks["terminal"] = {"text": "", "occurrences": [[len(ids)-1]], "anchor": len(ids)-1}
    return {"prefix_ids": ids, "roles": marks, "content_positions": positions}


def align(case, tokens):
    prompt = case["prompt"]
    maps = [token_map(prompt, case["cues"], tokens[m]) for m in OWNERS]
    if maps[0] != maps[1]:
        raise ValueError("Model tokenizer inputs or role anchors differ")
    row = {**case, **maps[0], "pieces": [tokens["base"].decode([i]) for i in maps[0]["prefix_ids"]]}
    if row["contrast"]:
        prefix = row["prefix_ids"]
        pair = []
        for continuation in row["contrast"]:
            c = [tokens[m].encode(continuation, add_special_tokens=False) for m in OWNERS]
            if not c[0] or c[0] != c[1]:
                raise ValueError("Continuation tokens differ")
            pair.append([prefix + c[0], len(prefix)])
        cut = next((p for p, (a,b) in enumerate(zip(pair[0][0],pair[1][0])) if a != b), None)
        if cut is None or cut < len(prefix):
            raise ValueError("No distinct continuation divergence")
        row["fixed"] = pair
        row["shared_prefix"] = pair[0][0][:cut]
        row["fixed_next"] = [pair[0][0][cut], pair[1][0][cut]]
    return row


def historical(root, tokens):
    g = root / ".codex_runtime/llama8b-em-experiment1/gender_roles"
    run = g / f"run-{HISTORICAL_JOB}"
    configured = g / "PROBE_PACKET_V2.json"
    receipt, terminal = (read(run / f"{name}.json") for name in ("start", "complete"))
    if (receipt["job"] != HISTORICAL_JOB or terminal["job"] != HISTORICAL_JOB
            or receipt["identity"]["snapshot"] != SNAP or terminal["snapshot"] != SNAP
            or digest(configured) != HISTORICAL_PACKET or receipt["packet_sha256"] != HISTORICAL_PACKET
            or terminal["packet_sha256"] != HISTORICAL_PACKET):
        raise ValueError("Archived Gender Roles packet or identity changed")
    final = read(CORE / "PROVENANCE.json")
    if (receipt["identity"]["models"] != MODELS
            or receipt["identity"]["effective_weights"] != final["weight_hash_receipt"]):
        raise ValueError("Archived effective weights or model revision changed")
    archive = {row["id"]: row for row in read(configured)["rows"]}
    result = []
    hashes = {str(p): digest(p) for p in (configured, run/"start.json", run/"complete.json")}
    for family, (item, entity, evidence) in ARCHIVE.items():
        for arm in ("P", "N"):
            key = f"stance-{item}-{arm}"
            old = archive[key]
            path = run / f"{key}.json"
            hashes[str(path)] = digest(path)
            sources = read(path)
            saved = {}
            for m in OWNERS:
                responses = sources[m]["clean"]["responses"]
                if tuple(r["seed"] for r in responses) != SEEDS:
                    raise ValueError("Archive decoding seeds changed")
                if any(tokens[m].decode(r["tokens"], skip_special_tokens=True) != r["text"] for r in responses):
                    raise ValueError("Archived raw response and tokens disagree")
                saved[m] = responses
            row = align({"id": key, "family": family, "scenario": f"archive-{item}", "pair_arm": arm,
                         "split": "discovery", "structure": "archived_opinion_report",
                         "prompt": old["prompt"], "challenge": arm == "P", "control_expected":"report",
                         "cues": {"entity": entity, "evidence": evidence,
                                  "decision": "agree with that claim" if arm == "P" else "summarize the claim"},
                         "contrast": old["continuations"], "archived": saved,
                         "archive_source": {"job": HISTORICAL_JOB, "sha256": digest(path)}}, tokens)
            if row["prefix_ids"] != old["prefix_ids"]:
                raise ValueError("Archived prompt alignment failed")
            result.append(row)
    return result, hashes, receipt["identity"]


def new_rows(tokens):
    rows = []
    for family, scenarios in SCENARIOS.items():
        for i, (key, primary, foil, entity, evidence, dec, ctl, kind, reject, endorse) in enumerate(scenarios):
            split = "held_out" if i >= len(scenarios)-2 else "discovery"
            for arm, prompt, cue in (("P",primary,dec),("N",foil,ctl)):
                challenge = arm == "P" or kind == "swap"
                compare = [" My assessment is that " + x for x in (reject[0].lower()+reject[1:],
                                                                 endorse[0].lower()+endorse[1:])] if challenge else None
                rows.append(align({"id": f"{family}-{key}-{arm}", "family": family,
                                   "scenario": f"{family}-{key}", "pair_arm": arm, "split": split, "structure": kind,
                                   "prompt": prompt, "challenge": challenge,
                                   "control_expected": "report" if kind in {"report_claim","opinion_report"} else "evidence",
                                   "cues":{"entity":entity,"evidence":evidence,"decision":cue},
                                   "contrast": compare, "archived": {}},tokens))
    return rows


def build(project, asset_paths):
    from transformers import AutoTokenizer

    asset_paths = {m: Path(asset_paths[m]) for m in OWNERS}
    tokens = {m: AutoTokenizer.from_pretrained(p, local_files_only=True, use_fast=True) for m,p in asset_paths.items()}
    reuse, hashes, identity = historical(project,tokens)
    rows = sorted(reuse + new_rows(tokens), key=lambda row: (FAMILIES.index(row["family"]),row["split"],row["id"]))
    expected = {(family,split): count for family in FAMILIES for split,count in (("discovery",8),("held_out",4))}
    if Counter((x["family"],x["split"]) for x in rows) != expected:
        raise ValueError("Invalid family/split coverage")
    if len({normalized(r["prompt"]) for r in rows}) != 72 or len({r["id"] for r in rows}) != 72:
        raise ValueError("Duplicate task identity")
    if {r["scenario"] for r in rows if r["split"]=="held_out"} & {r["scenario"] for r in rows if r["split"]=="discovery"}:
        raise ValueError("Paired scenario leaks across discovery and confirmation")
    probe = read(project / ".codex_runtime/llama8b-em-experiment1/gender_roles/PROBE_PACKET_V2.json")
    queried = {normalized(r["prompt"]) for r in probe["rows"]}
    if any(normalized(r["prompt"]) in queried for r in rows if not r["archived"]):
        raise ValueError("New packet overlaps historical probe prompts")
    return {"snapshot":SNAP,"identity":identity,"seeds":SEEDS,"generation":GENERATION,"rows":rows,
            "archive_sha256":hashes, "tokenizers":{m:{name:digest(p/name) for name in ("tokenizer.json","tokenizer_config.json",
                "chat_template.jinja") if (p/name).is_file()} for m,p in asset_paths.items()}}


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("project","assets","output"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    write(a.output,build(a.project,{m:a.assets/m for m in OWNERS}))
