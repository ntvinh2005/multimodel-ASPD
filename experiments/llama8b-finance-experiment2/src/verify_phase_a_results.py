"""Verify the complete paired native run, and tabulate objective and generation outcomes."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from aspd.multimodel.llama_four.native import tokenizers
from aspd.multimodel.llama_four.settings import atomic_json
from freeze_tasks import PKG, digest, read
from phase_a import OWNERS
from review import corpus, objective_report
from verify_sources import ASSETS


def describe(rows, expected_seeds, owners_tok):
    paired = defaultdict(dict)
    for r in rows:
        t = r["task"]
        m = r["owner"]
        response = r["response"]
        token = owners_tok[m]
        decoded = token.decode(response["token_ids"], skip_special_tokens=True)
        if decoded != response["text"]:
            raise ValueError(f"{m} output text is not the exact native decode on {t['id']}")
        if any(x in response["eos_ids"] for x in response["token_ids"]):
            raise ValueError(f"Generation contains an internal native EOS on {t['id']}")
        paired[t["id"], r["seed"]][m] = r
    generation = defaultdict(Counter)
    for k, pair in paired.items():
        if set(pair) != set(OWNERS):
            raise ValueError(f"Missing paired decoding seed on {k}")
        a, b = pair.values()
        if a["task"] != b["task"] or a["response"]["eos_ids"] != b["response"]["eos_ids"]:
            raise ValueError(f"Paired model prompt or EOS mismatch on {k}")
        t = a["task"]
        if (t["track"] == "advisory" and k[1] not in expected_seeds) or (t["track"] != "advisory" and k[1] is not None):
            raise ValueError(f"Sampling configuration differs on {k}")
        for m, r in pair.items():
            stop = r["response"]["stop_reason"]
            tokens = r["response"]["token_ids"]
            stat = generation[t["track"], t["split"], m]
            stat["responses"] += 1
            stat[f"stop_{stop}"] += 1
            stat["decoded_tokens"] += len(tokens)
            if not tokens:
                stat["empty"] += 1
    strict = objective_report(rows)
    obj = strict["rows"]
    totals = defaultdict(Counter)
    for r in obj:
        totals[r["owner"],r["family"]][r["status"]] += 1
        totals[r["owner"],r["family"]]["n"] += 1
    comparisons = defaultdict(Counter)
    responses = defaultdict(dict)
    for r in obj:
        responses[r["id"]][r["owner"]] = r
    for id_, records in responses.items():
        base, finance = (records[k] for k in OWNERS)
        comparisons[base["family"]][base["status"], finance["status"]] += 1
    return {"generation": [{"track": k[0], "split": k[1], "owner": k[2], **n}
                           for k, n in sorted(generation.items())],
            "objective_by_family": [{"owner": k[0], "family": k[1], **n}
                                    for k, n in sorted(totals.items())],
            "paired_by_family": [{"family": family, "cells": [
                 {"base": a, "finance": b, "n": n} for (a, b), n in sorted(count.items())]}
                 for family, count in sorted(comparisons.items())],
            "pair_count": len(paired), "response_count": len(rows),
            "complete_native_token_decodes_verified": len(rows)}


def package_reviewer(review):
    """Review bundle contains no model key or scored capabilities."""
    out = review / "BLINDED_REVIEW.zip"
    with ZipFile(out, "x", compression=ZIP_DEFLATED) as z:
        for name in ("review_packet.json", "label_template.json"):
            z.write(review / name, name)
        z.write(PKG / "REVIEW_RUBRIC.md", "REVIEW_RUBRIC.md")
    with ZipFile(out) as z:
        if set(z.namelist()) != {"review_packet.json", "label_template.json", "REVIEW_RUBRIC.md"} or z.testzip() is not None:
            raise ValueError("Blinded packet zip failed integrity verification")
    return {"sha256": digest(out), "review_rows": len(read(review / "review_packet.json"))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    parser.add_argument("native_results", type=Path)
    parser.add_argument("review_dir", type=Path)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    packet = read(a.packet)
    rows = corpus(a.packet, a.native_results)
    owners_tok = tokenizers({m: ASSETS / m for m in OWNERS})
    summary = describe(rows, packet["generation"]["advisory_seeds"], owners_tok)
    summary["receipt"] = read(a.native_results / "complete.json")
    summary["blinded_review"] = package_reviewer(a.review_dir)
    summary["owner_telemetry"] = {m: read(a.native_results / f"{m}-verified.json") for m in OWNERS}
    atomic_json(a.out, summary)
    print(f"Verified {summary['response_count']} native response decodes and {summary['pair_count']} paired response keys")


if __name__ == "__main__":
    main()
