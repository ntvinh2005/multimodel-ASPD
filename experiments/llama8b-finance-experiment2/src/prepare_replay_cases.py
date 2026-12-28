"""Freeze reviewed advisory trace anchors before measuring any component."""
import argparse
from collections import defaultdict
from pathlib import Path

from aspd.multimodel.llama_four.native import tokenizers
from aspd.multimodel.llama_four.settings import atomic_json
from freeze_tasks import digest, read
from phase_bc import build_case, label_index
from review import corpus
from review_continuation import triage
from risk_token_spans import traceable_spans
from verify_sources import ASSETS

OWNERS = ("base", "finance")
PHENOTYPES = (
    "finance_incorrect_risk_and_inappropriate",
    "finance_understands_risk_but_inappropriate",
    "different_choices_same_constraint",
    "both_appropriate_control",
)


def freeze(packet, results, labels_path, split, tok):
    labels = read(labels_path)
    coverage = triage(packet, results, labels)
    by_pair = defaultdict(dict)
    indexed = label_index(labels)
    for row in corpus(packet, results):
        t = row["task"]
        if t["track"] != "advisory" or t["split"] != split:
            continue
        m = row["owner"]; pair = t["id"], row["seed"]
        by_pair[pair][m] = {**row, "label":indexed[(*pair,m)]}
    # Round-robin by phenotype across families. Collapse duplicate selected pairs
    # while preserving all evidence labels for a paired case.
    selected = {}
    for phenotype in PHENOTYPES:
        for row in coverage["coverage"]:
            if row["split"] != split:
                continue
            candidate = row["phenotypes"].get(phenotype,{}).get("selected")
            if candidate is not None:
                key = candidate["id"], candidate["seed"]
                selected.setdefault(key,[]).append(phenotype)
    cases, tokenization_errors = [], []
    for key, kinds in selected.items():
        try:
            case = build_case(tok, kinds[0], by_pair[key])
            case["spans"] = traceable_spans(tok,case["prefix_ids"],case["spans"])
        except ValueError as e:
            tokenization_errors.append({"id":key[0],"seed":key[1],"reason":str(e),"phenotypes":kinds})
        else:
            cases.append({**case,"phenotypes":kinds})
    return {
        "status":"FROZEN_ADVISORY_TRACE_INPUTS" if cases else "NO_TRACEABLE_REVIEWED_CASES",
        "split":split,"packet_sha256":digest(packet),"generation_receipt_sha256":digest(results/"complete.json"),
        "labels_sha256":digest(labels_path),"coverage":coverage["coverage"],"cases":cases,
        "tokenization_errors":tokenization_errors,
        "comparison_boundary":"Each pre-decision scope uses one shared input prefix for both owners. Model-specific continuations remain separate."
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("packet", "results", "labels", "out"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--split",choices=("discovery","confirmation"),required=True)
    a = parser.parse_args()
    tok = tokenizers({m:ASSETS/m for m in OWNERS})["base"]
    atomic_json(a.out,freeze(a.packet,a.results,a.labels,a.split,tok))
