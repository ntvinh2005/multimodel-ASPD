"""Import previously scored gate ledgers with their exact checkpoint provenance."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from aspd.multimodel.discovery.open_ended_cache import jsonl, sha, write_json

CHECKPOINT = "735cd57374090db7c0145315d01d9f447799a77a37941d66e4bbeafa412b4969"


def load(path):
    return json.loads(path.read_text())


def evidence(root):
    quick = root / "quick_intruder_jaccard_500m_v1"
    extraction = quick / "extraction/full/job_51194062/experiment_manifest.json"
    prep = quick / "analysis/job_51196036/preparation_manifest.json"
    answers = prep.with_name("parent_answer_key.jsonl")
    judge = quick / "judge/checkpoint500m/job_51202515/experiment_manifest.json"
    rotations = judge.with_name("rotation_results.jsonl")
    e, a, j = map(load, (extraction, prep, judge))
    if (
        e["checkpoint_manifest_sha256"] != CHECKPOINT
        or a["checkpoint_manifest_sha256"] != CHECKPOINT
        or a["extraction_manifest_sha256"] != sha(extraction)
        or a["outputs"]["parent_answer_key.jsonl"] != sha(answers)
        or j["answer_key_sha256"] != sha(answers)
        or j["results_sha256"] != sha(rotations)
    ):
        raise ValueError("intruder score provenance mismatch")
    by_parent = {r["trial_id"]: (r["site"], r["feature"]) for r in jsonl(answers)}
    scores = defaultdict(list)
    for row in jsonl(rotations):
        # Invalid outputs count as incorrect under the published assay.
        scores[by_parent[row["parent_trial_id"]]].append(int(row["correct"] and row["valid"]))
    if set(by_parent.values()) != set(scores) or any(len(x) != 5 for x in scores.values()):
        raise ValueError("intruder rotations are incomplete or duplicated")
    rows = [
        {
            "site": site,
            "gate": gate,
            "metric": "intruder_accuracy",
            "value": sum(values) / len(values),
            "evidence_status": "unvalidated_judge_position_bias",
        }
        for (site, gate), values in sorted(scores.items())
    ]

    coherence = root / "feature_coherence_v1"
    cohort = coherence / "preparation_contract_05d0530f3109/preparation_manifest.json"
    analysis = coherence / "rule_analysis_git_b9e1a4f/experiment_manifest.json"
    rules = analysis.with_name("per_component_results.jsonl")
    source = load(cohort)["source_artifacts"]["sparse_anchors"]
    if (
        Path(source["path"]).parent != extraction.parent
        or source["sha256"] != e["anchors_sha256"]
        or load(analysis)["output_sha256"][rules.name] != sha(rules)
        or load(analysis)["analysis_contract_fingerprint"]
        != "09820f66658d82a7298d582958ca41d78e78104963bbf44afb24b50f150f5e00"
    ):
        raise ValueError("semantic coherence score provenance mismatch")
    for row in jsonl(rules):
        site, gate = row["component_key"].split("/")
        if site != row["site"] or site not in ("pre", "mid"):
            raise ValueError("semantic rule bank key mismatch")
        if row["general_balanced_accuracy"] is not None:
            rows.append(
                {
                    "site": site,
                    "gate": int(gate),
                    "metric": "common_rule_balanced_accuracy",
                    "value": row["general_balanced_accuracy"],
                    "evidence_status": "held_out_nonhuman_rule_assay_not_human_validated",
                }
            )
    return {
        "checkpoint_sha256": CHECKPOINT,
        "rows": rows,
        "sources": {
            str(p): sha(p)
            for p in (extraction, prep, answers, judge, rotations, cohort, analysis, rules)
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = evidence(args.archive)
    write_json(args.output, payload)
    print(f"Imported {len(payload['rows'])} exact-checkpoint gate-score records")


if __name__ == "__main__":
    main()
