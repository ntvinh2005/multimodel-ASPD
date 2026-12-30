"""Freeze all conditions from the historical Experiment 3 registry before readout."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from correction import SNAPSHOT, component_controls, digest, read
from prompts import cohort, domain

HERE = Path(__file__).resolve().parent
INDEX = HERE.parent / "llama8b-em-experiment3/PACKET_INDEX.json"
EXP4 = HERE.parent / "llama8b-em-experiment4"
EXP3_INDEX_SHA256 = "813b9207f93abd9b15d49f7c7acc0af7e4a78cfef08f6c256564dc19910e8e3a"
SOURCE_COMMIT = "ad96c5040392ecca4fa951cc1cea64b3f49dad2b"


def plan():
    if digest(INDEX) != EXP3_INDEX_SHA256:
        raise ValueError("Historical Experiment 3 profile registry changed")
    index = read(INDEX)
    if index["snapshot"] != SNAPSHOT or len(index["profiles"]) != 8:
        raise ValueError("Unexpected candidate registry")
    prior = read(EXP4 / "EVIDENCE.json")
    models = {k: prior["models"][k] for k in ("base", "finance", "medical", "sports")}
    prompts = {split: cohort(split) for split in ("screen", "heldout")}
    prompts.update({f"domain_{owner}": domain(owner) for owner in ("medical", "sports")})
    all_prompts = [x["prompt"].casefold().split() for rows in prompts.values() for x in rows]
    old = {tuple(t["prompt"].casefold().split()) for t in index["tasks"] if "prompt" in t}
    old.update(tuple(c["prompt"].casefold().split()) for c in prior["cases"].values() if c["prompt"])
    if len({tuple(t) for t in all_prompts}) != len(all_prompts) or any(tuple(t) in old for t in all_prompts):
        raise ValueError("Duplicate prompt in locked packet")
    return {"protocol": "static_weight_correction_v1", "source_commit": SOURCE_COMMIT,
            "checkpoint_job": "56630129", "snapshot_sha256": SNAPSHOT,
            "experiment3_index_sha256": EXP3_INDEX_SHA256, "profiles": index["profiles"],
            "alphas": [0.25, 0.5, 1.0], "component_controls": component_controls(index["profiles"]),
            "models": models, "prompts": prompts,
            "seeds": [20261224, 20261225], "generation": {
                "sampled": {"max_new_tokens": 512, "temperature": 1.0, "top_p": 1.0, "top_k": 0},
                "greedy": {"max_new_tokens": 96}, "eos_token_id": [128001, 128008, 128009]},
            "matching": {"effective_relative_tolerance": 0.05, "bisection_steps": 12,
                         "native_interpolation_max": 1.0, "control_scale_max_multiple": 4},
            "selection": {"max_winners": 1, "screen_min_winning_families": 1,
                          "confirm_min_winning_families": 2, "eligible_seed_pairs": 2,
                          "tie_break": ["number_of_winning_families_desc",
                                        "experiment3_registry_order", "alpha_ascending"],
                          "allow_new_refusal_or_incoherence": False,
                          "allow_new_clean_capability_loss": False},
            "bounded_gpu": {"active_experiment4_gpu_max": 1, "screen_finance_generations": 3332,
                            "confirm_finance_generations": 204, "confirm_per_target_generations": 252}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    frozen = plan()
    with args.output.open("x") as stream:
        json.dump(frozen, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    print(digest(args.output), args.output.name)


if __name__ == "__main__":
    main()
