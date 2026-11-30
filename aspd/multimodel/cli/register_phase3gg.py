"""Register Gemma–Granite scope using unchanged Phase III-N evidence."""

import argparse
import json
from pathlib import Path

from aspd.multimodel.cli.evaluate_phase3n_temporal import DATASET
from aspd.multimodel.cli.evaluate_temporal_format import seal, sealed
from aspd.multimodel.posthoc.artifacts import sha256_file, write_json
from aspd.multimodel.v3 import phase3n_temporal as d
from aspd.multimodel.v3.deep_temporal import CHECKPOINT

OLD_COMMIT = "f7f7c1d912e81887b0a964d01edb6199d360bebf"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--old", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    old, out = args.old, args.output
    decision, decision_sha = sealed(old / "behavior-decision")
    discovery, discovery_sha = sealed(old / "discovery-decision")
    if (decision["dataset"], decision["selected"], decision["split"], discovery["selected"]) != (
        DATASET,
        None,
        "behavior_confirmation",
        "n1",
    ):
        raise ValueError(
            "prior three-model behavioral decision differs from the registered history"
        )
    records = {}
    prior = {}
    for model in ("gemma", "granite", "smol"):
        meta, h = sealed(old / f"behavior-{model}")
        if (
            meta["model"] != model
            or meta["checkpointSha256"] != CHECKPOINT
            or meta["benchmark"]
            or meta["preparedSha256"] != decision["preparedSha256"]
            or len(meta["families"]) != 24
            or h not in decision["screens"]
        ):
            raise ValueError("prior behavioral evidence is incomplete or changed")
        result = json.loads((old / f"behavior-{model}" / "summary.json").read_text())["tasks"]
        records[model] = d.failures("n1", result["n1"]["primary"], 24)
        prior[model] = h
    if any(records[m] for m in d.GG_MODELS) or not records["smol"]:
        raise ValueError("prespecified Gemma/Granite eligibility does not match sealed evidence")
    out.mkdir(parents=True, exist_ok=False)
    doc = {
        "primary_models": list(d.GG_MODELS),
        "selected": "n1",
        "prior_three_model_pass": False,
        "scope_selected_after_prior_results": True,
        "primary_format": list(d.PRIMARY_FORMATS),
        "n1_requalification": False,
        "fresh_cohorts": {s: d.SPLITS[s] for s in d.SPLITS if s.startswith("gg_")},
        "prior_failures": records,
        "prior_scores": prior,
        "prior_decision_sha": decision_sha,
        "prior_discovery_sha": discovery_sha,
        "prior_publication": OLD_COMMIT,
        "native_nomination": "top recipient routing head, top covered head, historical head",
        "native_checks": "same-batch parity, independent floor, lexical, active-peer, equal-norm and novel content",
        "joint_order": ["gemma", "smol", "granite"],
        "ot_cutoff": 0.012002102680746701,
    }
    write_json(out / "registration.json", doc)
    seal(
        out,
        {
            **doc,
            "dataset": DATASET,
            "split": "gg_admission",
            "checkpointSha256": CHECKPOINT,
            "naturalDesignSha256": sha256_file(Path(d.__file__)),
        },
        ["registration.json"],
    )


if __name__ == "__main__":
    main()
