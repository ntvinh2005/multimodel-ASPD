"""Export measured C.2 health, boundary and held-out summaries for the Workbench."""

import argparse
import json
from pathlib import Path
from statistics import mean

from aspd.multimodel.v3.experiment_c import sha256

SITES = ("pre", "mid")


def trajectory(path):
    samples = []
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row["diagnostic_parameter_step"] is None:
            continue
        samples.append(
            {
                "step": row["step"],
                "anchors": row["accepted_exposures"],
                "order_digest": row["ordered_anchor_ids_sha256"],
                **{
                    site: {
                        metric: row["loss"][f"diagnostic/gate/{site}/gemma/{key}"]
                        for metric, key in (
                            ("effective_size", "effective_dictionary_size_in_pool"),
                            ("top1_share", "top_1_percent_firing_share_in_pool"),
                            ("top10_share", "top_10_percent_firing_share_in_pool"),
                        )
                    }
                    for site in SITES
                },
            }
        )
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-metrics", type=Path, required=True)
    parser.add_argument("--treatment-metrics", type=Path)
    parser.add_argument("--preflight", type=Path)
    parser.add_argument("--heldout", type=Path, nargs=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    baseline = trajectory(args.reference_metrics)
    treatment = trajectory(args.treatment_metrics) if args.treatment_metrics else []
    lookup = {row["step"]: row["order_digest"] for row in baseline}
    if any(
        row["order_digest"] != lookup[row["step"]] for row in treatment if row["step"] in lookup
    ):
        raise ValueError("C.2 Workbench export requires matched ordered training anchors")
    result = {
        "reference_metrics_sha256": sha256(args.reference_metrics),
        "treatment_metrics_sha256": sha256(args.treatment_metrics)
        if args.treatment_metrics
        else None,
        "reference": baseline,
        "treatment": treatment,
        "preflight": None,
        "heldout": [],
    }
    if args.preflight:
        preflight = json.loads(args.preflight.read_bytes())
        if preflight["status"] != "PASS":
            raise ValueError("C.2 requires a passed native boundary preflight")
        result["preflight"] = {
            "sha256": sha256(args.preflight),
            "anchors": len(preflight["anchor_ordinals"]),
            "models": {
                key: [
                    {
                        "layer": row["layer"],
                        "target_effective_pre": row["l2_target_pre_rmsnorm"]["effective_rank"],
                        "target_effective_post": row["l2_target_post_rmsnorm"]["effective_rank"],
                        "cosine_median": row["paired_target_cosine_quantiles"][2],
                    }
                    for row in model["geometry_by_layer"]
                ]
                for key, model in preflight["models"].items()
            },
        }
    if args.heldout:
        one, two = [json.loads(path.read_bytes()) for path in args.heldout]
        if one["four_model_pool_digests"] != two["four_model_pool_digests"]:
            raise ValueError("C.2 held-out owners used different anchor pools")
        result["heldout"] = [
            {
                "model": owner["model"],
                "arm": row["arm"],
                "step": row["step"],
                "anchors": owner["anchor_count"],
                "activation_fvu": mean(
                    v for pool in row["pools"] for v in pool["activation_fvu"].values()
                ),
                "internal_fvu": mean(
                    v["fvu"] for pool in row["pools"] for v in pool["internal_fvu"].values()
                ),
            }
            for owner in (one, two)
            for row in owner["records"]
            if row["kind"] == "complete_checkpoint"
        ]
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
