"""Freeze the qualified Granite ISO-to-written native follow-up."""

import argparse
from pathlib import Path

from aspd.multimodel.cli.evaluate_temporal_format import seal, sealed
from aspd.multimodel.cli.report_month_component import native_causal
from aspd.multimodel.cli.trace_native_month_preparation import GRANITE_SCOPE
from aspd.multimodel.posthoc.artifacts import sha256_file, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepared", type=Path, required=True)
    p.add_argument("--discovery", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    prepared, prep_sha = sealed(args.prepared)
    pilot = native_causal(args.discovery)
    meta = pilot["manifest"]
    if (
        meta["model"] != "granite"
        or meta["split"] != "discovery"
        or meta["prepared_sha"] != prep_sha
        or meta["checkpoint_sha"] != prepared["checkpointSha256"]
        or prepared["staged_families"]["heldout"] != 24
    ):
        raise ValueError("native confirmation requires the matching eight-family Granite discovery")
    contrasts = pilot["formats"]["day_first"]["matched_content_minus_code"]
    for result in contrasts.values():
        if result["n"] != 8 or result["ci95"][0] <= 0:
            raise ValueError("Granite orthogonal content did not beat the code comparator")
    plan = {
        "direction": "ISO source contrast -> day-first recipient",
        "model": "granite",
        "source_site": "L31 output final native month token",
        "restoration_site": "L32 native MLP write, same source token",
        "receiver": "L33 H27 month-span V message, clean recipient routing; L33 query MLP",
        "effect": "positive signed fraction of naturally occurring within-format changed-month direction",
        "norm": "equal donor magnitude across projected target, matched code and random controls",
        "control": "product-code and ISO day-number direction projected out, then norm-match remaining date contrast",
        "floor": "1e-5 same-shape parity; >= 90 percent target higher than 10 times measured message floor",
        "criteria": [
            "at least 12 independent paired families, pointwise 95 percent bootstrap lower bounds above zero",
            "projected target exceeds equal-norm code and random controls on both live readouts",
            "source L32 MLP restoration attenuates projected target on both readouts",
            "test paired target attenuation against code and random attenuation separately",
        ],
        "reverse_direction": "record all live controls as counterevidence; no reverse restoration or confirmation claim",
        "discovery_contrasts": contrasts,
    }
    args.output.mkdir()
    write_json(args.output / "plan.json", plan)
    seal(
        args.output,
        {
            "model": "granite",
            "split": "discovery",
            "prepared_sha": prep_sha,
            "source_discovery_sha": pilot["sha"],
            "scope": GRANITE_SCOPE,
            "driver_sha": sha256_file(Path(__file__)),
        },
        ["plan.json"],
    )


if __name__ == "__main__":
    main()
