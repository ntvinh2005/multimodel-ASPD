"""Apply the frozen Experiment A prefix-content confirmation protocol."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from aspd.multimodel.cli.evaluate_temporal_format import jsonl, seal, sealed
from aspd.multimodel.cli.qualify_temporal_context_roles import paired
from aspd.multimodel.posthoc.artifacts import sha256_file, write_json


def qualify(rows, criteria):
    raw = {(r["model"], r["example"]): r for r in rows}
    seed = criteria["interval"]["seed"]
    resamples = criteria["interval"]["resamples"]
    minimum = criteria["minimum_complete_clean_active_family_pairs_per_wording"]
    floor = criteria["numeric"]["floor_from_discovery_normalized"]
    noop_max = criteria["numeric"]["no_op_max_abs_normalized"]
    if any(abs(r["arms"]["no_op"]["normalized_signed"]) > noop_max for r in rows):
        raise ValueError("attention replay no-op failed the frozen tolerance")
    out = {}
    for model, component in criteria["model_receivers"].items():
        details = {}
        for wording in criteria["wordings"]:
            cases = [r for r in rows if r["model"] == model and r["wording"] == wording]
            if any(r["component"] != component for r in cases):
                raise ValueError("attention replay receiver differs from frozen target")

            def effect(row, contrast):
                donor = raw[row["model"], row["donor"]]
                natural = donor["baseline"] - row["baseline"]
                if not row["receiver_active"] or not donor["receiver_active"] or not natural:
                    return None
                arms = row["arms"]
                case_floor = max(floor, row["baseline_capture_disagreement_normalized"],
                                 abs(arms["no_op"]["normalized_signed"]))
                cross = arms["opposite_role"]["normalized_signed"]
                if contrast == "toward_donor":
                    return math.copysign(1.0, natural) * cross - case_floor
                if contrast == "matched_norm" and not math.isclose(
                    arms["opposite_role"]["requested_l2"], arms["matched_norm"]["requested_l2"],
                    rel_tol=1e-5, abs_tol=0.0,
                ):
                    raise ValueError("randomized control does not match requested norm")
                return abs(cross) - abs(arms[contrast]["normalized_signed"]) - case_floor

            results = {
                c: paired(cases, lambda r, c=c: effect(r, c), seed, resamples)
                for c in ("toward_donor", "same_role_paraphrase", "matched_norm")
            }
            details[wording] = {
                "eligible": results, "total_cases": len(cases),
                "active_recipient_cases": sum(r["receiver_active"] for r in cases),
                "max_baseline_disagreement_normalized": max(
                    r["baseline_capture_disagreement_normalized"] for r in cases),
                "max_p_v_reconstruction_error": max(r["attention_reconstruction_max_abs"] for r in cases),
                "pass": all(v["n"] >= minimum and v["ci95"][0] > 0 for v in results.values()),
            }
        out[model] = {"wordings": details, "pass": all(d["pass"] for d in details.values())}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "role-measurement", "criteria", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    criteria = json.loads(args.criteria.read_text())
    manifest, digest = sealed(args.input)
    profile, profile_sha = sealed(args.role_measurement)
    if (
        manifest["split"] != "heldout" or manifest["pilot"]
        or profile["split"] != "heldout" or profile["pilot"]
        or manifest["profileSha256"] != profile_sha
        or profile["discoveryManifestSha256"] != criteria["role_discovery_manifest_sha256"]
        or manifest["preparedSha256"] != criteria["preparation_manifest_sha256"]
        or manifest["checkpointSha256"] != criteria["checkpoint_manifest_sha256"]
    ):
        raise ValueError("prefix confirmation inputs differ from frozen premises")
    result = qualify(list(jsonl(args.input / "attention.jsonl")), criteria)
    args.output.mkdir()
    write_json(args.output / "qualification.json", result)
    seal(
        args.output,
        {"prefixConfirmationManifestSha256": digest, "roleConfirmationManifestSha256": profile_sha,
         "decisionSha256": sha256_file(args.criteria),
         "checkpointSha256": manifest["checkpointSha256"], "dataset": manifest["dataset"]},
        ("qualification.json",),
    )
    print(json.dumps({m: d["pass"] for m, d in result.items()}))


if __name__ == "__main__":
    main()
