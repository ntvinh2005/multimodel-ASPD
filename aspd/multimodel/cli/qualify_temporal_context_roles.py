"""Apply the frozen family-level Experiment A confirmation decisions."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from aspd.multimodel.cli.evaluate_temporal_format import jsonl, seal, sealed
from aspd.multimodel.cli.summarize_temporal_context_roles import aggregate_profiles
from aspd.multimodel.posthoc.artifacts import sha256_file, write_json
from aspd.multimodel.v3.temporal_format import paired_ci

ROLES = {"calendar", "warehouse"}


def paired(rows, value, seed, resamples):
    """Average role pairs and count only independent complete families."""
    groups = defaultdict(dict)
    recurrent = 0
    n_cases = 0
    for row in rows:
        effect = value(row)
        if effect is not None:
            group, role = row["group"], row["role"]
            if role in groups[group]:
                raise ValueError("duplicate case in a fixed family comparison")
            groups[group][role] = effect
            recurrent += int(effect > 0)
            n_cases += 1
    eligible = [sum(family.values()) / 2 for family in groups.values() if set(family) == ROLES]
    return {**paired_ci(eligible, seed=seed, resamples=resamples),
            "positive_cases": recurrent, "eligible_cases": n_cases}


def clean_floor(row, cfg):
    return max(cfg["numeric"]["frozen_discovery_floor_normalized"],
               abs(row["delta_normalized"]["no_op"]), row["clean_capture_delta_normalized"])


def qualifier(causal, profiles, criteria):
    controls = {
        (r["example"], r["component"]): r for r in profiles if r["position"] == "complete"
    }
    interval = criteria["interval"]
    seed, resamples = interval["seed"], interval["resamples"]
    min_n = criteria["minimum_jointly_eligible_families_per_wording"]
    observations = aggregate_profiles(profiles, seed, resamples)
    if any(r["outside_write_max_abs"] > criteria["numeric"]["outside_write_tolerance"] for r in causal):
        raise ValueError("outside-write tolerance was exceeded")
    result = {}
    for model, target in criteria["model_targets"].items():
        out = result[model] = {"structural": {}, "selectivity": {}, "mediation": {},
                               "learned_controls": {}}
        receiver = target["primary_receiver"]
        requested_obs = {
            *(f"calendar_minus_warehouse/{x}" for x in criteria["wordings"]["observational"]),
            "calendar_minus_warehouse/plain/absolute_minus_paraphrase_gap",
        }
        present = [r for r in observations if r["component"] == target["source"] and
                   r["position"] == "complete" and r["signal"] == "normalized" and
                   r["contrast"] in requested_obs]
        out["role_association"] = {
            "conditions": present,
            "pass": {r["contrast"] for r in present} == requested_obs
            and all(r["n"] >= min_n and r["ci95"][0] > 0 for r in present),
        }
        for wording in criteria["wordings"]["causal"]:
            cases = [r for r in causal if r["model"] == model and r["wording"] == wording]
            o_rows = [r for r in cases if r["trace"] == "o_to_motif" and r["receiver"] == receiver]
            structural = {}
            for trace in ("local_1117_to_7417", "local_7417_to_1529"):
                structural[trace] = paired(
                    [r for r in cases if r["trace"] == trace],
                    lambda r: abs(r["delta_normalized"]["remove"]) - clean_floor(r, criteria)
                    if r["source_active"] and r["receiver_active"] else None, seed, resamples,
                )
            out["structural"][wording] = structural

            def gaps(r, key):
                if not (r["receiver_active"] and r["donor_interchange_eligible"]
                        and r["same_role_interchange_eligible"]):
                    return None
                marker = r["receiver"]
                donor_gap = controls[r["donor_example"], marker]["signed_normalized"] - controls[
                    r["example"], marker]["signed_normalized"]
                if donor_gap == 0:
                    return None
                v = r["delta_normalized"]
                floor = clean_floor(r, criteria)
                if key == "direction":
                    return (1 if donor_gap > 0 else -1) * v["opposite_role"] - floor
                return abs(v["opposite_role"]) - abs(v[key]) - floor

            out["selectivity"][wording] = {
                key: paired(o_rows, lambda r, key=key: gaps(r, key), seed, resamples)
                for key in ("direction", "same_role_paraphrase", "matched_norm")
            }
            learned = {}
            for i, peer in enumerate(o_rows[0]["peers"]):
                arm = f"peer_remove_{i}"

                def compare(r, per_unit, i=i, arm=arm):
                    if not r["source_active"] or not r["receiver_active"] or not r["peer_support"][i]:
                        return None
                    a = abs(r["delta_normalized"]["remove"])
                    b = abs(r["delta_normalized"][arm])
                    source = r["realized_source_norm"]["remove"]
                    control = r["realized_source_norm"][arm]
                    if per_unit:
                        return a / source - b / control if min(source, control) > 0 else None
                    return a - b

                learned[peer] = {
                    "candidate_minus_peer": paired(o_rows, lambda r, f=compare: f(r, False), seed, resamples),
                    "candidate_minus_peer_per_unit_applied": paired(o_rows, lambda r, f=compare: f(r, True),
                                                                     seed, resamples),
                }
            out["learned_controls"][wording] = learned

            if terminal := target.get("restoration_readout"):
                at_terminal = [r for r in cases if r["trace"] == "o_to_motif" and r["receiver"] == terminal]

                def attenuation(r, label):
                    if not r["receiver_active"] or not r["source_active"] or (
                        label == "opposite_role" and not r["donor_interchange_eligible"]
                    ):
                        return None
                    restore = f"{label}_restore_down"
                    for field in ("requested_source_norm", "realized_source_norm"):
                        if r[field][label] != r[field][restore]:
                            raise ValueError("restoring Down changed the applied O intervention")
                    vals = r["delta_normalized"]
                    return abs(vals[label]) - abs(vals[restore]) - clean_floor(r, criteria)

                out["mediation"][wording] = {
                    label: paired(at_terminal, lambda r, label=label: attenuation(r, label), seed, resamples)
                    for label in ("opposite_role", "remove")
                }

        def passes(stats):
            return stats["n"] >= min_n and stats["ci95"][0] > 0

        out["structural_pass"] = all(
            passes(stats) and stats["positive_cases"] == stats["eligible_cases"]
            for cell in out["structural"].values() for stats in cell.values())
        out["selectivity_pass"] = all(
            passes(stats) for cell in out["selectivity"].values() for stats in cell.values())
        out["mediation_pass_by_intervention"] = {
            name: all(passes(cell[name]) for cell in out["mediation"].values()) if out["mediation"] else None
            for name in ("opposite_role", "remove")
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("criteria", "input", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    criteria = json.loads(args.criteria.read_text())
    manifest, digest = sealed(args.input)
    if (
        manifest["split"] != "heldout"
        or manifest["preparedSha256"] != criteria["preparation_manifest_sha256"]
        or manifest["discoveryManifestSha256"] != criteria["discovery_manifest_sha256"]
        or sha256_file(args.input / "frozen_controls.json") != criteria["frozen_controls_sha256"]
        or manifest["checkpointSha256"] != criteria["checkpoint_manifest_sha256"]
    ):
        raise ValueError("confirmation inputs do not match the discovery-frozen criteria")
    results = qualifier(list(jsonl(args.input / "causal.jsonl")),
                        list(jsonl(args.input / "components.jsonl")), criteria)
    args.output.mkdir()
    write_json(args.output / "qualification.json", results)
    seal(
        args.output,
        {"confirmationManifestSha256": digest, "decisionSha256": sha256_file(args.criteria),
         "checkpointSha256": manifest["checkpointSha256"], "dataset": manifest["dataset"]},
        ("qualification.json",),
    )
    print(json.dumps({m: {k: v for k, v in o.items() if "pass" in k} for m, o in results.items()}))


if __name__ == "__main__":
    main()
