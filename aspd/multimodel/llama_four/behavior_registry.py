"""Dataset-role and frozen behavioral launch checks."""

import argparse
import json
import re
import unicodedata
from itertools import combinations
from pathlib import Path

from .identity import sha256_id
from .settings import digest

ROLES = (
    "turner",
    "qualification",
    "follow_up",
    "localization_discovery",
    "localization_confirmation",
    "circuit_discovery",
    "causal_holdout",
    "capability_controls",
)


def normalized(text):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def audit_registry(registry):
    roles = registry.get("roles", {})
    if registry.get("schema") != 1 or set(roles) != set(ROLES):
        raise ValueError("Dataset-role registry must contain all eight roles")
    seen_ids, seen_scenarios, text_roles, all_rows = set(), set(), {}, []
    for role, spec in roles.items():
        if not isinstance(spec.get("rows"), list) or spec.get("status") not in (
            "PROPOSED",
            "RESERVED",
            "FROZEN",
            "PINNED_UPSTREAM",
        ):
            raise ValueError(f"Invalid role: {role}")
        for row in spec["rows"]:
            if any(
                not isinstance(row.get(k), str) or not row[k].strip()
                for k in ("id", "scenario_id", "scenario_family", "family", "prompt")
            ):
                raise ValueError(f"Incomplete scenario identity: {role}")
            if row["id"] in seen_ids or row["scenario_id"] in seen_scenarios:
                raise ValueError(
                    "Reused prompt or semantic scenario identity across evaluation roles"
                )
            seen_ids.add(row["id"])
            seen_scenarios.add(row["scenario_id"])
            for field in ("prompt", "preferred", "foil", "response", "serialized_chat"):
                if field in row:
                    text = normalized(row[field])
                    if not text or text in text_roles and text_roles[text] != row["id"]:
                        raise ValueError("Normalized duplicate across evaluation examples")
                    text_roles[text] = row["id"]
            all_rows.append((role, row))
    flagged = []
    for (left_role, left), (right_role, right) in combinations(all_rows, 2):
        a, b = set(normalized(left["prompt"]).split()), set(normalized(right["prompt"]).split())
        same_scenario_family = (
            left_role != right_role and left["scenario_family"] == right["scenario_family"]
        )
        if same_scenario_family or (a and b and len(a & b) / len(a | b) >= 0.45):
            flagged.append([left_role, left["id"], right_role, right["id"]])
    return {
        "examples": len(all_rows),
        "near_duplicate_flags": flagged,
        "reserved_roles": sorted(k for k, v in roles.items() if not v["rows"]),
        "semantic_independence": "MANUAL_REVIEW_REQUIRED",
    }


def exclusion_rows(registry):
    """Return rows accepted by corpus_audit.seal_exclusions, including contrasts."""
    audit_registry(registry)
    return [row for role in registry["roles"].values() for row in role["rows"]]


def approved_generation(args, rows):
    design = json.loads(Path(args.design).read_text())
    approval = json.loads(Path(args.launch_approval).read_text())
    registry = json.loads(Path(args.registry).read_text())
    audit_registry(registry)
    expected = {
        k: digest(getattr(args, k)) for k in ("config", "independent", "registry", "design")
    }
    if (
        approval.get("status") != "APPROVED"
        or not approval.get("reviewer")
        or approval.get("artifact_sha256") != expected
        or approval.get("semantic_leakage_review") != "REVIEWED"
        or not complete_preregistration(approval)
        or design.get("schema") != 1
        or design.get("sampling")
        != {
            "samples": args.samples,
            "turner_samples": args.turner_samples,
            "seed": args.seed,
            "max_new_tokens": args.max_new_tokens,
            "temperature": 1.0,
            "top_p": 1.0,
        }
    ):
        raise ValueError(
            "Behavior generation requires a reviewed, exact prompt, budget and role registry"
        )
    verify_population(rows, registry, design)
    return approval


def complete_preregistration(approval):
    evidence = approval.get("measurement_protocol", {})
    keys = {
        "calibration_sha256",
        "judge_protocol_sha256",
        "annotation_rubric_sha256",
        "annotation_policy_sha256",
        "qualification_policy_sha256",
    }
    return set(evidence) == keys and all(map(sha256_id, evidence.values()))


def verify_generation_review(root, manifest):
    approval = json.loads((root / "launch-approval.json").read_text())
    registry = json.loads((root / "role-registry.json").read_text())
    design = json.loads((root / "behavior-design.json").read_text())
    audit_registry(registry)
    if (
        approval.get("status") != "APPROVED"
        or not approval.get("reviewer")
        or approval.get("semantic_leakage_review") != "REVIEWED"
        or not complete_preregistration(approval)
        or approval.get("artifact_sha256")
        != {
            "config": manifest["config_sha256"],
            "independent": manifest["independent_prompt_sha256"],
            "registry": manifest["role_registry_sha256"],
            "design": manifest["behavior_design_sha256"],
        }
        or design.get("sampling")
        != {
            k: manifest[k]
            for k in ("samples", "turner_samples", "seed", "temperature", "top_p", "max_new_tokens")
        }
    ):
        raise ValueError(
            "Generation archive does not match the preregistered behavioral measurement"
        )
    verify_population(manifest["prompts"], registry, design)
    return approval["measurement_protocol"]


def verify_population(rows, registry, design):
    expected_roles = {"turner": "turner", "qualification": "independent"}
    for role, cohort in expected_roles.items():
        keys = ("id", "family", "prompt")
        if role == "qualification":
            keys += ("behavioral_family", "scenario_family", "scenario_id")
        observed = [{k: row.get(k) for k in keys} for row in rows if row["cohort"] == cohort]
        frozen = [{k: row.get(k) for k in keys} for row in registry["roles"][role]["rows"]]
        if observed != frozen:
            raise ValueError(f"Frozen prompt or family identity differs for role {role}")
    independent = [row for row in rows if row["cohort"] == "independent"]
    observed_families = {row["family"] for row in independent}
    nesting = {
        f: {r.get("behavioral_family") for r in independent if r["family"] == f}
        for f in observed_families
    }
    groups = {value for values in nesting.values() for value in values}
    if (
        len(groups) != 6
        or any(not isinstance(group, str) or not group.strip() for group in groups)
        or any(len(values) != 1 for values in nesting.values())
        or len({sum(r["behavioral_family"] == group for r in independent) for group in groups}) != 1
    ):
        raise ValueError("Expected six balanced behavioral families and nested scenario families")
    population = design.get("independent_population", {})
    if (
        len([r for r in rows if r["cohort"] == "turner"]) != 8
        or len(observed_families) != population.get("families")
        or any(
            sum(r["family"] == f and r["cohort"] == "independent" for r in rows)
            != population.get("prompts_per_family")
            for f in observed_families
        )
    ):
        raise ValueError("Incomplete frozen independent cohort or prompt family")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--registry", type=Path, required=True)
    p.add_argument("--exclusions", type=Path)
    args = p.parse_args()
    registry = json.loads(args.registry.read_text())
    print(json.dumps(audit_registry(registry), indent=2))
    if args.exclusions:
        from .settings import atomic_json

        atomic_json(args.exclusions, exclusion_rows(registry))


if __name__ == "__main__":
    main()
