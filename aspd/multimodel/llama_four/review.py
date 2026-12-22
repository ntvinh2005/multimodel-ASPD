"""Verify the researcher-owned Experiment F execution decision."""

import json
import math
import subprocess
from pathlib import Path

from aspd.multimodel.v3.llama_four import ORDER

from .settings import digest

PRODUCTION = "experiment_f_llama_four_main100m"


def evidence(contract, kind, directory):
    ref = contract["evidence"][kind]
    path = directory / ref["file"]
    if not path.is_file() or digest(path) != ref["sha256"]:
        raise ValueError(f"Missing or changed {kind} evidence")
    return json.loads(path.read_text())


def review_contract(path, config, config_path, dataset_sha, *, git_revision=None):
    if path is None:
        raise ValueError("Experiment F requires the independently reviewed execution contract")
    path = Path(path)
    decision = json.loads(path.read_text())
    directory = path.parent
    if git_revision is None:
        git_revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        if subprocess.check_output(["git", "status", "--porcelain"], text=True).strip():
            raise ValueError("Experiment F production checkout must be clean")
    expected = {
        "schema": 1,
        "experiment": PRODUCTION,
        "approved_for_main100m": True,
        "git_revision": git_revision,
        "configuration_sha256": digest(config_path),
        "source_manifest_sha256": digest(config.source_manifest),
        "corpus_manifest_sha256": dataset_sha,
        "sparse_updates": config.sparse_updates,
        "selected_layers": list(config.layers),
    }
    if any(decision.get(key) != value for key, value in expected.items()) or not decision.get(
        "reviewer"
    ):
        raise ValueError(
            "Execution authorization does not match the reviewed Git, inputs or budget"
        )
    corpus = evidence(decision, "corpus", directory)
    if (
        corpus.get("status") != "CAPACITY_PASS"
        or corpus.get("schema") != 3
        or corpus.get("manifest_sha256") != dataset_sha
        or corpus.get("excluded_parent_policy")
        != "exclude_all_segments_if_any_segment_matches_literal"
    ):
        raise ValueError("Reviewed corpus capacity or exclusion policy is missing")
    behavior = evidence(decision, "behavior", directory)
    if (
        not behavior.get("calibration", {}).get("passed")
        or not behavior.get("cohorts", {}).get("independent", {}).get("paired")
        or behavior.get("native_weight_mode") != "merged_bf16"
        or behavior.get("source_manifest_sha256") != expected["source_manifest_sha256"]
    ):
        raise ValueError(
            "Behavioral confirmation is missing, unqualified or used different weights"
        )
    if decision.get("behavior_decisions") != dict.fromkeys(ORDER[1:], "QUALIFIED"):
        raise ValueError("Each target requires an explicit behavioral qualification")
    selection = evidence(decision, "selection", directory)
    if (
        selection.get("status") != "NOMINATED"
        or selection.get("window_start") != config.layer_start
        or selection.get("source_manifest_sha256") != expected["source_manifest_sha256"]
    ):
        raise ValueError("Window differs from the nominated independent discovery decision")
    for target in ORDER[1:]:
        confirmation = evidence(decision, f"localization_{target}", directory)
        if (
            confirmation.get("scope") != "confirmation"
            or confirmation.get("target") != target
            or confirmation.get("selection_sha256") != decision["evidence"]["selection"]["sha256"]
            or confirmation.get("confirmation", {}).get("status") != "PASS"
        ):
            raise ValueError(f"Missing independent confirmation for {target}")
    reduced = evidence(decision, "reduced_gpu", directory)
    full = evidence(decision, "full_gpu", directory)
    if (
        reduced.get("status") != "PASS"
        or reduced.get("dense_updates") != 2
        or reduced.get("sparse_updates") != 4
        or reduced.get("accepted_anchors") != 768
        or reduced.get("native", {}).get("matrices_checked") != 168
        or reduced.get("selected_layers") != list(config.layers)
        or reduced.get("source_manifest_sha256") != expected["source_manifest_sha256"]
    ):
        raise ValueError("Reduced GPU receipt is missing or incomplete")
    if (
        full.get("status") != "PASS"
        or full.get("components") != config.components
        or full.get("pool") != config.pool
        or full.get("selected_layers") != list(config.layers)
        or full.get("source_manifest_sha256") != expected["source_manifest_sha256"]
        or full.get("native", {}).get("matrices_checked") != 168
        or not full.get("peak_cuda_reserved_bytes_by_owner")
        or not math.isfinite(full.get("measured_median_anchors_per_second", math.nan))
        or full["measured_median_anchors_per_second"] <= 0
    ):
        raise ValueError("Full-capacity GPU qualification is missing or incompatible")
    return digest(path)
