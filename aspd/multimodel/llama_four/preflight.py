"""Admission checks for measured four-owner native and recovery preflight receipts."""

import json
import math
import re
from pathlib import Path

from aspd.multimodel.v3.llama_four import ORDER

from .metrics import aggregate
from .native import source_layouts
from .recovery import Recovery
from .settings import fingerprint


def is_digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def matrix_ids(config):
    _, layouts = source_layouts(config)
    return {target.key.split(".", 1)[1] for target in layouts["base"].targets()}


def verify_native_receipt(report, config):
    """Require exact PEFT arithmetic; quantization and logits are descriptive."""
    expected = matrix_ids(config)
    if set(report) != set(ORDER):
        raise ValueError("Native verification must contain exactly four owners")
    for name in ORDER:
        owner = report[name]
        if owner.get("eos_token_ids") != [128001, 128008, 128009]:
            raise ValueError(f"Unexpected native EOS receipt for {name}")
        if name == "base":
            continue
        matrices = owner.get("matrices", {})
        if set(matrices) != expected:
            raise ValueError(f"Incomplete selected matrix inventory for {name}")
        for key, row in matrices.items():
            entries = row.get("peft_arithmetic_mismatches")
            error = row.get("peft_arithmetic_max_abs_error")
            norms = [row.get(field) for field in ("lora_frobenius", "merged_delta_frobenius")]
            if (
                type(entries) is not int
                or entries != 0
                or error != 0.0
                or any(type(x) not in (float, int) or not math.isfinite(x) or x < 0 for x in norms)
            ):
                raise ValueError(f"PEFT merge arithmetic or numerics failed for {name}/{key}")
        probes = owner.get("probe_logit_relative_l2", [])
        if not probes or any(
            type(x) not in (float, int) or not math.isfinite(x) or x < 0 for x in probes
        ):
            raise ValueError(f"No finite merged versus unmerged logit diagnostics for {name}")
    return {
        "targets": len(ORDER) - 1,
        "matrices_checked": len(expected) * (len(ORDER) - 1),
        "arithmetic_mismatches": 0,
        "policy": "exact_expected_peft_weight_arithmetic",
    }


def expected_trajectory(config):
    dense, sparse = config.warmup_updates, config.sparse_updates
    updates = [("A" if i <= dense else "B", i) for i in range(1, dense + sparse + 1)]
    milestones = getattr(config, "milestones", ())
    validations = [("A", dense)] + [
        ("B", dense + i)
        for i in range(1, sparse + 1)
        if i == sparse or i % config.validation_every == 0 or i in milestones
    ]
    return updates, validations


def validate_trajectory(report, config):
    """Reject incomplete or duplicated rows before comparing numerical results."""
    if (
        report.get("lineage") != "checkpoint_bound"
        or not report.get("run_id")
        or any(
            report.get(key) for key in ("incomplete_events", "abandoned_events", "interrupted_logs")
        )
    ):
        raise ValueError("Preflight trajectory has invalid lineage or incomplete events")
    expected_updates, expected_validation = expected_trajectory(config)
    anchors_seen = set()
    heldout = None
    expected_matrices = matrix_ids(config)
    for split, expectation, pool_count in (
        ("training", expected_updates, config.pools_per_update),
        ("validation", expected_validation, config.validation_pools),
    ):
        rows = report[split]
        if [(row["stage"], row["update"]) for row in rows] != expectation:
            raise ValueError(f"Unexpected or incomplete {split} update sequence")
        for row in rows:
            owners, pools = row["models"], row["ordered_pool_sha256"]
            if (
                set(owners) != set(ORDER)
                or len(pools) != pool_count
                or not row["ordered_anchors_verified"]
                or not all(map(is_digest, pools))
                or len(set(pools)) != len(pools)
            ):
                raise ValueError(f"Invalid four-owner pool receipt for {split}")
            if split == "training":
                if row["exposures"] != row["update"] * config.batch or anchors_seen.intersection(
                    pools
                ):
                    raise ValueError("Repeated pools or inconsistent exposure receipt")
                anchors_seen.update(pools)
            else:
                heldout = pools if heldout is None else heldout
                if heldout != pools:
                    raise ValueError("Preflight validation changed its fixed anchors")
            if row["stage"] != "B":
                continue
            local = row["update"] - config.warmup_updates
            detail = split == "validation" or local % 64 == 1 or local == config.sparse_updates
            if not detail:
                continue
            support = row["measured_positive_support_sha256"]
            if set(support) != {"pre", "mid"} or any(
                len(values) != pool_count or not all(map(is_digest, values))
                for values in support.values()
            ):
                raise ValueError("Missing measured PRE/MID support fingerprints")
            unified = getattr(config, "unified", False)
            if unified and split == "training":
                if (
                    "delta_loss" in row["global_mean_over_pools"]
                    or any("full_dictionary_delta_by_matrix" in owner for owner in owners.values())
                    or row["factor_gradient_probes"]
                ):
                    raise ValueError("Unexpected Delta computation in unified training receipt")
                continue
            for name in ORDER[1:]:
                field = "full_dictionary_delta_by_matrix" if unified else "delta_by_matrix"
                matrices = owners[name].get(field, {})
                if set(matrices) != expected_matrices or any(
                    not all(
                        math.isfinite(metrics[key])
                        for key in ("squared_error", "native_energy", "prediction_energy")
                    )
                    for metrics in matrices.values()
                ):
                    raise ValueError(
                        f"Missing or nonfinite target-specific Delta metrics for {name}"
                    )
    total = (config.warmup_updates + config.sparse_updates) * config.batch
    saved = report.get("latest_checkpoint_by_owner", {})
    if set(saved) != set(ORDER) or any(
        row is None
        or row["stage"] != "B"
        or row["update"] != expected_updates[-1][1]
        or row["stage_update"] != config.sparse_updates
        or not is_digest(row["manifest_sha256"])
        for row in saved.values()
    ):
        raise ValueError("Terminal sparse recovery receipt is missing")
    if len({(r["serial"], r["path"], r["manifest_sha256"]) for r in saved.values()}) != 1:
        raise ValueError("Owners disagree about the terminal recovery checkpoint")
    return {
        "dense_updates": config.warmup_updates,
        "sparse_updates": config.sparse_updates,
        "accepted_anchors": total,
        "validation_events": len(expected_validation),
    }


def compare_runs(config, paths):
    reports = [aggregate(path) for path in paths]
    counts = [validate_trajectory(report, config) for report in reports]
    signatures, identities, terminals = [], [], []
    for path, report in zip(paths, reports, strict=True):
        root = Path(path).resolve()
        manifest = json.loads((root / "run.json").read_text())
        identity = manifest["identity"]
        identities.append(identity)
        terminal = report["latest_checkpoint_by_owner"]["base"]
        checkpoint = Path(terminal["path"]).resolve(strict=True)
        if checkpoint.parent != root / "stage-b":
            raise ValueError("Terminal checkpoint does not belong to this run")
        Recovery(root, identity, stage="B").inspect(checkpoint, expected_receipt=terminal)
        terminals.append(terminal["manifest_sha256"])
        signatures.append(
            fingerprint(
                [
                    {k: v for k, v in row.items() if k != "attempt_id"}
                    for split in ("training", "validation")
                    for row in report[split]
                ]
            )
        )
    if len(set(signatures)) != 1 or any(x != identities[0] for x in identities[1:]):
        raise ValueError("Continuous and resumed four-owner execution differs")
    return {
        "status": "PASS",
        **counts[0],
        "identity": identities[0],
        "trajectory_sha256": signatures[0],
        "terminal_manifest_sha256": terminals,
    }


def qualification_receipt(config, config_path, run_paths, native_record, native_digest):
    """Read actual recorded inputs and measurements. Current CLI arguments alone prove no run identity."""
    from .gpu_evidence import profile_evidence, validate_gpu
    from .identity import execution_source, model_identity
    from .settings import FULL, REDUCED, digest

    config.require(FULL, REDUCED)
    code, source, models = (
        execution_source(),
        digest(config.source_manifest),
        model_identity(config),
    )
    weights = native_record["merged_weights_sha256"]
    expected_native = {
        "execution_sha256": code,
        "source_manifest_sha256": source,
        "selected_layers": list(config.layers),
        "models": models,
    }
    if any(native_record.get(k) != v for k, v in expected_native.items()):
        raise ValueError("Native arithmetic receipt belongs to different models, code or layers")
    native = verify_native_receipt(native_record["matrices"], config)
    reports, runs, identities = [], [], []
    for path in run_paths:
        root = Path(path).resolve()
        manifest = json.loads((root / "run.json").read_text())
        identity = manifest["identity"]
        if (
            (config.unified and manifest.get("objective_variant") != config.variant)
            or manifest["settings"] != json.loads(json.dumps(config.resolved()))
            or manifest["execution_sha256"] != code
            or manifest["model_manifest_sha256"] != source
            or manifest["models"] != models
            or identity["config_file_sha256"] != digest(config_path)
            or identity["config_fingerprint"]
            != fingerprint({"settings": config.resolved(), "model_manifest": source})
        ):
            raise ValueError(
                "GPU trajectory was executed with a different configuration or source identity"
            )
        report = aggregate(root)
        counts = validate_trajectory(report, config)
        terminal = report["latest_checkpoint_by_owner"]["base"]
        checkpoint = Path(terminal["path"]).resolve(strict=True)
        if checkpoint.parent != root / "stage-b":
            raise ValueError("Stage B recovery belongs to another run")
        Recovery(root, identity, stage="B").inspect(checkpoint, expected_receipt=terminal)
        runs.append(
            profile_evidence(root, report, config, require_snapshot=config.protocol == FULL)
        )
        reports.append(report)
        identities.append(identity)
    if config.protocol == REDUCED:
        parity = compare_runs(config, run_paths)["trajectory_sha256"]
    else:
        parity = None
    receipt = {
        "schema": 2,
        "protocol": config.protocol,
        "execution_sha256": code,
        "source_manifest_sha256": source,
        "models": models,
        "merged_weights_sha256": weights,
        "selected_layers": list(config.layers),
        "components": config.components,
        "pool": config.pool,
        "pools_per_update": config.pools_per_update,
        "identity": identities[0],
        "run_settings": json.loads(json.dumps(config.resolved())),
        "runs": runs,
        **counts,
        "native": native,
        "native_sha256": native_digest,
        "trajectory_sha256": parity,
        "measured_median_anchors_per_second": min(run["throughput"] for run in runs),
    }
    if config.unified:
        receipt["objective_variant"] = config.variant
    from dataclasses import replace

    # A small epsilon leaves the producer's checks about schema and observations;
    # the review consumer imposes the researched launch margin.
    production = replace(config, aux_k=2048) if config.protocol == REDUCED else config
    validate_gpu(
        receipt,
        production,
        "full" if config.protocol == FULL else "reduced",
        code=code,
        source=source,
        models=models,
        weights=weights,
        margin=1e-9,
    )
    return receipt
