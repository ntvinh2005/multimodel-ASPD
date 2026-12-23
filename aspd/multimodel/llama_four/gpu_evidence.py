"""Schema and producer checks for qualification-only GPU receipts."""

import math
from pathlib import Path

from aspd.multimodel.v3.llama_four import ORDER

from .identity import sha256_id
from .journal import scan_records
from .settings import FULL, REDUCED, digest, fingerprint

COMMON_PHASES = {
    "native_model_loading",
    "native_capture",
    "dense_uab_backward",
    "sparse_reconstruction",
    "physical_factor_backward",
    "internal_delta_gradient_probe",
    "distributed_gradient_sync",
    "adam_update",
    "stage_b_adam_initialization",
    "delta_calibration",
    "validation",
    "checkpoint_write_and_verify",
    "stage_b_verify_and_load",
}
FULL_PHASES = COMMON_PHASES | {"active_auxk_backward", "snapshot_export"}


def positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def validate_auxk(rows, capacity, aux_k, *, unified=False):
    if set(rows) != {"none", "small", "budget", "large"}:
        raise ValueError("Missing complete qualification-only AuxK cases")
    for name, row in rows.items():
        eligible = row.get("eligible")
        if type(eligible) is not int or not 0 <= eligible <= capacity:
            raise ValueError("Invalid AuxK eligibility receipt")
        if (
            name == "none"
            and eligible != 0
            or name == "small"
            and not 0 < eligible < aux_k
            or name == "budget"
            and eligible != aux_k
            or name == "large"
            and eligible != capacity
        ):
            raise ValueError("Wrong controlled AuxK population")
        if row.get("detached_residual") is not True or row.get("clean_parameter_grads") is not True:
            raise ValueError("AuxK qualification gradient isolation is unverified")
        keys = (
            ("positive", "highest_index_positive")
            if unified
            else ("shared_positive", "delta_positive")
        )
        for key in keys:
            observed = row.get(key)
            if type(observed) is not int or (observed != 0 if name == "none" else observed <= 0):
                raise ValueError("Missing required positive AuxK activation")
        for metric in ("loss", "score_grad_norm", "decoder_grad_norm"):
            value = row.get(metric)
            if value != 0 if name == "none" else not positive(value):
                raise ValueError(f"Invalid AuxK {metric}")


def validate_gpu(receipt, production, kind, *, code, source, models, weights, margin):
    mode = FULL if kind == "full" else REDUCED
    components, pool, pools = (
        (production.components, production.pool, production.pools_per_update)
        if kind == "full"
        else (2048, 128, 1)
    )
    expected = {
        "schema": 2,
        "protocol": mode,
        "execution_sha256": code,
        "source_manifest_sha256": source,
        "models": models,
        "merged_weights_sha256": weights,
        "selected_layers": list(production.layers),
        "components": components,
        "pool": pool,
        "pools_per_update": pools,
        "dense_updates": 2,
        "sparse_updates": 4,
        "accepted_anchors": 6 * pool * pools,
    }
    if production.unified:
        expected["objective_variant"] = production.variant
    elif "objective_variant" in receipt and receipt["objective_variant"] != production.variant:
        raise ValueError("GPU architecture/objective variant differs from production")
    settings = receipt.get("run_settings", {})
    if (
        kind not in ("reduced", "full")
        or not isinstance(settings, dict)
        or (
            receipt.get("identity", {}).get("config_fingerprint")
            != fingerprint({"settings": settings, "model_manifest": source})
            or settings.get("protocol") != mode
            or any(
                settings.get(k) != expected[k]
                for k in ("components", "pool", "pools_per_update", "sparse_updates")
            )
            or settings.get("warmup_updates") != expected["dense_updates"]
            or settings.get("aux_k") != (512 if kind == "reduced" else production.aux_k)
        )
    ):
        raise ValueError("GPU settings disagree with the measured run fingerprint or profile")
    ignored = {
        "protocol",
        "warmup_updates",
        "sparse_updates",
        "milestones",
        "retained_snapshots",
        "checkpoint_every",
        "validation_every",
        "reserve_bytes",
        "project_ceiling_bytes",
    }
    if kind == "reduced":
        ignored |= {
            "pool",
            "pools_per_update",
            "components",
            "aux_k",
            "calibration_pools",
            "validation_pools",
        }
    invariant_settings = {k: v for k, v in production.resolved().items() if k not in ignored}
    import json

    if any(settings.get(k) != v for k, v in json.loads(json.dumps(invariant_settings)).items()):
        raise ValueError(
            "GPU qualification changes production precision, objectives or native shape"
        )
    if any(receipt.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Incompatible {kind} GPU run identity, topology or shape")
    if (
        receipt.get("native", {}).get("matrices_checked") != 168
        or receipt["native"].get("arithmetic_mismatches") != 0
        or not sha256_id(receipt.get("native_sha256"))
        or not positive(receipt.get("measured_median_anchors_per_second"))
    ):
        raise ValueError("Missing verified native arithmetic or GPU throughput")
    if not sha256_id(receipt.get("identity", {}).get("config_file_sha256")) or any(
        not sha256_id(receipt.get("identity", {}).get(key))
        for key in ("config_fingerprint", "dataset_manifest_sha256")
    ):
        raise ValueError("Missing actual GPU run configuration or dataset identity")
    runs = receipt.get("runs", [])
    if len(runs) != (2 if kind == "reduced" else 1):
        raise ValueError("GPU evidence lacks the required trajectories")
    if len({row.get("run_id") for row in runs}) != len(runs):
        raise ValueError("Duplicate GPU trajectory identity")
    if kind == "reduced" and (
        not sha256_id(receipt.get("trajectory_sha256"))
        or [r.get("resume_verified") for r in runs] != [False, True]
    ):
        raise ValueError("Missing continuous versus restarted trajectory verification")
    if kind == "full" and runs[0].get("resume_verified") is not True:
        raise ValueError("Full-capacity checkpoint reload is missing")
    if type(margin) not in (int, float) or not 0 < margin < 1:
        raise ValueError("A reviewed positive CUDA memory headroom fraction is required")
    for run in runs:
        if (
            not run.get("run_id")
            or not sha256_id(run.get("terminal_sha256"))
            or not sha256_id(run.get("run_manifest_sha256"))
            or run.get("validation_events") != 2
            or (kind == "full" and not sha256_id(run.get("snapshot_manifest_sha256")))
        ):
            raise ValueError("Missing terminal recovery, validation or analysis snapshot")
        owners = run.get("owners", {})
        if set(owners) != set(ORDER):
            raise ValueError("GPU receipt must contain exactly four measured owners")
        devices = set()
        for rank, name in enumerate(ORDER):
            row = owners[name]
            if (
                row.get("rank") != rank
                or "B200" not in row.get("device_name", "")
                or not row.get("device_uuid")
                or row["device_uuid"] in devices
                or row.get("merged_weight_sha256") != weights[name]
            ):
                raise ValueError(f"Invalid distinct B200 identity or owner weights: {name}")
            devices.add(row["device_uuid"])
            phases = row.get("phases", {})
            required = set(FULL_PHASES if kind == "full" else COMMON_PHASES)
            if production.unified:
                obsolete = {"internal_delta_gradient_probe", "delta_calibration"}
                required -= obsolete
                if obsolete & phases.keys():
                    raise ValueError("Unexpected Delta training phases for unified qualification")
            if not run["resume_verified"]:
                required.discard("stage_b_verify_and_load")
            if not required <= set(phases):
                raise ValueError(f"Missing measured GPU phases for {name}")
            overall = row.get("overall", {})
            for observation in [overall, *phases.values()]:
                if any(
                    not positive(observation.get(k))
                    for k in ("allocated_bytes", "reserved_bytes", "host_rss_kib")
                ):
                    raise ValueError(
                        f"Missing finite positive GPU and host high-water evidence for {name}"
                    )
                if (
                    not observation["allocated_bytes"]
                    <= observation["reserved_bytes"]
                    <= row.get("capacity_bytes", 0)
                ):
                    raise ValueError("Inconsistent CUDA capacity and peak measurements")
                if observation is not overall and (
                    not positive(observation.get("seconds"))
                    or any(
                        observation[k] > overall[k]
                        for k in ("allocated_bytes", "reserved_bytes", "host_rss_kib")
                    )
                ):
                    raise ValueError(
                        "Phase measurement exceeds overall high-water or has invalid timing"
                    )
            if overall["reserved_bytes"] > row["capacity_bytes"] * (1 - margin):
                raise ValueError(f"Insufficient reviewed CUDA headroom for {name}")
            if kind == "full":
                validate_auxk(
                    row.get("auxk", {}),
                    capacity=components,
                    aux_k=production.aux_k,
                    unified=production.unified,
                )


def profile_evidence(root, report, config, *, require_snapshot=False):
    from statistics import median

    from .metrics import active_attempts
    from .recovery import Recovery

    root = Path(root).resolve()
    run_id, attempts, lineage, _ = active_attempts(root)
    saved = report["latest_checkpoint_by_owner"]["base"]
    training = {
        row["update"]: row["attempt_id"] for row in report["training"] if row["stage"] == "B"
    }
    owners, speeds = {}, []
    for rank, owner in enumerate(ORDER):
        with (root / f"metrics-{rank}.jsonl").open("rb") as stream:
            rows = [r for r in scan_records(stream, stream.name) if r["attempt_id"] in lineage]
        live = {r["attempt_id"]: r for r in rows if r["event"] == "profiling_device"}
        ends = {r["attempt_id"]: r for r in rows if r["event"] == "profiling_high_water"}
        if set(live) != set(lineage) or set(ends) != set(lineage):
            raise ValueError(f"Incomplete GPU profiling attempts for {owner}")
        first = next(iter(live.values()))
        identity_fields = (
            "rank",
            "device_name",
            "device_uuid",
            "capacity_bytes",
            "merged_weight_sha256",
        )
        if any(any(row[k] != first[k] for k in identity_fields) for row in live.values()):
            raise ValueError("Qualification attempts moved owner/device or weights")
        phases = {}
        for row in rows:
            if row["event"] != "measured_phase":
                continue
            slot = phases.setdefault(row["phase"], {})
            for key in ("seconds", "allocated_bytes", "reserved_bytes", "host_rss_kib"):
                slot[key] = max(slot.get(key, 0), row[key])
        reloads = [r for r in rows if r["event"] == "profiling_reload"]
        for row in reloads:
            if (
                row["checkpoint"] != attempts[row["attempt_id"]]["resumed_from"]
                or row["checkpoint"]["stage"] != "B"
            ):
                raise ValueError("Stage B reload differs from the recorded predecessor")
        aux = [r["cases"] for r in rows if r["event"] == "qualification_auxk"]
        owners[owner] = {
            **{k: first[k] for k in identity_fields},
            "overall": {
                k: max(r[k] for r in ends.values())
                for k in ("allocated_bytes", "reserved_bytes", "host_rss_kib")
            },
            "phases": phases,
            "auxk": aux[-1] if len(aux) == 1 else {},
            "reload_count": len(reloads),
        }
        speeds.append(
            {
                r["update"]: r["anchors_per_second"]
                for r in rows
                if r["event"] == "update" and training.get(r["update"]) == r["attempt_id"]
            }
        )
    if any(set(rate) != set(training) for rate in speeds):
        raise ValueError("Incomplete per-owner sparse throughput")
    result = {
        "run_id": run_id,
        "run_manifest_sha256": digest(root / "run.json"),
        "terminal_sha256": saved["manifest_sha256"],
        "validation_events": len(report["validation"]),
        "resume_verified": all(row["reload_count"] for row in owners.values()),
        "owners": owners,
        "throughput": median(min(row[step] for row in speeds) for step in training),
    }
    if require_snapshot:
        import json

        identity = json.loads((root / "run.json").read_text())["identity"]
        recovery = Recovery(root, identity, stage="B", snapshot=True)
        candidates = list(recovery.manager.complete_checkpoints())
        if len(candidates) != 1:
            raise ValueError("Full-capacity qualification needs one complete profiled snapshot")
        receipt, _ = recovery.inspect(candidates[0])
        if receipt.get("snapshot_of") != saved["manifest_sha256"]:
            raise ValueError("Full-capacity snapshot has a different predecessor")
        result["snapshot_manifest_sha256"] = receipt["manifest_sha256"]
    return result
