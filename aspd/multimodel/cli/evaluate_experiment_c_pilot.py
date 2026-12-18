"""Read-only aligned validation of Experiment C checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import math
import time
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
import torch.distributed as dist
import yaml

from aspd.multimodel.cli.experiment_c_olmo_milsub import read, write
from aspd.multimodel.cli.experiment_c_prepare_500 import verify_checkpoint
from aspd.multimodel.cli.train_aspd_v3_2b import (
    _broadcast_object,
    _capture_local,
    _init_distributed,
    _model_owned_backward,
)
from aspd.multimodel.v3.experiment_c import (
    BOUNDED_TRAINING_STEPS,
    MILESTONES,
    ORDER,
    ExperimentC,
    digest,
    sha256,
)
from aspd.multimodel.v3.experiment_c_admission import (
    EARLY_AUXK_PROBE_DEAD_FEATURES,
    EvidenceRef,
    auxk_memory_improved,
    validate_preflight_report,
)
from aspd.multimodel.v3.experiment_c_training import manifest_mixed_stream
from aspd.multimodel.v3.gating import ORIGINAL_ASPD_N_POOLS_TO_DEAD
from aspd.multimodel.v3.model_owned import ModelOwnedMain2B
from aspd.multimodel.v3.model_owned_checkpoint import ModelOwnedCheckpoint
from aspd.multimodel.v3.olmo2 import (
    load_frozen_olmo,
    load_olmo_tokenizer,
    normalize_config,
    olmo_layout,
)
from aspd.multimodel.v3.production_stream import AlignedAnchorPool

VALIDATION_POOLS = 4
GATE_READOUTS = (
    "active_features_in_pool",
    "effective_dictionary_size_in_pool",
    "positive_scores_per_anchor",
    "positive_firings_per_anchor",
    "top_1_percent_firing_share_in_pool",
    "top_10_percent_firing_share_in_pool",
    "recently_dead_features",
)


@torch.no_grad()
def measure_pool(owner, capture, *, gate_diagnostics=False, parameter_diff_context=None):
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        scores, sparse, continuous, binary = owner.encode(
            capture, collect_diagnostics=gate_diagnostics, update_statistics=False
        )
        activation = {
            name: float(fvu)
            for name, fvu, _, _ in owner.activation_loss_terms(
                capture, scores, sparse, continuous, auxk_may_be_active=False
            )
        }
        internal, banks = {}, {}
        for name, site, fvu, _ in owner.internal_loss_terms(capture, binary):
            internal[name] = float(fvu)
            banks[name] = site
    readout = {
        "model": owner.local_model_key,
        "activation_fvu": activation,
        "internal_fvu": internal,
        "score_dtype": {site: str(value.dtype) for site, value in scores.items()},
        "shared_support_sha256": {
            site: hashlib.sha256((result.values > 0).cpu().numpy().tobytes()).hexdigest()
            for site, result in sparse.items()
        },
    }
    if gate_diagnostics:
        readout["gate_diagnostics"] = {
            site: {key: values[key] for key in GATE_READOUTS}
            for site, values in owner.latest_gate_diagnostics.items()
        }
    if parameter_diff_context is not None:
        from aspd.multimodel.v3.experiment_d_diff import measure_parameter_difference

        readout["internal_banks"] = banks
        native, domains = parameter_diff_context
        readout["parameter_difference"] = measure_parameter_difference(
            owner, native, capture, {site: value.values > 0 for site, value in sparse.items()}, domains,
        )
        readout["domain_gate_support"] = {}
        for domain in sorted(set(domains)):
            positions = [i for i, value in enumerate(domains) if value == domain]
            readout["domain_gate_support"][domain] = {
                "anchors": len(positions),
                "gate_counts_by_bank": {
                    site: (value.values[capture.valid_anchors][positions] > 0).sum(0).tolist()
                    for site, value in sparse.items()
                },
            }
    return readout


def select_evaluation_checkpoint(report, *, auxk_canary=False, health_pause=False, early=False):
    if early:
        validate_preflight_report(report)
        step = report["optimizer_steps"]
        return verify_checkpoint(report, step), step
    if health_pause:
        step = report["optimizer_steps"]
        review = report.get("pending_review")
        if (
            auxk_canary
            or report["status"] != "PAUSED_HEALTH_REVIEW"
            or not BOUNDED_TRAINING_STEPS < step < MILESTONES[0]
            or not isinstance(review, dict)
            or review.get("reasons") != ["HEALTH"]
            or review.get("accepted_exposures") != step * 8192
        ):
            raise PermissionError("health diagnostics require a checkpoint from the paused 10M run")
        checkpoint = verify_checkpoint(report, step, expected_status="PAUSED_HEALTH_REVIEW")
        if report.get("recovery_checkpoint", {}).get("manifest_sha256") != sha256(
            checkpoint / "manifest.json"
        ):
            raise PermissionError("paused checkpoint does not match the health review receipt")
        return checkpoint, step
    step = BOUNDED_TRAINING_STEPS if auxk_canary else MILESTONES[0]
    return verify_checkpoint(report, step), step


def measure_auxk_backends(owner, capture, config, device, *, isolated_memory_probe=None):
    """Compare both executions on the same full native input, with no optimizer."""
    reference_gradients = {}
    rows = {}
    gradients = {}
    for backend in ("indexed", "dense_fp32"):
        owner.dense_auxk = backend == "dense_fp32"
        owner.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
        begin = time.perf_counter()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            losses = _model_owned_backward(
                owner,
                capture,
                config,
                pool_scale=1 / 4,
                activation_backward_chunk=1,
                matrix_backward_chunk=1,
                auxk_may_be_active=True,
                verify_shared_support=True,
                update_gate_statistics=False,
            )
        torch.cuda.synchronize(device)
        rows[backend] = {
            "full_pool_forward_backward_seconds": time.perf_counter() - begin,
            "peak_allocated_bytes_without_adam": torch.cuda.max_memory_allocated(device),
            "losses": losses,
        }
        for name, parameter in owner.named_parameters():
            # Internal factors see the same detached binary support and backend in both arms.
            if name.startswith("matrix_bank.") or parameter.grad is None:
                continue
            if backend == "indexed":
                reference_gradients[name] = parameter.grad.detach().cpu()
                continue
            reference = reference_gradients.pop(name).to(device)
            gradients[name] = float(
                (parameter.grad.detach() - reference).norm() / reference.norm().clamp_min(1e-12)
            )
    owner.zero_grad(set_to_none=True)
    if isolated_memory_probe is not None:
        for backend, measurements in rows.items():
            measurements["auxk_peak_extra_bytes_by_bank"] = isolated_memory_probe(
                owner, capture, device, dense=backend == "dense_fp32",
            )
    comparison = {
        name: abs(value - rows["dense_fp32"]["losses"][name]) / max(abs(value), 1e-12)
        for name, value in rows["indexed"]["losses"].items()
    }
    nonzero_auxk = all(
        any(
            name.startswith(f"loss/auxk/{site}/") and value > 0
            for name, value in rows["indexed"]["losses"].items()
        )
        for site in ("pre", "mid")
    )
    passes = (
        not reference_gradients
        and bool(gradients)
        and nonzero_auxk
        and all(math.isfinite(value) and value <= 1e-5 for value in comparison.values())
        and all(
            math.isfinite(value)
            and value <= (1e-5 if name.startswith("activation_banks.") else 5e-3)
            for name, value in gradients.items()
        )
        and auxk_memory_improved(rows, isolated=isolated_memory_probe is not None)
    )
    return {
        "model": owner.local_model_key,
        "passes": passes,
        "dead_features": {site: int(owner.gates[site].dead_features.sum()) for site in ("pre", "mid")},
        "backends": rows,
        "loss_relative_errors": comparison,
        "parameter_gradient_relative_errors": gradients,
    }


def measure_early_auxk(owner, capture, config, device, *, isolated_memory_probe=None):
    """Stress AuxK on real activations without changing the checkpoint or the gate support."""
    counters = {site: gate.n_pools_not_active.clone() for site, gate in owner.gates.items()}
    try:
        for gate in owner.gates.values():
            probe = gate.feature_fire_counts.argsort(stable=True)[:EARLY_AUXK_PROBE_DEAD_FEATURES]
            gate.n_pools_not_active.zero_()
            gate.n_pools_not_active[probe] = ORIGINAL_ASPD_N_POOLS_TO_DEAD
        return measure_auxk_backends(
            owner, capture, config, device, isolated_memory_probe=isolated_memory_probe,
        )
    finally:
        for site, counter in counters.items():
            owner.gates[site].n_pools_not_active.copy_(counter)



def qualify_experiment_d(observations, monitoring):
    coverage = len(observations) >= VALIDATION_POOLS and all(
        set(row["domains"]) == {"general", "related"} for row in observations
    )
    checks = {}
    for site in ("pre", "mid"):
        per_pool = [row["models"][0]["gate_diagnostics"][site] for row in observations]
        values = {
            "median_effective_dictionary_size": median(v["effective_dictionary_size_in_pool"] for v in per_pool),
            "max_top_1pct_share": max(v["top_1_percent_firing_share_in_pool"] for v in per_pool),
            "max_top_10pct_share": max(v["top_10_percent_firing_share_in_pool"] for v in per_pool),
            "minimum_positive_firings_per_anchor": min(v["positive_firings_per_anchor"] for v in per_pool),
        }
        models = [result for row in observations for result in row["models"]]
        fvu = {
            "activation_fvu": [value for model in models for name, value in model["activation_fvu"].items()
                               if name.startswith(f"{site}/")],
            "internal_fvu": [value for model in models for name, value in model["internal_fvu"].items()
                             if model["internal_banks"][name] == site],
        }
        values["fvu_mean_by_objective"] = {
            key: sum(metrics) / len(metrics) if metrics else None for key, metrics in fvu.items()
        }
        values["passes"] = (
            values["median_effective_dictionary_size"] >= monitoring["minimum_effective_dictionary_size"]
            and values["max_top_1pct_share"] <= monitoring["maximum_top_1_percent_share"]
            and values["max_top_10pct_share"] <= monitoring["maximum_top_10_percent_share"]
            and values["minimum_positive_firings_per_anchor"] == 32
            and all(metrics and all(math.isfinite(x) for x in metrics)
                    and sum(metrics) / len(metrics) <= 0.85 for metrics in fvu.values())
        )
        checks[site] = values
    return {"passes_domains": coverage, "banks": checks,
            "passed": coverage and all(bank["passes"] for bank in checks.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("config", "static", "training-report", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--auxk-backend-canary", action="store_true")
    mode.add_argument("--health-pause-review", action="store_true")
    mode.add_argument("--early-auxk-canary", action="store_true")
    args = parser.parse_args()
    auxk_canary = args.auxk_backend_canary or args.early_auxk_canary
    from aspd.multimodel.v3.experiment_d import FAMILY, ExperimentD
    from aspd.multimodel.v3.experiment_d import ORDER as D_ORDER
    from aspd.multimodel.v3.experiment_d_models import load_model, load_tokenizer

    experiment_d = yaml.safe_load(args.config.read_text()).get("experiment_family") == FAMILY
    spec = ExperimentD(args.config) if experiment_d else ExperimentC.load(args.config)
    order = D_ORDER if experiment_d else ORDER
    evidence = read(args.static)
    dataset_ref = EvidenceRef.model_validate(evidence["dataset"])
    alignment_ref = EvidenceRef.model_validate(evidence["alignment"])
    dataset, alignment = dataset_ref.load(), alignment_ref.load()
    source_key = "sources" if experiment_d else "source_verification"
    source = EvidenceRef.model_validate(evidence[source_key]).load()
    models = spec.config.models if experiment_d else spec.models
    report = read(args.training_report)
    related_order = dataset.get("related_order_pilot")
    checkpoint, step = select_evaluation_checkpoint(
        report, auxk_canary=auxk_canary, health_pause=args.health_pause_review,
        early=args.early_auxk_canary,
    )
    if (
        alignment["dataset_sha256"] != dataset_ref.sha256
        or report["dataset_manifest_sha256"] != dataset_ref.sha256
        or report["alignment_manifest_sha256"] != alignment_ref.sha256
        or report["config_fingerprint"] != spec.fingerprint()
        or report["model_revisions"] != {item.key: item.revision for item in models}
        or report["mode"] != ("preflight" if args.early_auxk_canary else "pilot")
        or (args.early_auxk_canary and related_order is None and not experiment_d)
    ):
        raise PermissionError("held-out evaluation checkpoint or corpus provenance changed")

    rank, world, device = _init_distributed()
    if (
        world != 2
        or torch.cuda.device_count() != 2
        or "B200" not in torch.cuda.get_device_name(device)
    ):
        raise PermissionError("pilot validation needs the approved dual-B200 allocation")
    local_key = order[rank]
    if experiment_d:
        snapshots = {key: Path(source["directories"][key]) for key in order}
        registry = spec.registry
        native = load_model(registry[local_key], snapshots[local_key], device).forward_model
        get_tokenizer = load_tokenizer
        config = spec.config
    else:
        snapshots = {key: Path(source["snapshots"]) / key for key in order}
        native_configs = {key: normalize_config(read(snapshots[key] / "config.json")) for key in order}
        registry = {
            item.key: olmo_layout(
                item.key, item.model_id, item.revision, native_configs[item.key], spec.selected_layers
            )
            for item in spec.models
        }
        spec.models[rank].verify_payload(snapshots[local_key])
        native = load_frozen_olmo(
            snapshots[local_key], registry[local_key], native_configs[local_key], device=str(device)
        )
        get_tokenizer = load_olmo_tokenizer
        config = SimpleNamespace(
            architecture=SimpleNamespace(**spec.architecture),
            objective=spec.objective,
            fingerprint=spec.fingerprint,
        )
    tokenizer = get_tokenizer(snapshots[local_key])
    owner = ModelOwnedMain2B(config, registry, local_key, device=device, dtype=torch.float32)
    owner.requires_grad_(auxk_canary).eval()
    if auxk_canary:
        torch.use_deterministic_algorithms(True)
    ModelOwnedCheckpoint(checkpoint.parent).load_model_only(
        path=checkpoint,
        model=owner,
        config_fingerprint=spec.fingerprint(),
        config_file_sha256=spec.fingerprint(),
        dataset_manifest_sha256=dataset_ref.sha256,
        expected_model_key=local_key,
    )

    observations, all_anchors = [], set()
    with TemporaryDirectory(prefix="aspd-c-pilot-validation-") as scratch:
        stream = None
        if rank == 0:
            tokens = {
                key: tokenizer if key == local_key else get_tokenizer(snapshots[key])
                for key in order
            }
            stream = manifest_mixed_stream(
                spec,
                Path(scratch),
                EvidenceRef.model_validate(dataset["general_stream"]),
                EvidenceRef.model_validate(dataset["medical_stream" if experiment_d else "related_stream"]),
                tokens,
                {key: registry[key].tokenizer_revision for key in order},
                target_split="validation", alignment_order=order,
                related_dataset_id="experiment-d-medical" if experiment_d else "experiment-c-related",
            )
        try:
            for _ in range(1 if auxk_canary else VALIDATION_POOLS):
                payload = stream.next_pool().to_payload() if stream is not None else None
                pool = AlignedAnchorPool.from_payload(_broadcast_object(payload))
                pool.validate(
                    expected_anchors=config.architecture.pool_tokens,
                    sequence_length=spec.data["sequence_length"],
                    model_order=order,
                )
                if all_anchors.intersection(pool.anchor_ids):
                    raise PermissionError("held-out validation pools repeat accepted anchors")
                all_anchors.update(pool.anchor_ids)
                capture = _capture_local(
                    pool,
                    local_key=local_key,
                    tokenizer=tokenizer,
                    loaded=SimpleNamespace(forward_model=native),
                    registry=registry,
                    device=device,
                    early_exit=spec.runtime["early_exit_after_selected_layers"],
                )
                per_model = [None] * world
                if auxk_canary:
                    measure = measure_early_auxk if args.early_auxk_canary else measure_auxk_backends
                    local = measure(owner, capture, config, device)
                else:
                    domains = [pool.source_observations[ix]["domain"]
                               for ix in pool.models[local_key].anchor_document_indices]
                    local = measure_pool(
                        owner, capture,
                        gate_diagnostics=args.health_pause_review or related_order is not None or experiment_d,
                        parameter_diff_context=(native, domains) if experiment_d else None,
                    )
                dist.all_gather_object(per_model, local)
                if [item["model"] for item in per_model] != list(order) or (
                    not auxk_canary
                    and per_model[0]["shared_support_sha256"] != per_model[1]["shared_support_sha256"]
                ):
                    raise RuntimeError("held-out gate support differs across the two owners")
                observations.append(
                    {
                        "ordered_anchors_sha256": digest(list(pool.anchor_ids)),
                        "document_ids": list(pool.document_ids),
                        "models": per_model,
                        **({"domains": sorted({item["domain"] for item in pool.source_observations})}
                           if experiment_d else {}),
                    }
                )
        finally:
            if stream is not None:
                stream.close()
    passed = not auxk_canary or all(
        model["passes"] for observation in observations for model in observation["models"]
    )
    qualification = None
    if experiment_d and not auxk_canary:
        qualification = qualify_experiment_d(observations, spec.monitoring)
        passed = qualification["passed"]
    scope = "validation_reconstruction_at_10m"
    if args.auxk_backend_canary:
        scope = "native_pool_auxk_fp32_parity_without_adam"
    elif args.early_auxk_canary:
        scope = "preflight_native_pool_auxk_fp32_parity_with_probe_dead_mask"
    elif args.health_pause_review:
        scope = "validation_gate_diagnostics_after_health_pause"
    if rank == 0:
        write(
            args.output,
            {
                "status": "PASS" if passed else "FAIL",
                "scope": scope,
                "split": "validation",
                "optimizer_steps": step,
                "checkpoint_manifest_sha256": sha256(checkpoint / "manifest.json"),
                "dataset_manifest_sha256": dataset_ref.sha256,
                "alignment_manifest_sha256": alignment_ref.sha256,
                "unique_validation_anchors": len(all_anchors),
                **({"related_order_arm": related_order["arm"]} if related_order else {}),
                "pools": observations,
                **({"pilot_qualification": qualification} if qualification is not None else {}),
            },
        )
    dist.barrier()
    dist.destroy_process_group()
    if not passed:
        raise SystemExit(f"Checkpoint evaluation did not qualify. See {args.output}")


if __name__ == "__main__":
    main()
