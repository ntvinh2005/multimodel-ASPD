"""Calibrate Delta-ASPD on frozen validation pools with no optimizer updates."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch.nn.functional import linear

from aspd.multimodel.cli.train_aspd_v3_2b import (
    _broadcast_object,
    _capture_local,
    _init_distributed,
)
from aspd.multimodel.v3.delta_aspd import (
    DELTA_ENERGY_FLOOR,
    SITES,
    DeltaOperators,
    calibrated_coefficient,
    select_partition,
)
from aspd.multimodel.v3.experiment_c import digest
from aspd.multimodel.v3.experiment_c_admission import EvidenceRef
from aspd.multimodel.v3.experiment_c_training import manifest_mixed_stream
from aspd.multimodel.v3.experiment_d import (
    MODELS,
    ORDER,
    WEIGHTS,
    ExperimentD,
    require,
    verified_checkpoint,
)
from aspd.multimodel.v3.experiment_d_models import load_model, load_tokenizer
from aspd.multimodel.v3.model_owned import ModelOwnedMain2B
from aspd.multimodel.v3.model_owned_checkpoint import ModelOwnedCheckpoint
from aspd.multimodel.v3.production_stream import AlignedAnchorPool
from aspd.multimodel.v3.reconstruction import _safe_key

CALIBRATION_POOLS = 2
REFERENCE_ROWS = 16
RELATIVE_REFERENCE_TOLERANCE = 2e-4
ABSOLUTE_REFERENCE_TOLERANCE = 1e-7


@torch.no_grad()
def accumulate_scales_and_contributions(operators, capture, support, stats, contributions):
    valid = capture.valid_anchors
    for suffix, (key, site, _) in operators.records.items():
        x = operators.common_input(capture, key, ref_rank=0)[valid]
        weight = operators.weights[suffix]
        target = linear(x, weight)
        # Probe evenly spaced valid coordinates at each physical target.
        rows = torch.linspace(0, x.shape[0] - 1, REFERENCE_ROWS, device=x.device).long()
        reference = linear(x[rows].double(), weight.double())
        error = (target[rows].double() - reference).norm()
        reference_norm = reference.norm()
        tolerance = ABSOLUTE_REFERENCE_TOLERANCE + RELATIVE_REFERENCE_TOLERANCE * reference_norm
        result = stats[suffix]
        result["energy_sum"] += float(target.double().square().sum())
        result["reference_error_norm"] = max(result["reference_error_norm"], float(error))
        result["reference_norm"] = max(result["reference_norm"], float(reference_norm))
        result["maximum_reference_tolerance_ratio"] = max(
            result["maximum_reference_tolerance_ratio"], float(error / tolerance),
        )
        component = operators.owner.matrix_bank.components[_safe_key(key)]
        # Use native owner inputs for the partition stratification. Both ranks later add their
        # contribution masses by the original physical feature index.
        original = capture.matrix_inputs[key].flatten(0, 1)
        norm_u = component.U.detach().float().norm(dim=-1)
        current = support[site]
        for pos, feature in zip(current.position.split(4096), current.feature.split(4096), strict=True):
            reads = (original[pos].float() * component.V[feature].detach().float()).sum(-1).abs()
            contributions[site].scatter_add_(0, feature, (reads * norm_u[feature]).double())


def measure_gradients(operators, capture, support, code, energies, *, delta_support=None):
    baseline = operators.owner.internal_loss_terms(capture, support, dense_code=code)
    delta = {key: (site, coefficient) for key, site, _, coefficient in operators.terms_metadata(energies)}
    if delta_support is None:
        delta_support = support
    rows = {}
    for key, site, value, weight in baseline:
        suffix = key.split(".", 1)[1]
        component = operators.owner.matrix_bank.components[_safe_key(key)]
        params = (component.U, component.V)
        original = torch.autograd.grad(weight * value, params, allow_unused=True) if value.requires_grad else (None, None)
        estimate = (None, None)
        if key in delta:
            _, coefficient = delta[key]
            objective = operators.matrix_loss(suffix, capture, delta_support[site], code[site], energies[suffix])
            if objective.requires_grad:
                estimate = torch.autograd.grad(coefficient * objective, params)
        values = torch.zeros(4, dtype=torch.float64, device=capture.valid_anchors.device)
        values[3] = float(objective.detach()) if key in delta else 0
        for original_grad, delta_grad in zip(original, estimate, strict=True):
            if original_grad is not None:
                values[0] += original_grad.norm(dtype=torch.float64).square()
            if delta_grad is not None:
                values[1] += delta_grad.norm(dtype=torch.float64).square()
            if original_grad is not None and delta_grad is not None:
                values[2] += torch.dot(
                    original_grad.flatten().double(), delta_grad.flatten().double(),
                )
        rows[suffix] = {"bank": site, "internal_loss": float(value.detach()),
                        "internal_weight": weight, "moments": values.tolist()}
    peers = [None, None]
    dist.all_gather_object(peers, rows)
    return dict(zip(operators.owner.model_order, peers, strict=True))


def aggregate_gradients(rows):
    internal_sq = sum(row["moments"][0] for model in rows.values() for row in model.values())
    delta_sq = sum(row["moments"][1] for model in rows.values() for row in model.values())
    inner = sum(row["moments"][2] for model in rows.values() for row in model.values())
    coefficient = calibrated_coefficient(internal_sq, delta_sq)
    return {
        "internal_gradient_squared_norm": internal_sq,
        "delta_gradient_squared_norm": delta_sq,
        "gradient_inner_product": inner,
        "gradient_cosine": inner / (math.sqrt(internal_sq) * math.sqrt(delta_sq)),
        "lambda_delta": coefficient,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "static", "pilot-report", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    spec = ExperimentD(args.config)
    evidence = json.loads(args.static.read_bytes())
    sources_ref = EvidenceRef.model_validate(evidence["sources"])
    dataset_ref = EvidenceRef.model_validate(evidence["dataset"])
    alignment_ref = EvidenceRef.model_validate(evidence["alignment"])
    sources, dataset, alignment = sources_ref.load(), dataset_ref.load(), alignment_ref.load()
    pilot = json.loads(args.pilot_report.read_bytes())
    checkpoint, checkpoint_digest = verified_checkpoint(pilot, steps=1221, spec=spec, dataset_sha=dataset_ref.sha256)
    require(
        alignment["dataset_sha256"] == dataset_ref.sha256
        and pilot["alignment_manifest_sha256"] == alignment_ref.sha256
        and dataset["source_manifest"]["sha256"] == sources_ref.sha256
        and sources["revisions"] == {key: value[1] for key, value in MODELS.items()}
        and sources["weight_sha256"] == {key: list(WEIGHTS[key]) for key in ORDER},
        "Delta calibration sources do not match the starting checkpoint",
    )
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    rank, world, device = _init_distributed()
    require(world == 2 and "B200" in torch.cuda.get_device_name(device), "Delta calibration requires two B200 owners")

    local_key = ORDER[rank]
    snapshots = {key: Path(sources["directories"][key]) for key in ORDER}
    native = load_model(spec.registry[local_key], snapshots[local_key], device).forward_model
    tokenizer = load_tokenizer(snapshots[local_key])
    owner = ModelOwnedMain2B(spec.config, spec.registry, local_key, device=device, dtype=torch.float32)
    owner.eval()
    ModelOwnedCheckpoint(checkpoint.parent).load_model_only(
        path=checkpoint, model=owner, config_fingerprint=spec.fingerprint(),
        config_file_sha256=spec.fingerprint(), dataset_manifest_sha256=dataset_ref.sha256,
        expected_model_key=local_key,
    )
    operators = DeltaOperators(owner, native)
    stats = {key: {"energy_sum": 0.0, "reference_error_norm": 0.0, "reference_norm": 0.0,
                   "maximum_reference_tolerance_ratio": 0.0} for key in operators.records}
    firings = {site: torch.zeros(8192, dtype=torch.long, device=device) for site in SITES}
    contributions = {site: torch.zeros(8192, dtype=torch.float64, device=device) for site in SITES}
    pools, anchors = [], set()
    with TemporaryDirectory(prefix="aspd-delta-calibration-") as scratch:
        stream = None
        if rank == 0:
            stream = manifest_mixed_stream(
                spec, Path(scratch), EvidenceRef.model_validate(dataset["general_stream"]),
                EvidenceRef.model_validate(dataset["medical_stream"]),
                {key: load_tokenizer(snapshots[key]) for key in ORDER},
                {key: spec.registry[key].tokenizer_revision for key in ORDER},
                target_split="validation", alignment_order=ORDER, related_dataset_id="experiment-d-medical",
            )
        try:
            for _ in range(CALIBRATION_POOLS):
                payload = stream.next_pool().to_payload() if stream is not None else None
                pool = AlignedAnchorPool.from_payload(_broadcast_object(payload))
                pool.validate(expected_anchors=2048, sequence_length=512, model_order=ORDER)
                require(not anchors.intersection(pool.anchor_ids), "Repeated calibration anchors")
                anchors.update(pool.anchor_ids)
                capture = _capture_local(
                    pool, local_key=local_key, tokenizer=tokenizer,
                    loaded=SimpleNamespace(forward_model=native), registry=spec.registry,
                    device=device, early_exit=spec.runtime["early_exit_after_selected_layers"],
                )
                with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    _, codes, _, support = owner.encode(capture, update_statistics=False)
                code = {site: codes[site].values.detach() for site in SITES}
                for site in SITES:
                    firings[site].add_(torch.bincount(support[site].feature, minlength=8192))
                accumulate_scales_and_contributions(operators, capture, support, stats, contributions)
                pools.append({
                    "ordered_anchors_sha256": digest(list(pool.anchor_ids)),
                    "document_ids": list(pool.document_ids),
                    "domains": sorted({item["domain"] for item in pool.source_observations}),
                })
        finally:
            if stream is not None:
                stream.close()
    gc.collect()
    energies = {key: value["energy_sum"] / len(anchors) for key, value in stats.items()}
    for value in contributions.values():
        dist.all_reduce(value, op=dist.ReduceOp.SUM)
    calibration_vectors = {site: {"firings": firings[site].tolist(),
                                  "contribution_mass": contributions[site].tolist()} for site in SITES}
    partition = {site: select_partition(value["firings"], value["contribution_mass"])
                 for site, value in calibration_vectors.items()}
    gradients = measure_gradients(operators, capture, support, code, energies)
    calibration = aggregate_gradients(gradients)
    require({domain for row in pools for domain in row["domains"]} == {"general", "related"},
            "Delta calibration needs both data domains")
    memory = [None, None]
    dist.all_gather_object(memory, {
        "model": local_key, "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
        "capacity_bytes": torch.cuda.get_device_properties(device).total_memory,
    })
    passed = all(row["maximum_reference_tolerance_ratio"] <= 1 for row in stats.values())
    if rank == 0:
        result = {
            "status": "PASS" if passed else "FAIL",
            "scope": "delta_aspd_frozen_calibration", "split": "validation",
            "checkpoint_manifest_sha256": checkpoint_digest, "config_fingerprint": spec.fingerprint(),
            "dataset_sha256": dataset_ref.sha256, "alignment_sha256": alignment_ref.sha256,
            "sources_sha256": sources_ref.sha256, "reference_owner": "gemma",
            "accepted_anchors": len(anchors), "pools": pools,
            "frozen_energy_floor": DELTA_ENERGY_FLOOR, "energies": energies,
            "scale_reference_fp64": stats, "calibration_vectors": calibration_vectors,
            "delta_indices": partition, "gradients_last_calibration_pool": gradients,
            "gradient_calibration": calibration, "gpu_memory": memory,
        }
        with args.output.open("x") as handle:
            json.dump(result, handle, sort_keys=True, indent=2, allow_nan=False)
            handle.write("\n")
    dist.barrier()
    dist.destroy_process_group()
    if not passed:
        raise SystemExit("Delta-ASPD FP32 reference did not qualify")


if __name__ == "__main__":
    main()
