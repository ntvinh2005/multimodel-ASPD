"""Measure Experiment E's frozen delta scales or initial encoder geometry on two B200s."""

from __future__ import annotations

import argparse
import json
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
import torch.distributed as dist
import transformers
import yaml
from safetensors import safe_open
from transformers import AutoTokenizer

from aspd.multimodel.cli.delta_aspd_preflight import (
    accumulate_scales_and_contributions,
    aggregate_gradients,
    measure_gradients,
)
from aspd.multimodel.cli.gemma4_em_preflight import load_experiment_assets, load_native, sha256
from aspd.multimodel.cli.train_aspd_v3_2b import (
    _broadcast_object,
    _capture_local,
    _init_distributed,
)
from aspd.multimodel.v3.data import write_json_immutable
from aspd.multimodel.v3.delta_aspd import (
    DELTA_ENERGY_FLOOR,
    SITES,
    DeltaOperators,
    Partition,
    restrict_support,
    select_partition,
)
from aspd.multimodel.v3.experiment_c import digest
from aspd.multimodel.v3.experiment_c_admission import EvidenceRef
from aspd.multimodel.v3.experiment_c_training import manifest_mixed_stream
from aspd.multimodel.v3.experiment_e_gemma4 import ExperimentE
from aspd.multimodel.v3.gemma4_em import (
    MODEL_ORDER,
    adapter_scale,
    kv_sources,
    merge_text_lora,
    validate_live_layout,
)
from aspd.multimodel.v3.model_owned import ModelOwnedMain2B
from aspd.multimodel.v3.production_stream import AlignedAnchorPool
from aspd.multimodel.v3.reconstruction import _safe_key
from aspd.multimodel.v3.source_representation import diversity


def initial_geometry(owner, capture, document_rows, indices):
    """Read the actual encoder stages on the same deterministically sampled anchors."""
    rows = {site: {} for site in SITES}
    with ExitStack() as hooks:
        for site in SITES:
            native = torch.cat([x[0, indices].cpu() for x in capture.activations[site]], dim=-1)
            rows[site]["residual"] = native
            for name, module in (
                ("packer", owner.local_encoders[site].packer),
                ("local", owner.local_encoders[site]),
                ("shared", owner.shared_encoders[site].cross),
                ("raw_logits", owner.shared_encoders[site].readout.output),
            ):
                def capture_stage(_module, _args, output, *, bank=site, stage=name):
                    x = output[0, indices]
                    if stage == "shared":
                        x = x.mean(dim=1)
                    rows[bank][stage] = x.reshape(len(indices), -1).float().cpu()

                hooks.callback(module.register_forward_hook(capture_stage).remove)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            scores, codes, continuous, _ = owner.encode(capture, update_statistics=False, collect_diagnostics=True)
            activation = {
                name: float(loss) for name, loss, _, _ in owner.activation_loss_terms(
                    capture, scores, codes, continuous, auxk_may_be_active=False,
                )
            }
    geometry = {}
    for site, stages in rows.items():
        geometry[site] = {}
        for stage, x in stages.items():
            measured = diversity(x, document_rows, reference=True)
            geometry[site][stage] = {
                k: measured[k] for k in ("effective_rank", "common_mean_energy", "cross_document_cosine")
            }
    return {"owner": owner.local_model_key, "geometry": geometry, "activation_fvu": activation}



@torch.no_grad()
def packer_centers(capture, fit_mask):
    return {
        site: torch.cat([
            layer[fit_mask].mean(dim=0, dtype=torch.float64).float()
            for layer in capture.activations[site]
        ])
        for site in SITES
    }


@torch.no_grad()
def qualify_centered_packer(owner, capture, centers):
    """Require bitwise full-pool parity at initialization in both precisions."""
    # Native captures remain BF16 for the actual execution. The FP32 reference
    # disables autocast, so its encoder inputs must match the FP32 master weights.
    reference = replace(capture, activations={
        site: [layer.float() for layer in capture.activations[site]] for site in SITES
    })
    device_type = capture.valid_anchors.device.type
    runs = {}
    for name, bf16 in (("fp32", False), ("bf16", True)):
        batch = capture if bf16 else reference
        with torch.autocast(device_type, dtype=torch.bfloat16, enabled=bf16):
            _, before, _, _ = owner.encode(batch, update_statistics=False)
            logits_before = dict(owner.latest_projection_logits)
            try:
                for site in SITES:
                    owner.local_encoders[site].packer.recenter_input_(centers[site])
                _, after, _, _ = owner.encode(batch, update_statistics=False)
                runs[name] = {
                    site: {
                        "raw_logits_equal": torch.equal(logits_before[site], owner.latest_projection_logits[site]),
                        "support_flips": int(((before[site].values > 0) != (after[site].values > 0)).sum()),
                        "sparse_values_equal": torch.equal(before[site].values, after[site].values),
                    }
                    for site in SITES
                }
            finally:
                for site in SITES:
                    packer = owner.local_encoders[site].packer
                    packer.input_center = None
                    packer.input_center_reference = None
    return {
        "owner": owner.local_model_key,
        "centers": {site: centers[site].tolist() for site in SITES},
        "parity": runs,
        "passes": all(
            row["raw_logits_equal"] and row["support_flips"] == 0 and row["sparse_values_equal"]
            for result in runs.values() for row in result.values()
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "assets", "population", "native-receipt", "window-receipt", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--initial-geometry", type=Path, metavar="FROZEN_CALIBRATION")
    parser.add_argument("--centered-packer-canary", action="store_true")
    args = parser.parse_args()
    if args.centered_packer_canary and args.initial_geometry is None:
        parser.error("Centered-packer canary requires a frozen calibration receipt")
    config = yaml.safe_load(args.config.read_bytes())
    native_receipt = json.loads(args.native_receipt.read_bytes())
    window_receipt = json.loads(args.window_receipt.read_bytes())
    if (
        native_receipt["status"] != "PASS" or window_receipt["status"] != "WINDOW_SUPPORTED"
        or window_receipt["native_receipt_sha256"] != sha256(args.native_receipt)
        or sha256(args.config) != native_receipt["config_sha256"]
        or transformers.__version__ != config["runtime"]["transformers"]
    ):
        raise ValueError("Calibration requires compatible native and layer-window evidence")
    population = json.loads(args.population.read_bytes())
    if population["scope"] != "experiment_e_calibration" or population["split"] != "validation":
        raise ValueError("Calibration requires its separate validation documents")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    rank, world, device = _init_distributed()
    if world != len(MODEL_ORDER) or "B200" not in torch.cuda.get_device_name(device):
        raise ValueError("Calibration requires two model-owned B200 ranks")
    role = MODEL_ORDER[rank]
    raw, adapter, inventory, adapter_path = load_experiment_assets(args.assets, config)
    spec = ExperimentE(args.config, raw)
    native = load_native(args.assets, config, raw, inventory, str(device))
    if role == "target":
        with safe_open(adapter_path, framework="pt", device=str(device)) as weights:
            pairs = {
                path: (weights.get_tensor(names["A"]).float(), weights.get_tensor(names["B"]).float())
                for path, names in inventory.active.items()
            }
        merge_text_lora(native, pairs, adapter_scale(adapter)[1])
        del pairs
    validate_live_layout(native, spec.registry[role], kv_sources(raw["text_config"]))
    tokenizers = {
        key: AutoTokenizer.from_pretrained(args.assets / folder, local_files_only=True)
        for key, folder in (("reference", "base"), ("target", "adapter"))
    }
    torch.manual_seed(spec.config.optimization.seed)
    owner = ModelOwnedMain2B(
        spec.config, spec.registry, role, device=device, dtype=torch.float32, dense_auxk=True,
    )
    owner.synchronize_shared_state_()
    owner.train()
    frozen = None
    if args.initial_geometry is not None:
        frozen = json.loads(args.initial_geometry.read_bytes())
        if (
            frozen["status"] != "PASS" or frozen["config_fingerprint"] != spec.config.fingerprint()
            or frozen["population_sha256"] != sha256(args.population)
        ):
            raise ValueError("Initial geometry needs the verified calibration population")
    operators = None if frozen is not None else DeltaOperators(owner, native, model_order=MODEL_ORDER)
    stats = {
        key: {"energy_sum": 0.0, "reference_error_norm": 0.0, "reference_norm": 0.0,
              "maximum_reference_tolerance_ratio": 0.0}
        for key in (() if operators is None else operators.records)
    }
    firings = {site: torch.zeros(8192, dtype=torch.long, device=device) for site in SITES}
    contributions = {site: torch.zeros(8192, dtype=torch.float64, device=device) for site in SITES}
    anchors, pools, global_diagnostics = set(), [], []
    centers = None
    calibration_documents = set()
    with TemporaryDirectory(prefix="aspd-e-calibration-") as directory:
        stream = None
        if rank == 0:
            stream = manifest_mixed_stream(
                spec, Path(directory), EvidenceRef.model_validate(population["general"]),
                EvidenceRef.model_validate(population["benign_coding"]), tokenizers,
                {key: spec.registry[key].tokenizer_revision for key in MODEL_ORDER},
                target_split="validation", alignment_order=MODEL_ORDER,
                related_dataset_id="experiment-e-benign-coding",
            )
        try:
            for pool_index in range(2):
                payload = stream.next_pool().to_payload() if stream is not None else None
                pool = AlignedAnchorPool.from_payload(_broadcast_object(payload))
                pool.validate(expected_anchors=2048, sequence_length=512, model_order=MODEL_ORDER)
                if anchors.intersection(pool.anchor_ids):
                    raise ValueError("Repeated Gemma 4 calibration anchors")
                anchors.update(pool.anchor_ids)
                capture = _capture_local(
                    pool, local_key=role, tokenizer=tokenizers[role],
                    loaded=SimpleNamespace(forward_model=native), registry=spec.registry,
                    device=device, early_exit=True,
                )
                if frozen is not None:
                    order_sha = digest(list(pool.anchor_ids))
                    if order_sha != frozen["pools"][pool_index]["ordered_anchors_sha256"]:
                        raise ValueError("Initial geometry changed the frozen pool order")
                    if args.centered_packer_canary:
                        pool_documents = set(pool.document_ids)
                        if pool_index == 0:
                            parity_documents = set(frozen["pools"][1]["documents"])
                            positions = pool.models[role].anchor_document_indices
                            fit_ids = [i for i, doc in enumerate(positions) if pool.document_ids[doc] not in parity_documents]
                            if not fit_ids:
                                raise ValueError("No calibration anchors remain after excluding parity documents")
                            mask = torch.zeros_like(capture.valid_anchors)
                            mask[0, fit_ids] = True
                            centers = packer_centers(capture, mask)
                            calibration_documents = {pool.document_ids[positions[i]] for i in fit_ids}
                            pools.append({
                                "ordered_anchors_sha256": order_sha,
                                "fit_anchor_sha256": digest([pool.anchor_ids[i] for i in fit_ids]),
                                "fit_anchors": len(fit_ids), "documents": sorted(calibration_documents),
                            })
                        else:
                            if calibration_documents & pool_documents:
                                raise ValueError("The fit and parity pools must be document-disjoint")
                            peers = [None] * world
                            dist.all_gather_object(peers, qualify_centered_packer(owner, capture, centers))
                            pools.append({
                                "ordered_anchors_sha256": order_sha, "documents": list(pool.document_ids),
                                "models": peers, "evaluated_anchors": pool.anchor_count,
                            })
                        continue
                    indices = torch.linspace(0, pool.anchor_count - 1, 64).long()
                    documents = torch.tensor(pool.models[role].anchor_document_indices)[indices]
                    peers = [None] * world
                    dist.all_gather_object(peers, initial_geometry(owner, capture, documents, indices.to(device)))
                    pools.append({"ordered_anchors_sha256": order_sha, "probed_anchors": len(indices), "models": peers})
                    continue
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    _, _, _, support = owner.encode(capture, update_statistics=False, collect_diagnostics=True)
                global_diagnostics.append(owner.latest_gate_diagnostics)
                for site in SITES:
                    firings[site].add_(torch.bincount(support[site].feature, minlength=8192))
                accumulate_scales_and_contributions(operators, capture, support, stats, contributions)
                pools.append({
                    "ordered_anchors_sha256": digest(list(pool.anchor_ids)),
                    "documents": list(pool.document_ids),
                    "domains": sorted({item["domain"] for item in pool.source_observations}),
                })
        finally:
            if stream is not None:
                stream.close()

    if args.centered_packer_canary:
        passed = all(row["passes"] for row in pools[1]["models"])
        if rank == 0:
            write_json_immutable(args.output, {
                "status": "PASS" if passed else "FAIL",
                "scope": "gemma4_centered_packer_initialization_parity",
                "optimizer_updates": 0, "seed": spec.config.optimization.seed,
                "population_sha256": sha256(args.population), "calibration_sha256": sha256(args.initial_geometry),
                "config_fingerprint": spec.config.fingerprint(), "pools": pools,
            })
        dist.barrier()
        dist.destroy_process_group()
        if not passed:
            raise SystemExit("Centered packer failed the full-pool gate parity check")
        return

    if frozen is not None:
        if rank == 0:
            write_json_immutable(args.output, {
                "status": "PASS", "scope": "gemma4_frozen_initial_encoder_geometry", "optimizer_updates": 0,
                "population_sha256": sha256(args.population), "calibration_sha256": sha256(args.initial_geometry),
                "config_fingerprint": spec.config.fingerprint(), "pools": pools,
            })
        dist.destroy_process_group()
        return

    energies = {key: info["energy_sum"] / len(anchors) for key, info in stats.items()}
    for masses in contributions.values():
        dist.all_reduce(masses)
    indices = {
        site: select_partition(firings[site].tolist(), contributions[site].tolist()) for site in SITES
    }
    partitions = {site: Partition.from_indices(indices[site], 8192, device) for site in SITES}
    for site, partition in partitions.items():
        owner.gates[site].install_partition(partition, dual=True)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        scores, codes, continuous, support = owner.encode(capture, update_statistics=False, collect_diagnostics=True)
        activation_fvu = {
            name: float(value) for name, value, _, _ in owner.activation_loss_terms(
                capture, scores, codes, continuous, auxk_may_be_active=False,
            )
        }
        internal_fvu = {
            name: float(value) for name, _, value, _ in owner.internal_loss_terms(
                capture, support, {site: codes[site].values for site in SITES},
            )
        }
    support_signature = digest({
        site: (value.position.tolist(), value.feature.tolist()) for site, value in support.items()
    })
    peers = [None] * world
    dist.all_gather_object(peers, support_signature)
    if len(set(peers)) != 1:
        raise RuntimeError("Shared Dual-K binary support disagrees across owners")
    codes = {site: codes[site].values.detach() for site in SITES}
    restricted = {site: restrict_support(support[site], partitions[site].is_delta) for site in SITES}
    fp64_prediction = {}
    with torch.no_grad():
        for site in SITES:
            suffix, (key, _, _) = next(row for row in operators.records.items() if row[1][1] == site)
            x_all = operators.common_input(capture, key, ref_rank=0)
            observed = operators.prediction(key, x_all, capture.valid_anchors, restricted[site], codes[site])
            matched = torch.linspace(0, x_all.shape[1] - 1, 16, device=device).long()
            x = x_all[0, matched].double()
            factors = owner.matrix_bank.components[_safe_key(key)]
            # Rebuild each row's actual local contribution directly with its observed active indices.
            ref = []
            for row, position in zip(x, matched, strict=True):
                features = restricted[site].feature[restricted[site].position == position]
                ref.append((row @ factors.V[features].double().T) @ factors.U[features].double())
            reference = torch.stack(ref)
            if rank == 0:
                reference.neg_()
            dist.all_reduce(reference)
            actual = observed[0, matched].double()
            error = (reference - actual).norm()
            tolerance = 1e-7 + 2e-4 * reference.norm()
            fp64_prediction[suffix] = {"rows": len(matched), "error_to_tolerance": float(error / tolerance)}
    fvu = [None] * world
    dist.all_gather_object(fvu, {
        "owner": role, "activation_fvu": activation_fvu, "internal_fvu": internal_fvu,
    })
    gradients = measure_gradients(operators, capture, support, codes, energies, delta_support=restricted)
    calibration = aggregate_gradients(gradients)
    memory = [None] * world
    dist.all_gather_object(memory, {
        "owner": role, "device": torch.cuda.get_device_name(device),
        "capacity_bytes": torch.cuda.get_device_properties(device).total_memory,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
    })
    passed = (
        all(row["maximum_reference_tolerance_ratio"] <= 1 for row in stats.values())
        and all(row["error_to_tolerance"] <= 1 for row in fp64_prediction.values())
    )
    if rank == 0:
        with args.output.open("x") as handle:
            json.dump({
                "status": "PASS" if passed else "FAIL",
                "scope": "gemma4_frozen_calibration_no_optimizer",
                "config_sha256": sha256(args.config), "config_fingerprint": spec.config.fingerprint(),
                "population_sha256": sha256(args.population), "native_sha256": sha256(args.native_receipt),
                "window_sha256": sha256(args.window_receipt), "reference_owner": MODEL_ORDER[0],
                "anchors": len(anchors), "pools": pools, "energy_floor": DELTA_ENERGY_FLOOR,
                "energies": energies, "fp64_reference": stats, "delta_indices": indices,
                "shared_support_sha256": support_signature, "init_diagnostics": owner.latest_gate_diagnostics,
                "gradient_rows": gradients, "gradient_calibration": calibration, "gpu_memory": memory,
                "global_topk_init_diagnostics": global_diagnostics, "initial_fvu_by_rank": fvu,
                "reconstructed_delta_fp64_spot_checks": fp64_prediction,
            }, handle, indent=2, allow_nan=False)
            handle.write("\n")
        print("Gemma 4 calibration", calibration, memory, flush=True)
    dist.destroy_process_group()
    if not passed:
        raise SystemExit("Gemma 4 Delta-ASPD FP32 scale parity failed")


if __name__ == "__main__":
    main()
