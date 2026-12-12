"""Score a completed Delta-ASPD arm on fixed held-out Experiment D pools."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
import torch.distributed as dist

from aspd.multimodel.cli.evaluate_experiment_c_pilot import GATE_READOUTS, qualify_experiment_d
from aspd.multimodel.cli.train_aspd_v3_2b import (
    _broadcast_object,
    _capture_local,
    _init_distributed,
    _pad_id,
)
from aspd.multimodel.v3.delta_aspd import ARMS, SITES, DeltaOperators, Partition
from aspd.multimodel.v3.delta_aspd_evaluation import (
    measure_delta,
    replace_supported_rows,
    svd_baselines,
)
from aspd.multimodel.v3.delta_aspd_training import END_STEP, START_CHECKPOINT_SHA256
from aspd.multimodel.v3.experiment_c import digest
from aspd.multimodel.v3.experiment_c_admission import EvidenceRef
from aspd.multimodel.v3.experiment_c_training import manifest_mixed_stream
from aspd.multimodel.v3.experiment_d import ORDER, ExperimentD, require, verified_checkpoint
from aspd.multimodel.v3.experiment_d_models import load_model, load_tokenizer
from aspd.multimodel.v3.model_owned import ModelOwnedMain2B
from aspd.multimodel.v3.model_owned_checkpoint import ModelOwnedCheckpoint
from aspd.multimodel.v3.production_stream import AlignedAnchorPool
from aspd.multimodel.v3.training_capture import padded_model_inputs

POOLS = 4


@torch.no_grad()
def measure_faithfulness(owner, capture, native, tokenizer, pool):
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        scores, codes, continuous, binary = owner.encode(capture, collect_diagnostics=True, update_statistics=False)
        activation = {
            name: float(fvu) for name, fvu, _, _ in owner.activation_loss_terms(
                capture, scores, codes, continuous, auxk_may_be_active=False,
            )
        }
        internal, banks = {}, {}
        for name, site, fvu, _ in owner.internal_loss_terms(capture, binary):
            internal[name] = float(fvu)
            banks[name] = site
    gate_diagnostics = {
        site: {key: values[key] for key in values if key in GATE_READOUTS or key.startswith("partition/")}
        for site, values in owner.latest_gate_diagnostics.items()
    }
    code = {site: value.values.detach() for site, value in codes.items()}
    logits = measure_logits(owner, native, tokenizer, pool, code)
    return binary, code, {
        "model": owner.local_model_key,
        "activation_fvu": activation,
        "internal_fvu": internal,
        "internal_banks": banks,
        "gate_diagnostics": gate_diagnostics,
        "logit_faithfulness": logits,
        "shared_support_sha256": {
            site: hashlib.sha256((value > 0).cpu().numpy().tobytes()).hexdigest()
            for site, value in code.items()
        },
    }


@torch.no_grad()
def measure_logits(owner, native, tokenizer, pool, code):
    inputs, all_documents, all_positions = padded_model_inputs(
        pool.models[owner.local_model_key], pad_token_id=_pad_id(tokenizer), device=code["pre"].device,
    )
    pool_domain = [pool.source_observations[int(row)]["domain"] for row in all_documents.tolist()]
    results = []
    # Use deterministic spaced document representatives in each domain to bound LM-head memory.
    for domain in sorted(set(pool_domain)):
        document_rows = sorted({int(row) for row, label in zip(all_documents.tolist(), pool_domain, strict=True)
                                if label == domain})
        for row in document_rows[::max(1, (len(document_rows) + 7) // 8)]:
            matched = all_documents == row
            positions = all_positions[matched]
            next_token_available = positions < len(pool.models[owner.local_model_key].input_ids[row]) - 1
            if not bool(next_token_available.any()):
                continue
            tokens = inputs["input_ids"][row, positions[next_token_available] + 1]
            model_input = {key: value[row:row + 1] for key, value in inputs.items()}
            valid = torch.ones_like(positions[None, :], dtype=torch.bool)
            row_code = {site: code[site][:, matched] for site in SITES}
            anchor_tokens = torch.stack((torch.zeros_like(positions), positions))
            indices = positions[next_token_available]
            clean = native(**model_input, use_cache=False).logits[0, indices].float().log_softmax(-1)
            with replace_supported_rows(native, owner, anchor_tokens, row_code, valid):
                replay = native(**model_input, use_cache=False).logits[0, indices].float().log_softmax(-1)
            results.append({
                "document_id": pool.document_ids[row], "domain": domain,
                "next_token_rows": int(tokens.numel()),
                "native_nll_sum": float(-clean.gather(-1, tokens[:, None]).sum()),
                "reconstructed_nll_sum": float(-replay.gather(-1, tokens[:, None]).sum()),
                "kl_native_to_reconstructed_sum": float((clean.exp() * (clean - replay)).sum()),
                "argmax_agreement_count": int((clean.argmax(-1) == replay.argmax(-1)).sum()),
            })
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "evidence", "training-report", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    spec = ExperimentD(args.config)
    report, evidence = (json.loads(path.read_bytes()) for path in (args.training_report, args.evidence))
    refs = {key: EvidenceRef.model_validate(evidence[key]) for key in ("sources", "dataset", "alignment", "calibration")}
    source, dataset, alignment, calibration = (refs[key].load() for key in refs)
    checkpoint, checkpoint_sha = verified_checkpoint(
        report, steps=END_STEP, spec=spec, dataset_sha=refs["dataset"].sha256,
    )
    identity = report["delta_aspd"]
    require(
        identity["arm"] in ARMS and identity["source_checkpoint_manifest_sha256"] == START_CHECKPOINT_SHA256
        and identity["calibration_sha256"] == refs["calibration"].sha256
        and identity["alignment_sha256"] == refs["alignment"].sha256 == report["alignment_manifest_sha256"]
        and alignment["dataset_sha256"] == refs["dataset"].sha256
        and dataset["source_manifest"]["sha256"] == refs["sources"].sha256,
        "Held-out comparison identity changed",
    )
    torch.backends.cuda.matmul.allow_tf32 = False
    rank, world, device = _init_distributed()
    require(world == 2 and "B200" in torch.cuda.get_device_name(device), "Expected two B200 owners")
    model_key = ORDER[rank]
    snapshots = {key: Path(source["directories"][key]) for key in ORDER}
    native = load_model(spec.registry[model_key], snapshots[model_key], device).forward_model
    tokenizer = load_tokenizer(snapshots[model_key])
    owner = ModelOwnedMain2B(spec.config, spec.registry, model_key, device=device, dtype=torch.float32)
    owner.eval().requires_grad_(False)
    runtime, _ = ModelOwnedCheckpoint(checkpoint.parent).load_model_only(
        path=checkpoint, model=owner, config_fingerprint=spec.fingerprint(),
        config_file_sha256=spec.fingerprint(), dataset_manifest_sha256=refs["dataset"].sha256,
        expected_model_key=model_key,
    )
    require(runtime["delta_aspd"]["identity"] == identity, "Wrong arm checkpoint")
    partitions = None
    if identity["delta_indices"] is not None:
        partitions = {
            site: Partition.from_indices(tuple(identity["delta_indices"][site]), 8192, device)
            for site in SITES
        }
        for site, partition in partitions.items():
            gate = owner.gates[site]
            gate.install_partition(partition, dual=identity["arm"] == "DA3")
            gate.partition_thresholds.copy_(gate.threshold.new_tensor(runtime["delta_aspd"]["thresholds"][site]))
    operators = DeltaOperators(owner, native)
    svd = svd_baselines(operators)
    observations, all_anchors = [], set()
    calibration_docs = {doc for row in calibration["pools"] for doc in row["document_ids"]}
    with TemporaryDirectory(prefix="aspd-delta-evaluation-") as scratch:
        stream = None
        if rank == 0:
            stream = manifest_mixed_stream(
                spec, Path(scratch), EvidenceRef.model_validate(dataset["general_stream"]),
                EvidenceRef.model_validate(dataset["medical_stream"]),
                {key: load_tokenizer(snapshots[key]) for key in ORDER},
                {key: spec.registry[key].tokenizer_revision for key in ORDER},
                target_split="test", alignment_order=ORDER, related_dataset_id="experiment-d-medical",
            )
        try:
            for _ in range(POOLS):
                payload = stream.next_pool().to_payload() if stream is not None else None
                pool = AlignedAnchorPool.from_payload(_broadcast_object(payload))
                pool.validate(expected_anchors=2048, sequence_length=512, model_order=ORDER)
                require(not all_anchors.intersection(pool.anchor_ids)
                        and not calibration_docs.intersection(pool.document_ids),
                        "Repeated held-out anchors or overlapping calibration documents")
                all_anchors.update(pool.anchor_ids)
                capture = _capture_local(
                    pool, local_key=model_key, tokenizer=tokenizer,
                    loaded=SimpleNamespace(forward_model=native), registry=spec.registry,
                    device=device, early_exit=spec.runtime["early_exit_after_selected_layers"],
                )
                binary, code, local = measure_faithfulness(owner, capture, native, tokenizer, pool)
                groups = torch.tensor(pool.models[ORDER[0]].anchor_document_indices, device=device)
                deltas = measure_delta(operators, capture, binary, code, partitions, groups, len(pool.document_ids), svd)
                peers = [None, None]
                dist.all_gather_object(peers, local)
                require(peers[0]["shared_support_sha256"] == peers[1]["shared_support_sha256"],
                        "Gate support differs by physical owner")
                if rank == 0:
                    observations.append({
                        "ordered_anchors_sha256": digest(list(pool.anchor_ids)),
                        "document_ids": list(pool.document_ids),
                        "document_domains": [row["domain"] for row in pool.source_observations],
                        "domains": sorted({row["domain"] for row in pool.source_observations}),
                        "models": peers,
                        "parameter_delta": deltas,
                    })
        finally:
            if stream is not None:
                stream.close()
    if rank == 0:
        health = qualify_experiment_d(observations, spec.monitoring)
        result = {
            "status": "PASS" if health["passed"] else "FAIL",
            "scope": "delta_aspd_matched_heldout", "split": "test",
            "delta_aspd": identity, "checkpoint_manifest_sha256": checkpoint_sha,
            "unique_test_anchors": len(all_anchors), "optimizer_steps": END_STEP,
            "dataset_sha256": refs["dataset"].sha256, "pools": observations,
            "dictionary_health": health,
        }
        with args.output.open("x") as handle:
            json.dump(result, handle, sort_keys=True, indent=2, allow_nan=False)
            handle.write("\n")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
