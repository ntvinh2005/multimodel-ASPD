"""Read-only aligned validation FVU at Experiment C's 10M health milestone."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
import torch.distributed as dist

from aspd.multimodel.cli.experiment_c_olmo_milsub import read, write
from aspd.multimodel.cli.experiment_c_prepare_500 import verify_checkpoint
from aspd.multimodel.cli.train_aspd_v3_2b import (
    _broadcast_object,
    _capture_local,
    _init_distributed,
)
from aspd.multimodel.v3.experiment_c import MILESTONES, ORDER, ExperimentC, digest, sha256
from aspd.multimodel.v3.experiment_c_admission import EvidenceRef
from aspd.multimodel.v3.experiment_c_training import manifest_mixed_stream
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


@torch.no_grad()
def measure_pool(owner, capture):
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        scores, sparse, continuous, binary = owner.encode(capture, update_statistics=False)
        activation = {
            name: float(fvu)
            for name, fvu, _, _ in owner.activation_loss_terms(
                capture, scores, sparse, continuous, auxk_may_be_active=False
            )
        }
        internal = {
            name: float(fvu) for name, _, fvu, _ in owner.internal_loss_terms(capture, binary)
        }
    return {
        "model": owner.local_model_key,
        "activation_fvu": activation,
        "internal_fvu": internal,
        "score_dtype": {site: str(value.dtype) for site, value in scores.items()},
        "shared_support_sha256": {
            site: hashlib.sha256((result.values > 0).cpu().numpy().tobytes()).hexdigest()
            for site, result in sparse.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("config", "static", "training-report", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    args = parser.parse_args()
    spec = ExperimentC.load(args.config)
    evidence = read(args.static)
    dataset_ref = EvidenceRef.model_validate(evidence["dataset"])
    alignment_ref = EvidenceRef.model_validate(evidence["alignment"])
    dataset, alignment = dataset_ref.load(), alignment_ref.load()
    source = EvidenceRef.model_validate(evidence["source_verification"]).load()
    report = read(args.training_report)
    checkpoint = verify_checkpoint(report, MILESTONES[0])
    if (
        alignment["dataset_sha256"] != dataset_ref.sha256
        or report["dataset_manifest_sha256"] != dataset_ref.sha256
        or report["alignment_manifest_sha256"] != alignment_ref.sha256
        or report["config_fingerprint"] != spec.fingerprint()
        or report["model_revisions"] != {item.key: item.revision for item in spec.models}
        or report["mode"] != "pilot"
    ):
        raise PermissionError("held-out evaluation checkpoint or corpus provenance changed")

    rank, world, device = _init_distributed()
    if (
        world != 2
        or torch.cuda.device_count() != 2
        or "B200" not in torch.cuda.get_device_name(device)
    ):
        raise PermissionError("pilot validation needs the approved dual-B200 allocation")
    snapshots = Path(source["snapshots"])
    native_configs = {key: normalize_config(read(snapshots / key / "config.json")) for key in ORDER}
    registry = {
        item.key: olmo_layout(
            item.key, item.model_id, item.revision, native_configs[item.key], spec.selected_layers
        )
        for item in spec.models
    }
    local_key = ORDER[rank]
    spec.models[rank].verify_payload(snapshots / local_key)
    native = load_frozen_olmo(
        snapshots / local_key, registry[local_key], native_configs[local_key], device=str(device)
    )
    tokenizer = load_olmo_tokenizer(snapshots / local_key)
    config = SimpleNamespace(
        architecture=SimpleNamespace(**spec.architecture),
        objective=spec.objective,
        fingerprint=spec.fingerprint,
    )
    owner = ModelOwnedMain2B(config, registry, local_key, device=device, dtype=torch.float32)
    owner.requires_grad_(False).eval()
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
                key: tokenizer if key == local_key else load_olmo_tokenizer(snapshots / key)
                for key in ORDER
            }
            stream = manifest_mixed_stream(
                spec,
                Path(scratch),
                EvidenceRef.model_validate(dataset["general_stream"]),
                EvidenceRef.model_validate(dataset["related_stream"]),
                tokens,
                {key: registry[key].tokenizer_revision for key in ORDER},
                target_split="validation",
            )
        try:
            for _ in range(VALIDATION_POOLS):
                payload = stream.next_pool().to_payload() if stream is not None else None
                pool = AlignedAnchorPool.from_payload(_broadcast_object(payload))
                pool.validate(
                    expected_anchors=spec.architecture["pool_tokens"],
                    sequence_length=spec.data["sequence_length"],
                    model_order=ORDER,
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
                dist.all_gather_object(per_model, measure_pool(owner, capture))
                if [item["model"] for item in per_model] != list(ORDER) or (
                    per_model[0]["shared_support_sha256"] != per_model[1]["shared_support_sha256"]
                ):
                    raise RuntimeError("held-out gate support differs across the two owners")
                observations.append(
                    {
                        "ordered_anchors_sha256": digest(list(pool.anchor_ids)),
                        "document_ids": list(pool.document_ids),
                        "models": per_model,
                    }
                )
        finally:
            if stream is not None:
                stream.close()
    if rank == 0:
        write(
            args.output,
            {
                "status": "PASS",
                "scope": "validation_reconstruction_at_10m",
                "split": "validation",
                "optimizer_steps": MILESTONES[0],
                "checkpoint_manifest_sha256": sha256(checkpoint / "manifest.json"),
                "dataset_manifest_sha256": dataset_ref.sha256,
                "alignment_manifest_sha256": alignment_ref.sha256,
                "unique_validation_anchors": len(all_anchors),
                "pools": observations,
            },
        )
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
