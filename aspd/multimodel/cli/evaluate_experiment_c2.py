"""Fixed held-out pools for the C.2 training endpoints and encoder probes."""

from __future__ import annotations

import argparse
import json
import os
from contextlib import ExitStack
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn import functional as F

from aspd.multimodel.cli.experiment_c_source_representations import build_pool, hashed_validation
from aspd.multimodel.cli.train_aspd_v3_2b import (
    _broadcast_object,
    _capture_local,
    _init_distributed,
)
from aspd.multimodel.v3.data import HashSplitPolicy, write_json_immutable
from aspd.multimodel.v3.experiment_c import sha256
from aspd.multimodel.v3.experiment_c1 import MatchedSources, match_pool_digest, tokenizer_identities
from aspd.multimodel.v3.experiment_c2 import ORDER, PROBE_MODULES, CaptureBoundarySources
from aspd.multimodel.v3.model_owned import ModelOwnedMain2B
from aspd.multimodel.v3.model_owned_checkpoint import ModelOwnedCheckpoint
from aspd.multimodel.v3.models import load_frozen_v3_model
from aspd.multimodel.v3.production_stream import AlignedAnchorPool
from aspd.multimodel.v3.source_representation import diversity, quantiles

SITES = ("pre", "mid")
VALIDATION_POOLS = 4
RANK_SAMPLE = 512


def fixed_validation_pools(spec, tokenizers):
    data = spec.base.data
    policy = HashSplitPolicy(
        data["split_modulus"],
        frozenset(data["validation_buckets"]),
        frozenset(data["test_buckets"]),
        data["split_seed"],
    )
    used = set()
    pools = []
    for domain in ("general", "related"):
        rows = hashed_validation(spec.dataset[f"{domain}_stream"], domain, policy, exclude=used)
        pools.extend(build_pool(rows, tokenizers, used)[0] for _ in range(VALIDATION_POOLS // 2))
    anchors = [a for pool in pools for a in pool.anchor_ids]
    if len(set(anchors)) != len(anchors):
        raise ValueError("C.2 held-out cohort contains repeated anchors")
    return [pool.to_payload() for pool in pools]


def seal_for(report, path):
    if report["status"] not in {"PASS", "PAUSED_HEALTH_REVIEW"}:
        raise ValueError("C.2 held-out replay requires a sealed training endpoint")
    checkpoint = Path(report["checkpoint_path"])
    marker = json.loads((checkpoint / "COMPLETE").read_bytes())
    manifest = json.loads((checkpoint / "manifest.json").read_bytes())
    if (
        checkpoint.parent.parent != path.parent
        or marker["manifest_sha256"] != sha256(checkpoint / "manifest.json")
        or manifest["step"] != report["optimizer_steps"]
        or manifest["status"] != "COMPLETE"
    ):
        raise ValueError("C.2 endpoint readout and checkpoint do not agree")
    return checkpoint, marker["manifest_sha256"]


def restore_probe(owner, path, rank, fingerprint):
    marker = json.loads((path / "COMPLETE").read_bytes())
    manifest = json.loads((path / "manifest.json").read_bytes())
    shard = manifest["shards"][rank]
    source = path / f"rank-{rank:05d}.pt"
    if (
        marker["manifest_sha256"] != sha256(path / "manifest.json")
        or manifest["config_fingerprint"] != fingerprint
        or source.name != shard["file"]
        or sha256(source) != shard["sha256"]
    ):
        raise ValueError("C.2 encoder probe digest or provenance mismatch")
    state = torch.load(source, map_location="cpu", weights_only=True)
    if set(state) != set(PROBE_MODULES):
        raise ValueError("C.2 encoder probe includes unexpected modules")
    for part in PROBE_MODULES:
        getattr(owner, part).load_state_dict(state[part], strict=True)
    return manifest["step"]


def pool_rank(value, sampled, doc):
    data = value[0].flatten(1)[sampled]
    summary = diversity(data, doc, reference=True)
    return {key: summary[key] for key in ("effective_rank", "stable_rank", "cross_document_cosine")}


def gate_profile(owner, site, embeddings, score, sparse, pool):
    raw = owner.latest_projection_logits[site].detach().float()
    normalized = owner.latest_normalized_logits[site].detach().float()
    chosen = sparse.values > 0
    sampled = (
        torch.linspace(0, pool.anchor_count - 1, RANK_SAMPLE, device=raw.device).round().long()
    )
    doc = torch.tensor(
        pool.models[owner.local_model_key].anchor_document_indices, device=raw.device
    )
    sampled_doc = doc[sampled]
    minimum = score.masked_fill(~chosen, float("inf")).amin(-1)
    maximum = score.masked_fill(chosen, float("-inf")).amax(-1)
    active = chosen.any(-1)
    margins = (minimum - maximum)[active]
    return {
        "gate": owner.latest_gate_diagnostics[site],
        "firing_counts": chosen[0].sum(0).tolist(),
        "selection_margin_quantiles": quantiles(margins) if margins.numel() else None,
        "pool_selection_margin": float(score[chosen].min() - score[~chosen].max())
        if bool(chosen.any())
        else None,
        "representations": {
            name: pool_rank(value, sampled, sampled_doc)
            for name, value in (
                embeddings[site] | {"raw_logits": raw, "normalized_logits": normalized}
            ).items()
        },
        "raw_mean": raw[0].mean(0).tolist(),
        "raw_variance": raw[0].var(0, unbiased=False).tolist(),
        "normalized_mean": normalized[0].mean(0).tolist(),
        "normalized_variance": normalized[0].var(0, unbiased=False).tolist(),
    }


def measure(owner, capture, pool, *, full):
    embeddings = {site: {} for site in SITES}

    def capture_output(site, name):
        def hook(_module, _args, value):
            embeddings[site][name] = value if name == "local_encoder" else value.mean(dim=2)

        return hook

    with ExitStack() as stack, torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for site in SITES:
            for name, module in (
                ("local_encoder", owner.local_encoders[site]),
                ("shared_encoder_mean", owner.shared_encoders[site].cross),
            ):
                stack.callback(module.register_forward_hook(capture_output(site, name)).remove)
        scores, sparse, continuous, binary = owner.encode(
            capture,
            update_statistics=False,
            collect_diagnostics=True,
        )
        depths = {
            site: gate_profile(owner, site, embeddings, scores[site], sparse[site], pool)
            for site in SITES
        }
        readout = {"banks": depths}
        if full:
            dense = {site: value.values for site, value in sparse.items()}
            readout["internal_fvu"] = {
                key: {"fvu": float(value), "bank": site}
                for key, site, value, _ in owner.internal_loss_terms(capture, binary, dense)
            }

    if full:
        # Differentiate AuxK only to the normalized logits at fixed native and decoder states.
        logits = {
            site: owner.latest_normalized_logits[site].detach().float().requires_grad_()
            for site in SITES
        }
        owner.latest_raw_logits = logits
        with torch.autocast("cuda", dtype=torch.bfloat16):
            terms = list(
                owner.activation_loss_terms(
                    capture,
                    {site: F.relu(logits[site]) for site in SITES},
                    sparse,
                    continuous,
                    auxk_may_be_active=True,
                )
            )
            aux = sum(coef * value for _, _, value, coef in terms)
        gradients = (
            torch.autograd.grad(aux, tuple(logits.values()), allow_unused=True)
            if aux.requires_grad
            else (None, None)
        )
        readout["activation_fvu"] = {name: float(fvu.detach()) for name, fvu, _, _ in terms}
        readout["auxk_fvu"] = {name: float(fvu.detach()) for name, _, fvu, _ in terms}
        readout["auxk_gradient_coverage"] = {
            site: int((gradient[0] != 0).any(0).sum()) if gradient is not None else 0
            for site, gradient in zip(SITES, gradients, strict=True)
        }
    return readout


def readout_drift(owner, initial):
    return {
        site: {
            name: float(
                (parameter.cpu() - initial[site][name]).norm()
                / initial[site][name].norm().clamp_min(1e-12)
            )
            for name, parameter in mix.readout.output.state_dict().items()
        }
        for site, mix in owner.shared_encoders.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--endpoint-report", type=Path, required=True)
    parser.add_argument("--alignment", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    if int(os.environ.get("WORLD_SIZE", "0")) != 2 or torch.cuda.device_count() != 2:
        raise PermissionError("C.2 evaluation requires the matched two-owner runtime")
    rank, _world, device = _init_distributed()
    spec = CaptureBoundarySources(args.config)
    reports = {
        "C2-B": spec.reference_review,
        "C2-A": json.loads(args.endpoint_report.read_bytes()),
    }
    if sha256(args.alignment) != spec.reference_manifest["alignment_manifest_sha256"]:
        raise ValueError("fixed held-out inputs use a different tokenizer contract")
    if reports["C2-A"]["config_fingerprint"] != spec.capture_fingerprint:
        raise ValueError("C.2-A endpoint has a different configuration")
    key = ORDER[rank]
    ts = spec.tokenizers()
    alignment = json.loads(args.alignment.read_bytes())
    if tokenizer_identities(spec, ts) != alignment["tokenizers"]:
        raise ValueError("C.2 held-out tokenizers differ from the C1-A certificate")
    payloads = _broadcast_object(fixed_validation_pools(spec, ts) if rank == 0 else None)
    pools = [AlignedAnchorPool.from_payload(value) for value in payloads]
    layouts = {
        "C2-A": {key: spec.layout_by_model[key] for key in ORDER},
        "C2-B": spec.reference_layouts,
    }
    spec.verify_weights(key)
    native = load_frozen_v3_model(layouts["C2-A"][key], device, local_files_only=True)
    captures = {
        arm: [
            _capture_local(
                pool,
                local_key=key,
                tokenizer=ts[key],
                loaded=native,
                registry=registry,
                device=device,
                early_exit=True,
            )
            for pool in pools
        ]
        for arm, registry in layouts.items()
    }
    del native
    ref_path = Path(spec.capture_spec["reference"]["review"]["path"])
    initial_path = args.endpoint_report.parent / "initial_readouts.pt"
    initial_ref = json.loads((initial_path.parent / "initial_readouts_receipt.json").read_bytes())
    if sha256(initial_path) != initial_ref["sha256"]:
        raise ValueError("initial matched readout payload checksum differs")
    initial = torch.load(initial_path, weights_only=True, map_location="cpu")
    records = []
    for arm in ("C2-B", "C2-A"):
        report = reports[arm]
        path = ref_path if arm == "C2-B" else args.endpoint_report
        checkpoint, manifest_sha = seal_for(report, path)
        config = (
            MatchedSources(args.config.with_name("experiment_c1_matched_sources.yaml")).config_for(
                "C1-A"
            )
            if arm == "C2-B"
            else spec.config_for("C1-A")
        )
        owner = ModelOwnedMain2B(
            config,
            layouts[arm],
            key,
            device=device,
            sparse_backend="indexed",
            dense_auxk=True,
        ).eval()
        owner.requires_grad_(False)
        ModelOwnedCheckpoint(checkpoint.parent).load_model_only(
            path=checkpoint,
            model=owner,
            config_fingerprint=config.fingerprint(),
            config_file_sha256=report["config_file_sha256"],
            dataset_manifest_sha256=spec.dataset_ref.sha256,
            expected_model_key=key,
        )
        full = [
            measure(owner, capture, pool, full=True)
            for capture, pool in zip(captures[arm], pools, strict=True)
        ]
        records.append(
            {
                "arm": arm,
                "step": report["optimizer_steps"],
                "kind": "complete_checkpoint",
                "manifest_sha256": manifest_sha,
                "readout_drift": readout_drift(owner, initial),
                "pools": full,
            }
        )
        if arm == "C2-A":
            for probe in sorted((path.parent / "encoder_probes").glob("step-*")):
                step = restore_probe(owner, probe, rank, config.fingerprint())
                if step == report["optimizer_steps"]:
                    continue
                records.append(
                    {
                        "arm": arm,
                        "step": step,
                        "kind": "encoder_probe",
                        "manifest_sha256": sha256(probe / "manifest.json"),
                        "readout_drift": readout_drift(owner, initial),
                        "pools": [
                            measure(owner, capture, pool, full=False)
                            for capture, pool in zip(captures[arm], pools, strict=True)
                        ],
                    }
                )
        del owner
    args.output.mkdir(parents=True, exist_ok=True)
    write_json_immutable(
        args.output / f"{key}.json",
        {
            "model": key,
            "split": "validation",
            "anchor_count": sum(p.anchor_count for p in pools),
            "documents": len({document for pool in pools for document in pool.document_ids}),
            "four_model_pool_digests": [match_pool_digest(p) for p in pools],
            "auxk_gradient_boundary": "normalized logits with fixed support and frozen decoder",
            "records": records,
        },
    )
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
