"""Frozen four-model inference on common, document-disjoint validation pools."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed.checkpoint as dcp

from aspd.multimodel.cli.evaluate_aspd_v3_encoder_logit_drift import (
    _capture_residuals,
    _logit_summary,
    _pad_id,
    _shared_digest,
)
from aspd.multimodel.cli.evaluate_aspd_v3_two_model_gate_collapse import GateGradientReplayState
from aspd.multimodel.discovery.open_ended_data import discovery_split
from aspd.multimodel.v3.activation_targets import prepare_activation_target
from aspd.multimodel.v3.alignment import align_canonical_text
from aspd.multimodel.v3.data import HashSplitPolicy, SourceDocument
from aspd.multimodel.v3.encoder import pack_cross_model_tokens
from aspd.multimodel.v3.experiment_c import ExperimentC, sha256
from aspd.multimodel.v3.gate_collapse_recovery_config import load_gate_collapse_recovery_config
from aspd.multimodel.v3.model_owned_checkpoint import ModelOwnedCheckpoint
from aspd.multimodel.v3.models import load_frozen_v3_model, load_v3_tokenizer
from aspd.multimodel.v3.objective import full_activation_fvu
from aspd.multimodel.v3.olmo2 import (
    load_frozen_olmo,
    load_olmo_tokenizer,
    normalize_config,
    olmo_layout,
)
from aspd.multimodel.v3.production_stream import AlignedAnchorPool, ModelPoolInputs
from aspd.multimodel.v3.registry import build_model_registry_2b, resolve_submodule
from aspd.multimodel.v3.sparse_support import prepare_sparse_support

DOMAINS = ("general", "related")
ORDER = ("gemma", "smol", "reference", "milsub")
DOM_ROOT = Path("configs/multimodel/aspd_v3")
CONFIG_A = DOM_ROOT / "two_model_gate_collapse_zscore_v1.yaml"
POOL = 2048
MAX_LENGTH = 512
SITES = ("pre", "mid")
COHORT_SALT = "exp-c-source-representations-v1"


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, allow_nan=False, indent=2)
        stream.write("\n")


def hashed_validation(pointer, domain, policy, exclude):
    """Stream a sealed corpus and retain only eligible validation documents."""
    digest = hashlib.sha256()
    rows = []
    with Path(pointer["path"]).open("rb") as handle:
        for line in handle:
            digest.update(line)
            row = json.loads(line)
            if (
                row["split"] != "validation"
                or row["content_sha256"] in exclude
                or discovery_split(row["content_sha256"]) == "confirmation"
            ):
                continue
            text = row["text"]
            doc = SourceDocument(row["content_sha256"], row["source_group"], text, row["id"])
            if (
                row["domain"] != domain
                or hashlib.sha256(text.encode()).hexdigest() != doc.document_id
                or policy.split(doc) != "validation"
            ):
                raise ValueError(
                    "validation document does not satisfy its frozen split and identity"
                )
            rows.append(doc)
    if digest.hexdigest() != pointer["sha256"]:
        raise ValueError("compiled corpus checksum changed")
    return iter(
        sorted(
            rows, key=lambda d: hashlib.sha256(f"{COHORT_SALT}:{d.document_id}".encode()).digest()
        )
    )


def build_pool(iterator, tokenizers, used, *, pool_size=POOL):
    """Pool exact prefix anchors and leave each document in exactly one pool."""
    ids, documents, rows = [], [], []
    model_data = {key: defaultdict(list) for key in tokenizers}
    rejections = Counter()
    while len(ids) < pool_size:
        doc = next(iterator)
        if doc.document_id in used:
            raise ValueError("duplicate document in cohort")
        used.add(doc.document_id)
        aligned = align_canonical_text(
            doc.text,
            document_id=doc.document_id,
            source_group=doc.source_group,
            tokenizers=tokenizers,
            model_order=tuple(tokenizers),
            max_length=MAX_LENGTH,
        )
        rejections.update(aligned.rejection_counts)
        chosen = aligned.anchors[: pool_size - len(ids)]
        if not chosen:
            continue
        rejections["unused_pool_tail_anchors"] += len(aligned.anchors) - len(chosen)
        doc_idx = len(documents)
        documents.append(doc.document_id)
        ids.extend(anchor.anchor_id for anchor in chosen)
        rows.extend(
            {
                "anchor_id": a.anchor_id,
                "document_id": doc.document_id,
                "source_group": doc.source_group,
                "character_boundary": a.character_boundary,
                "byte_boundary": a.byte_boundary,
                "canonical_prefix_sha256": a.canonical_prefix_sha256,
                "native_token_positions": {key: a.positions[key].token_index for key in tokenizers},
            }
            for a in chosen
        )
        for key, encoded in aligned.tokenized.items():
            mapping = model_data[key]
            mapping["input_ids"].append(encoded.input_ids)
            mapping["attention_masks"].append(encoded.attention_mask)
            mapping["anchor_document_indices"].extend([doc_idx] * len(chosen))
            mapping["anchor_token_indices"].extend(a.positions[key].token_index for a in chosen)
    pool = AlignedAnchorPool(
        tuple(ids),
        tuple(documents),
        {
            key: ModelPoolInputs(**{name: tuple(value) for name, value in mapping.items()})
            for key, mapping in model_data.items()
        },
        (),
    )
    pool.validate(
        expected_anchors=pool_size, sequence_length=MAX_LENGTH, model_order=tuple(tokenizers)
    )
    return pool, rows, dict(rejections)


def load_contracts(snapshots, config_b, device):
    a = load_gate_collapse_recovery_config(CONFIG_A)
    b = ExperimentC.load(config_b)
    a_layouts = build_model_registry_2b(a)
    layouts, tokenizers, models, provenance = dict(a_layouts), {}, {}, {}
    for key, layout in a_layouts.items():
        tokenizers[key] = load_v3_tokenizer(layout, local_files_only=True)
        models[key] = load_frozen_v3_model(layout, device, local_files_only=True).forward_model
    for source in b.models:
        directory = snapshots / source.key
        source.verify_payload(directory)
        config = normalize_config(read(directory / "config.json"))
        layout = olmo_layout(
            source.key, source.model_id, source.revision, config, b.selected_layers
        )
        layouts[source.key] = layout
        tokenizers[source.key] = load_olmo_tokenizer(directory)
        models[source.key] = load_frozen_olmo(directory, layout, config, device=str(device))
    for key, layout in layouts.items():
        model = models[key]
        provenance[key] = {
            "model_id": layout.model_id,
            "revision": layout.revision,
            "tokenizer_revision": layout.tokenizer_revision,
            "tokenizer_serialization_sha256": hashlib.sha256(
                tokenizers[key].backend_tokenizer.to_str().encode()
            ).hexdigest(),
            "selected_layers_zero_based": list(layout.layers),
            "native_layers": layout.num_hidden_layers,
            "hidden_size": layout.hidden_size,
            "family": layout.family,
            "norm_epsilon": getattr(model.config, "rms_norm_eps", None),
            "attention_implementation": model.config._attn_implementation,
            "capture_paths": {
                site: [
                    resolve_submodule(model, layout.grounding_paths(f"residual_{site}", layer))[0]
                    for layer in layout.layers
                ]
                for site in SITES
            },
        }
    compat_b = SimpleNamespace(
        architecture=SimpleNamespace(**b.architecture),
        objective=b.objective,
        fingerprint=b.fingerprint,
    )
    return (a, b, compat_b), layouts, tokenizers, models, provenance


def checkpoint_replays(spec, configs, layouts, device):
    replays, availability = {}, {}
    for key, descriptor in spec["checkpoints"].items():
        path = Path(descriptor["path"])
        archive = descriptor.get("archive")
        archive_path = Path(archive["cache"]) if archive else None
        staged = archive_path is not None and (archive_path / "COMPLETE").is_file()
        local = (path / "COMPLETE").is_file()
        if not local and not staged:
            availability[key] = {**descriptor, "status": "unavailable"}
            continue
        if local:
            if sha256(path / "manifest.json") != descriptor["sha256"]:
                raise ValueError(f"checkpoint manifest mismatch for {key}")
            manifest = read(path / "manifest.json")
        else:
            manifest = read(archive_path / "release_manifest.json")
            receipt = read(archive_path / "COMPLETE")
            if (
                sha256(archive_path / "release_manifest.json") != archive["release_manifest_sha256"]
                or receipt["release_manifest_sha256"] != archive["release_manifest_sha256"]
                or manifest["source_checkpoint_manifest_sha256"] != descriptor["sha256"]
                or manifest["source_checkpoint_step"] != descriptor["step"]
                or manifest["optimizer_state_included"] is not False
            ):
                raise ValueError("model-only archive is not the pinned historical checkpoint")
        config, order = configs[descriptor["pair"]]
        if manifest["config_fingerprint"] != config.fingerprint():
            raise ValueError(f"historical checkpoint configuration differs for {key}")
        owners = {}
        for rank, owner in enumerate(order):
            bundle = GateGradientReplayState(config, layouts[owner], device=device)
            if local:
                runtime, _ = ModelOwnedCheckpoint(path.parent).load_model_only_owner(
                    path=path,
                    model=bundle,
                    config_fingerprint=manifest["config_fingerprint"],
                    config_file_sha256=manifest["config_file_sha256"],
                    dataset_manifest_sha256=manifest["dataset_manifest_sha256"],
                    checkpoint_rank=rank,
                    expected_checkpoint_world_size=len(order),
                    expected_model_key=owner,
                )
                if (
                    manifest["step"] != descriptor["step"]
                    or runtime["completed_steps"] != descriptor["step"]
                ):
                    raise ValueError("checkpoint step changed")
            else:
                name = f"rank-{rank:05d}"
                found = receipt["ranks"][name]
                state = {"model": bundle.state_dict()}
                if (
                    manifest["ranks"][rank]["model_key"] != owner
                    or sha256(archive_path / name / ".metadata")
                    != manifest["ranks"][rank]["dcp_metadata_sha256"]
                    or set(found["keys"]) != {"model." + k for k in state["model"]}
                    or any(
                        sha256(archive_path / name / f) != digest
                        for f, digest in found["files"].items()
                    )
                ):
                    raise ValueError(
                        "model-only archive has incomplete or changed inference tensors"
                    )
                dcp.load(state, checkpoint_id=archive_path / name, no_dist=True)
                bundle.load_state_dict(state["model"], strict=True)
            owners[owner] = bundle.eval().requires_grad_(False)
        if len({_shared_digest(owner) for owner in owners.values()}) != 1:
            raise ValueError("checkpoint shared encoders differ across model shards")
        for site in SITES:
            gate_states = [bundle.gates[site].state_dict() for bundle in owners.values()]
            if any(
                not torch.equal(gate_states[0][name], gate_states[1][name])
                for name in gate_states[0]
            ):
                raise ValueError("checkpoint shared gate counters differ across model shards")
        replays[key] = (config, owners)
        availability[key] = {
            **descriptor,
            "status": "loaded",
            "source": "local" if local else "model-only archive",
        }
    return replays, availability


def feature_diagnostics(raw, normalized, gate, aux):
    return {
        "raw_logit_distribution": _logit_summary(raw),
        "normalized_logit_distribution": _logit_summary(normalized),
        "raw_mean": raw.float().mean(dim=0).cpu().tolist(),
        "raw_variance": raw.float().var(dim=0, unbiased=False).cpu().tolist(),
        "normalized_mean": normalized.float().mean(dim=0).cpu().tolist(),
        "normalized_variance": normalized.float().var(dim=0, unbiased=False).cpu().tolist(),
        "counts": gate.sum(0).cpu().tolist(),
        "auxk_positive_selection_counts": aux.cpu().tolist(),
    }


@torch.inference_mode()
def replay_pool(checkpoint, native, document_indices):
    config, owners = checkpoint
    first = next(iter(owners.values()))
    device = next(first.parameters()).device
    valid = torch.ones((1, POOL), dtype=torch.bool, device=device)
    rows = {}
    for site in SITES:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            local = {
                key: bundle.local_encoders[site](
                    tuple(x[None] for x in native[key][site].to(device).unbind(1))
                )
                for key, bundle in owners.items()
            }
            shared = first.shared_encoders[site]
            packed = pack_cross_model_tokens(local, model_order=shared.model_order)
            latent = shared.cross(shared.input_adapter(packed.values))
            scores, logits = shared.readout.forward_with_logits(latent, valid)
            raw = shared.readout.latest_projection_logits
            gate = first.gates[site]
            sparse = gate(scores, valid, update_statistics=False)
            support = prepare_sparse_support(sparse.values, valid, binary=False)
            fvu = {}
            for key, bundle in owners.items():
                for i, activation in enumerate(native[key][site].to(device).unbind(1)):
                    target = prepare_activation_target(
                        activation[None],
                        valid,
                        mode=config.objective.activation_target_normalization,
                        epsilon=config.objective.activation_target_epsilon,
                    ).target
                    loss, _ = full_activation_fvu(
                        sparse.values,
                        bundle.activation_banks[site].decoders[key][i],
                        target,
                        valid,
                        support=support,
                    )
                    fvu[f"{key}/{i}"] = float(loss)
        dead = gate.dead_features
        eligible = int(dead.sum())
        counts = torch.zeros_like(dead, dtype=torch.long)
        if eligible:
            eligible_ids = dead.nonzero().flatten()
            aux_values, aux_slots = (
                scores[0]
                .float()[:, dead]
                .topk(
                    min(config.architecture.top_k_aux, eligible),
                    dim=-1,
                )
            )
            aux_ids = eligible_ids[aux_slots]
            fired = aux_values > 0
            counts.scatter_add_(0, aux_ids[fired], torch.ones_like(aux_ids[fired]))
        traces = {f"local/{key}": x[0].flatten(1).cpu() for key, x in local.items()}
        traces["shared/readout_input"] = latent.mean(dim=2)[0].cpu()
        traces["shared/flattened_tokens"] = latent[0].flatten(1).cpu()
        traces["readout/raw_logits"] = raw[0].cpu()
        traces["readout/normalized_logits"] = logits[0].cpu()
        details = feature_diagnostics(raw[0], logits[0], sparse.values[0] > 0, counts)
        details["activation_fvu"] = fvu
        details["checkpoint_dead_features"] = eligible
        doc = torch.as_tensor(document_indices, device=device)
        width = scores.shape[-1]
        by_document = (
            torch.bincount(
                doc[support.position] * width + support.feature,
                minlength=(max(document_indices) + 1) * width,
            )
            .view(-1, width)
            .short()
            .cpu()
        )
        rows[site] = {"traces": traces, "details": details, "counts_by_document": by_document}
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    protocol = read(args.protocol)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    if torch.cuda.device_count() != 1 or "B200" not in torch.cuda.get_device_name():
        raise RuntimeError("the assay requires its authorized single B200 allocation")
    device = torch.device("cuda:0")
    started = time.monotonic()
    config_b = Path(protocol["config_b"]["path"])
    if sha256(config_b) != protocol["config_b"]["sha256"]:
        raise ValueError("Experiment C run configuration checksum changed")
    contracts, layouts, tokenizers, models, provenance = load_contracts(
        Path(protocol["snapshots"]), config_b, device
    )
    a, b, compat_b = contracts
    policy = HashSplitPolicy(
        b.data["split_modulus"],
        frozenset(b.data["validation_buckets"]),
        frozenset(b.data["test_buckets"]),
        b.data["split_seed"],
    )
    if policy != HashSplitPolicy(
        a.data.split_modulus,
        frozenset(a.data.validation_buckets),
        frozenset(a.data.test_buckets),
        a.data.split_seed,
    ):
        raise ValueError("source experiments have different held-out document policies")
    args.output.mkdir(parents=True, exist_ok=False)
    corpus_path = Path(protocol["dataset"]["path"])
    if sha256(corpus_path) != protocol["dataset"]["sha256"]:
        raise ValueError("dataset receipt checksum changed")
    corpus = read(corpus_path)
    exclude = set()
    for pointer in protocol["excluded_document_manifests"]:
        path = Path(pointer["path"])
        if sha256(path) != pointer["sha256"]:
            raise ValueError("sealed-cohort exclusion checksum changed")
        exclude.update(line.strip() for line in path.read_text().splitlines())
    documents = {
        domain: hashed_validation(corpus[f"{domain}_stream"], domain, policy, exclude)
        for domain in DOMAINS
    }
    replays, availability = checkpoint_replays(
        protocol,
        {"A": (a, ORDER[:2]), "B": (compat_b, ORDER[2:])},
        layouts,
        device,
    )
    write(
        args.output / "provenance.json",
        {
            "models": provenance,
            "checkpoints": availability,
            "protocol": protocol,
            "protocol_sha256": sha256(args.protocol),
            "dataset_receipt": protocol["dataset"]["sha256"],
            "config_sha256": {"A": sha256(CONFIG_A), "B": sha256(config_b)},
            "title": torch.cuda.get_device_name(),
            "pytorch": torch.__version__,
            "tf32": False,
            "cohort_salt": COHORT_SALT,
            "document_split": "validation",
        },
    )
    used = set()
    cache = []
    for pool_index in range(16):
        domain = DOMAINS[pool_index % 2]
        pool, rows, rejections = build_pool(documents[domain], tokenizers, used)
        native = {}
        for key in ORDER:
            captures = _capture_residuals(
                models[key],
                layouts[key],
                pool.models[key],
                pad_token_id=_pad_id(tokenizers[key]),
                device=device,
            )
            native[key] = {site: torch.stack(captures[site], dim=2)[0].cpu() for site in SITES}
            if any(not torch.isfinite(x).all() or x.shape[0] != POOL for x in native[key].values()):
                raise ValueError("invalid captured activation tensor")
        checkpoints = {
            key: replay_pool(state, native, pool.models[ORDER[0]].anchor_document_indices)
            for key, state in replays.items()
        }
        file = args.output / f"pool-{pool_index:02d}.pt"
        torch.save({"native": native, "checkpoints": checkpoints}, file)
        write(
            args.output / f"pool-{pool_index:02d}.json",
            {
                "domain": domain,
                "rows": rows,
                "native_input": pool.to_payload(),
                "alignment_rejections": rejections,
                "tensor_sha256": sha256(file),
            },
        )
        cache.append(native)
        print(f"Pool {pool_index:02d} {domain} anchors={len(rows)}", flush=True)
        if pool_index == 1:
            from aspd.multimodel.cli.report_experiment_c_source_representations import (
                precision_canary,
            )

            write(args.output / "canary.json", precision_canary(cache, device))
            cache.clear()
        elif pool_index > 1:
            cache.clear()
    write(
        args.output / "inference.json",
        {
            "status": "complete",
            "seconds": time.monotonic() - started,
            "pools": 16,
            "anchors": 16 * POOL,
        },
    )


if __name__ == "__main__":
    main()
