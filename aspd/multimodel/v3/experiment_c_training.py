"""Adapt the existing v3.1 model-owned trainer to Experiment C's sources and streams."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

from aspd.multimodel.v3.data import HashSplitPolicy
from aspd.multimodel.v3.experiment_c import ORDER, ExperimentC
from aspd.multimodel.v3.experiment_c_admission import EvidenceRef, validate_corpus_extension
from aspd.multimodel.v3.experiment_c_data import MixedAnchorStream
from aspd.multimodel.v3.olmo2 import (
    load_frozen_olmo,
    load_olmo_tokenizer,
    normalize_config,
    olmo_layout,
)
from aspd.multimodel.v3.production_stream import PileAlignedAnchorStream


def read(path):
    return json.loads(Path(path).read_bytes())


class ManifestDocuments:
    """Ordered stream through pre-audited JSONL documents with byte-cursor resume."""

    def __init__(self, path, identity):
        self.path = path
        self.identity = identity
        self.offset = 0

    @classmethod
    def from_evidence(cls, ref: EvidenceRef, prefix: EvidenceRef | None = None):
        """Verify a complete stream and optionally preserve its original cursor identity."""
        with ref.path.open("rb") as stream:
            if prefix is None:
                observed = hashlib.file_digest(stream, "sha256").hexdigest()
            else:
                prefix_bytes = prefix.path.stat().st_size
                if not 0 < prefix_bytes < ref.path.stat().st_size:
                    raise PermissionError("corpus extension must append to a nonempty prefix")
                digest = hashlib.sha256()
                remaining = prefix_bytes
                while remaining and (chunk := stream.read(min(remaining, 1024**2))):
                    digest.update(chunk)
                    remaining -= len(chunk)
                if remaining or not chunk.endswith(b"\n") or digest.hexdigest() != prefix.sha256:
                    raise PermissionError("extended corpus does not preserve the verified prefix")
                while chunk := stream.read(1024**2):
                    digest.update(chunk)
                observed = digest.hexdigest()
        if observed != ref.sha256:
            raise PermissionError(f"corpus stream has an invalid digest: {ref.path.name}")
        return cls(ref.path, prefix.sha256 if prefix is not None else ref.sha256)

    def __iter__(self):
        with self.path.open("rb") as source:
            source.seek(self.offset)
            while line := source.readline():
                self.offset = source.tell()
                row = json.loads(line)
                yield {
                    "text": row["text"],
                    "meta": {
                        "pile_set_name": row.get("source_group", row["source_uri"]),
                        **{key: row[key] for key in ("parent_document_sha256", "split") if key in row},
                    },
                }

    def state_dict(self):
        return {"identity": self.identity, "offset": self.offset}

    def load_state_dict(self, state):
        offset = state["offset"]
        if state["identity"] != self.identity or not 0 <= offset <= self.path.stat().st_size:
            raise ValueError("invalid related-document cursor")
        if offset:
            with self.path.open("rb") as source:
                source.seek(offset - 1)
                if source.read(1) != b"\n":
                    raise ValueError("related-document cursor must be at a JSONL boundary")
        self.offset = offset


class TrainingBridge:
    def __init__(self, path, args, git_sha):
        self.spec = spec = ExperimentC.load(path)
        if args.strategy != "model_owned" or args.skip_checkpoint:
            raise PermissionError("Experiment C requires checkpointed two-rank model ownership")
        if not args.experiment_c_authorization or not args.experiment_c_evidence:
            raise PermissionError(
                "Experiment C requires researcher authorization and measured evidence"
            )
        stage = {"preflight": "preflight", "pilot": "pilot", "main": "production"}.get(args.mode)
        if stage is None:
            raise PermissionError("unsupported Experiment C training stage")
        self.evidence = evidence = read(args.experiment_c_evidence)
        spec.training_admission(
            stage,
            read(args.experiment_c_authorization),
            git_sha=git_sha,
            config_sha=spec.fingerprint(),
            evidence=evidence,
            steps=args.max_steps,
        )
        self.dataset = EvidenceRef.model_validate(evidence["dataset"]).load()
        self.alignment = EvidenceRef.model_validate(evidence["alignment"]).load()
        extension = validate_corpus_extension(spec, self.dataset, self.alignment)
        self.prefix_dataset = extension[0].load() if extension is not None else None
        self.ledger_dataset_sha256 = (
            extension[0].sha256 if extension is not None else evidence["dataset"]["sha256"]
        )
        self.predecessor_dataset_sha256 = evidence["dataset"]["sha256"]
        self.storage = EvidenceRef.model_validate(evidence["storage"]).load()
        source = EvidenceRef.model_validate(evidence["source_verification"]).load()
        self.snapshots = Path(source["snapshots"])
        self.general_ref = EvidenceRef.model_validate(self.dataset["general_stream"])
        self.related_ref = EvidenceRef.model_validate(self.dataset["related_stream"])
        self.output_root = Path(spec.runtime["output_root"])
        if (
            args.run_dir.parent.resolve() != self.output_root.resolve()
            or not args.run_dir.name.startswith("job_")
        ):
            raise PermissionError("Experiment C requires a dedicated job output directory")
        if not self.output_root.resolve().is_relative_to(
            Path(self.storage["project_root"]).resolve()
        ):
            raise PermissionError("Experiment C output must be inside the admitted project root")
        if args.run_dir.exists():
            raise PermissionError(
                "resume from an immutable checkpoint into a new Experiment C namespace"
            )
        self.predecessor = None
        self.auxk_canary_sha256 = None
        if stage == "preflight":
            if args.resume_checkpoint is not None:
                raise PermissionError("fresh Experiment C preflight cannot resume checkpoints")
        else:
            prior = EvidenceRef.model_validate(evidence["predecessor"]).load()
            if "auxk_runtime_canary" in prior:
                self.auxk_canary_sha256 = prior["auxk_runtime_canary"]["sha256"]
            checkpoint = EvidenceRef.model_validate(prior["checkpoint_manifest"])
            if (
                args.resume_checkpoint is None
                or args.resume_checkpoint.resolve() != checkpoint.path.parent.resolve()
            ):
                raise PermissionError(
                    "continuation must resume the researcher-approved predecessor"
                )
            self.predecessor = (checkpoint.path.parent, checkpoint.sha256)
            self.predecessor_dataset_sha256 = checkpoint.load()["dataset_manifest_sha256"]
        conf = dict(spec.runtime)
        conf["preflight_evidence"] = str(args.run_dir / "preflight_report.json")
        layer_count = spec.architecture["selected_layers_per_model"]
        model_count = len(spec.models)
        monitoring = {
            **spec.monitoring,
            "expected_gate_groups": 2 * model_count,
            "expected_activation_fvu_metrics": 2 * model_count * layer_count,
            "expected_internal_fvu_metrics": 7 * model_count * layer_count,
            "expected_gradient_reports": spec.runtime["world_size"],
        }
        self.config = SimpleNamespace(
            experiment_family=spec.experiment_family,
            architecture=SimpleNamespace(**spec.architecture),
            optimization=spec.optimization,
            objective=spec.objective,
            data=SimpleNamespace(**spec.data),
            monitoring=SimpleNamespace(**monitoring),
            runtime=SimpleNamespace(**conf),
            fingerprint=spec.fingerprint,
            models=[
                SimpleNamespace(
                    key=model.key, revision=model.revision, selected_layers=spec.selected_layers
                )
                for model in spec.models
            ],
        )

    def verify_initial_storage(self):
        from aspd.multimodel.v3.experiment_c import resource_projection

        evidence = self.storage
        plan = resource_projection(
            self.spec,
            used_bytes=evidence["baseline_project_bytes"],
            exposures=evidence["authorized_exposures"],
            source_payloads_in_baseline=True,
            staging_slots=1,
            existing_recovery_checkpoint_bytes=evidence.get(
                "existing_recovery_checkpoint_bytes", 0
            ),
            project_storage_ceiling_bytes=evidence["project_ceiling_bytes"],
        )
        fields = ("project_peak_estimate_bytes", "one_full_checkpoint_estimate_bytes")
        if any(plan[key] != evidence[key] for key in fields):
            raise PermissionError(
                "Experiment C storage evidence does not match the frozen projection"
            )
        growth = plan["project_peak_estimate_bytes"] - evidence["baseline_project_bytes"]
        return self.storage_ready(growth - plan["free_space_safety_reserve_bytes"])

    def storage_ready(self, checkpoint_bytes):
        root = Path(self.storage["project_root"])
        roots = tuple(
            dict.fromkeys(
                Path(path).resolve(strict=True)
                for path in self.spec.runtime["project_storage_roots"]
            )
        )
        output = (
            subprocess.check_output(
                ["du", "-x", "-s", "-c", "-B1", *map(str, roots)],
                text=True,
            )
            .splitlines()[-1]
            .split()
        )
        if output[1:] != ["total"]:
            raise PermissionError("project storage could not be verified")
        used = int(output[0])
        projected = used + checkpoint_bytes + 16 * 1024**3
        free_after = shutil.disk_usage(root).free - checkpoint_bytes
        return {
            "ready": projected <= self.storage["project_ceiling_bytes"]
            and free_after >= self.spec.monitoring["storage_reserve_bytes"],
            "project_used_bytes": used,
            "next_checkpoint_bytes": checkpoint_bytes,
            "project_peak_bytes": projected,
            "project_storage_ceiling_bytes": self.storage["project_ceiling_bytes"],
            "filesystem_remaining_bytes": free_after,
        }

    def layouts(self):
        return {
            source.key: olmo_layout(
                source.key,
                source.model_id,
                source.revision,
                normalize_config(read(self.snapshots / source.key / "config.json")),
                self.spec.selected_layers,
            )
            for source in self.spec.models
        }

    def load_sources(self, rank, registry, device):
        key = ORDER[rank]
        config = normalize_config(read(self.snapshots / key / "config.json"))
        tokenizer = load_olmo_tokenizer(self.snapshots / key)
        loaded = load_frozen_olmo(self.snapshots / key, registry[key], config, device=str(device))
        alignment = (
            None
            if rank
            else {
                model: tokenizer if model == key else load_olmo_tokenizer(self.snapshots / model)
                for model in ORDER
            }
        )
        return key, tokenizer, SimpleNamespace(forward_model=loaded), alignment

    def mixed_stream(self, run_dir, registry, tokenizers):
        return manifest_mixed_stream(
            self.spec,
            run_dir,
            self.general_ref,
            self.related_ref,
            tokenizers,
            {key: registry[key].tokenizer_revision for key in ORDER},
            prefix_dataset=self.prefix_dataset,
        )


def manifest_mixed_stream(
    spec,
    run_dir,
    general_ref,
    related_ref,
    tokenizers,
    revisions,
    *,
    prefix_dataset=None,
    target_split="train",
    alignment_order=ORDER,
    related_dataset_id="experiment-c-related",
):
    """Consume the exact, screened ordered corpus that supplied the capacity evidence."""
    refs = {"general": general_ref, "related": related_ref}
    documents = {
        domain: ManifestDocuments.from_evidence(
            ref,
            EvidenceRef.model_validate(prefix_dataset[f"{domain}_stream"])
            if prefix_dataset is not None
            else None,
        )
        for domain, ref in refs.items()
    }
    data = spec.data
    common = {
        "tokenizers": tokenizers,
        "tokenizer_revisions": revisions,
        "split_policy": HashSplitPolicy(
            data["split_modulus"],
            frozenset(data["validation_buckets"]),
            frozenset(data["test_buckets"]),
            data["split_seed"],
        ),
        "sequence_length": data["sequence_length"],
        "model_order": alignment_order,
        "canonical_text_policy": data["canonical_text_policy"],
        "target_split": target_split,
    }
    general = PileAlignedAnchorStream(
        dataset=documents["general"],
        dataset_id=data["dataset_id"],
        dataset_revision=f"{data['dataset_revision']}:{documents['general'].identity}",
        dedup_path=run_dir / "stream_dedup.sqlite",
        **common,
    )
    related = PileAlignedAnchorStream(
        dataset=documents["related"],
        dataset_id=related_dataset_id,
        dataset_revision=documents["related"].identity,
        dedup_path=run_dir / "stream_dedup_related.sqlite",
        use_parent_document_splits=related_dataset_id == "experiment-d-medical",
        **common,
    )
    return MixedAnchorStream(general, related, alignment_order=alignment_order)


def finalize_model_only(owner, checkpoint, output_root, *, step, source_keys=ORDER):
    """Write one CPU model-only shard per owner and publish verified metadata atomically."""
    import os

    import torch
    import torch.distributed as dist

    from aspd.multimodel.v3.experiment_c import sha256

    rank = dist.get_rank()
    root = output_root / "model_only"
    final = root / f"step-{step:09d}"
    staging = root / f".step-{step:09d}.incomplete"
    marker = read(checkpoint / "COMPLETE")
    manifest_sha = sha256(checkpoint / "manifest.json")
    if marker["manifest_sha256"] != manifest_sha:
        raise ValueError("model-only export requires an immutable complete source checkpoint")
    if rank == 0:
        root.mkdir(parents=True, exist_ok=True)
        if final.exists():
            raise FileExistsError(final)
        staging.mkdir()
    dist.barrier()
    shard = staging / f"{source_keys[rank]}.pt"
    with shard.open("xb") as handle:
        torch.save({key: value.detach().cpu() for key, value in owner.state_dict().items()}, handle)
        handle.flush()
        os.fsync(handle.fileno())
    torch.load(shard, map_location="meta", weights_only=True, mmap=True)
    local = {"file": shard.name, "bytes": shard.stat().st_size, "sha256": sha256(shard)}
    parts = [None] * len(source_keys)
    dist.all_gather_object(parts, local)
    if rank == 0:
        manifest = staging / "manifest.json"
        for name, record in (
            (manifest, {"step": step, "checkpoint_manifest_sha256": manifest_sha, "shards": parts}),
            (staging / "COMPLETE", None),
        ):
            data = record if record is not None else {"manifest_sha256": sha256(manifest)}
            with name.open("x") as stream:
                json.dump(data, stream, sort_keys=True)
                stream.flush()
                os.fsync(stream.fileno())
        os.replace(staging, final)
        descriptor = os.open(root, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    dist.barrier()
