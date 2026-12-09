"""Verify materialized corpus evidence and prepare checkpoint-bound C stages."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from aspd.multimodel.cli.experiment_c_confirm import validate_measurement
from aspd.multimodel.cli.experiment_c_olmo_milsub import read, write
from aspd.multimodel.v3.data import HashSplitPolicy, SourceDocument
from aspd.multimodel.v3.experiment_c import (
    BOUNDED_TRAINING_STEPS,
    MILESTONES,
    ORDER,
    ExperimentC,
    digest,
    resource_projection,
    sha256,
)
from aspd.multimodel.v3.experiment_c_admission import (
    EvidenceRef,
    existing_recovery_checkpoint_bytes,
    require_reviewed_ancestor,
    validate_bounded_pilot_lineage,
    validate_corpus_extension,
    validate_preflight_report,
    validate_related_order_pilot,
)
from aspd.multimodel.v3.experiment_c_behavior_gate import validate_gate
from aspd.multimodel.v3.experiment_c_training import manifest_mixed_stream
from aspd.multimodel.v3.olmo2 import load_olmo_tokenizer

MINIMUM_CORPUS = {"general": 90_007_143, "related": 10_000_793}
PREFLIGHT_MINIMUM = 4


def reference(path):
    return {"path": str(path.resolve(strict=True)), "sha256": sha256(path)}


def identity(config, kind):
    return {
        "schema_version": 1,
        "kind": kind,
        "experiment": config.experiment_family,
        "source_revisions": {source.key: source.revision for source in config.models},
        "status": "PASS",
    }


def validate_compiled_streams(config, capacity_path, snapshots, *, prefix_dataset=None):
    corpus = read(capacity_path)
    if corpus["general_revision"] != config.data["dataset_revision"]:
        raise PermissionError("compiled Pile revision differs from the approved source")
    pointers = corpus["candidate_document_streams"]
    refs = {
        key: EvidenceRef.model_validate(
            {field: pointers[key][field] for field in ("path", "sha256")}
        )
        for key in ("general", "related")
    }
    minimum = MINIMUM_CORPUS
    initial_refs = refs
    if prefix_dataset is not None:
        ceiling = MILESTONES[-1] * 8192
        minimum = {"general": ceiling - ceiling // 10, "related": ceiling // 10}
        initial_refs = {
            domain: EvidenceRef.model_validate(prefix_dataset[f"{domain}_stream"])
            for domain in refs
        }
        preserved = corpus["preserved_corpus_prefix"]
        if preserved["accepted_train_anchors"] != prefix_dataset["aligned_train_anchors"] or any(
            preserved["streams"][domain]["sha256"] != base.sha256
            or preserved["streams"][domain]["bytes"] != base.path.stat().st_size
            for domain, base in initial_refs.items()
        ):
            raise PermissionError("extension does not identify the admitted corpus prefix")
    seen = set()
    counts = dict.fromkeys(refs, 0)
    docs = dict.fromkeys(refs, 0)
    data = config.data
    split_policy = HashSplitPolicy(
        data["split_modulus"],
        frozenset(data["validation_buckets"]),
        frozenset(data["test_buckets"]),
        data["split_seed"],
    )
    for domain, artifact in refs.items():
        with artifact.path.open("rb") as handle:
            observed = hashlib.sha256()
            for raw in handle:
                observed.update(raw)
                row = json.loads(raw)
                text_hash = hashlib.sha256(row["text"].encode()).hexdigest()
                document = SourceDocument(text_hash, row["source_group"], row["text"], row["id"])
                if (
                    row["content_sha256"] != text_hash
                    or text_hash in seen
                    or row["domain"] != domain
                    or row["split"] != split_policy.split(document)
                    or not 0 < row["accepted_anchors"] <= config.data["sequence_length"]
                    or not row["source_uri"]
                    or not row["license"]
                ):
                    raise ValueError(f"invalid or duplicate compiled document in {domain}")
                seen.add(text_hash)
                docs[domain] += 1
                if row["split"] == "train":
                    counts[domain] += row["accepted_anchors"]
        if (
            observed.hexdigest() != artifact.sha256
            or counts[domain] != corpus["accepted_train_anchors"][domain]
        ):
            raise PermissionError(f"{domain} compiled manifest checksum or count mismatch")
        if counts[domain] < minimum[domain]:
            raise PermissionError(
                f"{domain} train-anchor capacity {counts[domain]} < {minimum[domain]}"
            )
    tokenizers = {key: load_olmo_tokenizer(snapshots / key) for key in ORDER}
    revisions = {source.key: source.revision for source in config.models}
    with TemporaryDirectory(prefix="aspd-c-500-corpus-") as root:
        stream = manifest_mixed_stream(
            config,
            Path(root),
            initial_refs["general"],
            initial_refs["related"],
            tokenizers,
            revisions,
        )
        try:
            # Candidate order is the immutable file order. Capture the first
            # boundary at which both streams have partially consumed documents.
            for pool_number in range(1, 9):
                stream.next_pool()
                cursor = stream.state_dict()
                if cursor["general"]["pending"] and cursor["related"]["pending"]:
                    prefix = pool_number
                    break
            else:
                raise PermissionError("could not exercise exact pending-document replay")
            expected = [digest(stream.next_pool().to_payload()) for _ in range(4)]
            if prefix_dataset is not None:
                stream.close()
                stream = manifest_mixed_stream(
                    config,
                    Path(root),
                    refs["general"],
                    refs["related"],
                    tokenizers,
                    revisions,
                    prefix_dataset=prefix_dataset,
                )
            stream.load_state_dict(cursor)
            replayed = [digest(stream.next_pool().to_payload()) for _ in range(4)]
            if expected != replayed:
                raise PermissionError("mixed stream replay differs on the compiled corpus")
        finally:
            stream.close()
    return refs, counts, docs, {"saved_after_pools": prefix, "replayed_pool_sha256": replayed}


def prepare_static(config, args):
    prefix_dataset = None
    lineage = None
    source_manifest = args.output / "related_sources.json"
    if args.previous_static:
        previous = read(args.previous_static)
        old_dataset = EvidenceRef.model_validate(previous["dataset"])
        old_alignment = EvidenceRef.model_validate(previous["alignment"])
        prefix_dataset = old_dataset.load()
        prefix_alignment = old_alignment.load()
        if (
            not all(
                record.get(key) == value
                for record, kind in ((prefix_dataset, "dataset"), (prefix_alignment, "alignment"))
                for key, value in identity(config, kind).items()
            )
            or prefix_alignment["dataset_sha256"] != old_dataset.sha256
        ):
            raise PermissionError("admitted corpus and alignment identities changed")
        source_manifest = Path(prefix_dataset["related_source_manifest"])
        EvidenceRef(
            path=source_manifest, sha256=prefix_dataset["related_source_manifest_sha256"]
        ).load()
        lineage = {
            "prior_dataset": old_dataset.model_dump(mode="json"),
            "prior_alignment": old_alignment.model_dump(mode="json"),
        }
    if Path(config.data["related_source_manifest"] or "").resolve() != source_manifest.resolve():
        raise PermissionError("config must pin the real corpus source manifest output")
    summary = read(args.review)
    c1_ref = EvidenceRef.model_validate(summary["c1"]["raw_evidence"])
    validate_measurement(c1_ref.load(), config.selected_layers)
    validate_gate(summary["c0"], {source.key: source.revision for source in config.models})
    for source in config.models:
        source.verify_payload(args.snapshots / source.key)
    streams, counts, documents, replay = validate_compiled_streams(
        config, args.capacity, args.snapshots, prefix_dataset=prefix_dataset
    )
    compiled = read(args.capacity)
    args.output.mkdir(parents=True, exist_ok=False)
    if lineage is None:
        write(
            source_manifest,
            {
                **identity(config, "related_sources"),
                "sources": [
                    {
                        "dataset": config.data["dataset_id"],
                        "revision": config.data["dataset_revision"],
                    },
                    *compiled["supplemental_inputs"],
                ],
            },
        )
    dataset_manifest = args.output / "dataset.json"
    write(
        dataset_manifest,
        {
            **identity(config, "dataset"),
            "general_dataset_revision": config.data["dataset_revision"],
            "aligned_train_anchors": counts,
            "documents": documents,
            "deduplication_verified": True,
            "split_leakage_verified": True,
            "related_source_manifest": str(source_manifest),
            "related_source_manifest_sha256": sha256(source_manifest),
            "general_stream": streams["general"].model_dump(mode="json"),
            "related_stream": streams["related"].model_dump(mode="json"),
            "capacity_measurement": reference(args.capacity),
            **({"corpus_extension": lineage} if lineage is not None else {}),
            **(
                {"related_order_pilot": compiled["related_order_pilot"]}
                if "related_order_pilot" in compiled else {}
            ),
        },
    )
    alignment = args.output / "alignment.json"
    write(
        alignment,
        {
            **identity(config, "alignment"),
            "dataset_sha256": sha256(dataset_manifest),
            "policy": "exact_canonical_prefix_intersection",
            "future_token_leakage": False,
            "pending_document_resume_verified": True,
            "ordered_replay": replay,
            **({"extension_prefix_replay_verified": True} if lineage is not None else {}),
            "tokenizer_sha256": {
                source.key: sha256(args.snapshots / source.key / "tokenizer.json")
                for source in config.models
            },
        },
    )
    sources = args.output / "source_verification.json"
    write(
        sources,
        {
            **identity(config, "source_verification"),
            "snapshots": str(args.snapshots),
            "weights": {source.key: source.weight_sha256 for source in config.models},
        },
    )
    c0 = args.output / "c0.json"
    write(c0, summary["c0"])
    write(
        args.output / "static_evidence.json",
        {
            "source_verification": reference(sources),
            "dataset": reference(dataset_manifest),
            "alignment": reference(alignment),
            "c0": reference(c0),
            "c1": c1_ref.model_dump(mode="json"),
        },
    )


def prepare_stage(config, args):
    evidence = read(args.static)
    if set(evidence) != {"source_verification", "dataset", "alignment", "c0", "c1"}:
        raise PermissionError("static evidence must have the measured experiment identity")
    checkpoint = None
    occupied_bytes = 0
    predecessor = None
    if args.preflight_report:
        report = read(args.preflight_report)
        if args.steps != BOUNDED_TRAINING_STEPS:
            raise PermissionError("the bounded continuation requires a passing preflight")
        validate_preflight_report(report)
        checkpoint = verify_checkpoint(report, report["optimizer_steps"])
        head = report["git_sha"]
        if args.auxk_runtime_canary is not None:
            head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
            require_reviewed_ancestor(report["git_sha"], head)
        predecessor = {
            "stage": "preflight",
            "reviewed_git_sha": head,
            "stage_report": reference(args.preflight_report),
        }
    elif args.predecessor_report:
        if args.steps not in MILESTONES:
            raise PermissionError("continuation must target an approved optimizer milestone")
        report = read(args.predecessor_report)
        prior_index = MILESTONES.index(args.steps) - 1
        expected_steps = MILESTONES[prior_index] if prior_index >= 0 else BOUNDED_TRAINING_STEPS
        checkpoint = verify_checkpoint(report, expected_steps)
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        predecessor = {
            "stage": "bounded_pilot"
            if prior_index < 0
            else "pilot"
            if prior_index == 0
            else "production",
            "reviewed_git_sha": head,
            "stage_report": reference(args.predecessor_report),
        }
        if prior_index < 0:
            if args.original_preflight is None:
                raise PermissionError("the bounded pilot requires its verified preflight report")
            predecessor["original_preflight"] = reference(args.original_preflight)
            if args.early_auxk_runtime_canary is not None:
                predecessor["early_auxk_runtime_canary"] = reference(args.early_auxk_runtime_canary)
            validate_bounded_pilot_lineage(predecessor, report, git_sha=head)
        else:
            if report["mode"] != ("pilot" if prior_index == 0 else "main"):
                raise PermissionError("milestone predecessor has the wrong execution mode")
            if report["git_sha"] != head:
                dataset = EvidenceRef.model_validate(evidence["dataset"]).load()
                alignment = EvidenceRef.model_validate(evidence["alignment"]).load()
                extension = validate_corpus_extension(config, dataset, alignment)
                if (
                    args.steps != MILESTONES[-2]
                    or extension is None
                    or report["dataset_manifest_sha256"] != extension[0].sha256
                ):
                    raise PermissionError("milestone predecessor has the wrong execution identity")
                require_reviewed_ancestor(report["git_sha"], head)
    elif not PREFLIGHT_MINIMUM <= args.steps <= 20:
        raise PermissionError("a preflight cannot exceed 20 steps")
    if args.original_preflight and (predecessor is None or predecessor["stage"] != "bounded_pilot"):
        raise PermissionError("original preflight evidence is only for resuming the bounded pilot")
    if args.early_auxk_runtime_canary and (predecessor is None or predecessor["stage"] != "bounded_pilot"):
        raise PermissionError("early AuxK lineage is only for resuming the bounded pilot")
    if args.auxk_runtime_canary is not None:
        if predecessor is None or (args.steps not in MILESTONES and not args.preflight_report):
            raise PermissionError("the AuxK backend canary applies only to a milestone continuation")
        predecessor["auxk_runtime_canary"] = reference(args.auxk_runtime_canary)
    if args.project_storage_ceiling_bytes is not None and args.steps not in MILESTONES[1:]:
        dataset = EvidenceRef.model_validate(evidence["dataset"]).load()
        stage = "preflight" if args.steps <= 20 else "pilot"
        if not validate_related_order_pilot(dataset, stage=stage, steps=args.steps):
            raise PermissionError("storage exception requires an explicitly scoped pilot")
    if checkpoint is not None:
        occupied_bytes = existing_recovery_checkpoint_bytes(config, checkpoint)
    roots = [
        str(Path(root).resolve(strict=True)) for root in config.runtime["project_storage_roots"]
    ]
    measured = subprocess.check_output(["du", "-x", "-s", "-c", "-B1", *roots], text=True)
    total = measured.strip().splitlines()[-1].split()
    if total[1:] != ["total"]:
        raise RuntimeError("usage scan lacks a project total")
    plan = resource_projection(
        config,
        used_bytes=int(total[0]),
        exposures=args.steps * 8192,
        source_payloads_in_baseline=True,
        staging_slots=1,
        filesystem_free_bytes=shutil.disk_usage(roots[0]).free,
        existing_recovery_checkpoint_bytes=occupied_bytes,
        project_storage_ceiling_bytes=args.project_storage_ceiling_bytes,
    )
    if not plan["storage_projection_qualifies"]:
        raise PermissionError("live stage storage exceeds the project ceiling")
    args.output.mkdir(parents=True, exist_ok=False)
    storage = args.output / "storage.json"
    write(
        storage,
        {
            **identity(config, "storage"),
            **plan,
            "project_root": roots[0],
            "project_storage_roots": roots,
            "measured_at": datetime.now(UTC).isoformat(),
            "authorized_exposures": args.steps * 8192,
        },
    )
    evidence["storage"] = reference(storage)
    if checkpoint is not None and predecessor is not None:
        executed = args.output / "predecessor.json"
        write(
            executed,
            {
                **identity(config, "predecessor"),
                **predecessor,
                "completed_steps": report["optimizer_steps"],
                "scientific_configuration_sha256": config.fingerprint(),
                "checkpoint_manifest": reference(checkpoint / "manifest.json"),
            },
        )
        evidence["predecessor"] = reference(executed)
    write(args.output / "evidence.json", evidence)


def verify_checkpoint(report, steps, *, expected_status="PASS"):
    checkpoint = Path(report["checkpoint_path"])
    manifest = checkpoint / "manifest.json"
    metadata = read(manifest)
    if (
        report["status"] != expected_status
        or report["optimizer_steps"] != steps
        or report["accepted_exposures"] != steps * 8192
        or report["experiment_c_final_accounting"]
        != {
            "accepted_exposures": steps * 8192,
            "unique_anchors": steps * 8192,
            "repeated_exposures": 0,
        }
        or metadata["status"] != "COMPLETE"
        or metadata["step"] != steps
        or read(checkpoint / "COMPLETE")["manifest_sha256"] != sha256(manifest)
    ):
        raise PermissionError("run report or recovery checkpoint does not match the expected step")
    return checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    action = parser.add_subparsers(dest="action", required=True)
    static = action.add_parser("qualify-corpus")
    for field in ("snapshots", "capacity", "review", "output"):
        static.add_argument(f"--{field}", type=Path, required=True)
    static.add_argument("--previous-static", type=Path)
    stage = action.add_parser("stage-evidence")
    stage.add_argument("--static", type=Path, required=True)
    stage.add_argument("--output", type=Path, required=True)
    stage.add_argument("--steps", type=int, required=True)
    predecessor = stage.add_mutually_exclusive_group()
    predecessor.add_argument("--preflight-report", type=Path)
    predecessor.add_argument("--predecessor-report", type=Path)
    stage.add_argument("--original-preflight", type=Path)
    stage.add_argument("--auxk-runtime-canary", type=Path)
    stage.add_argument("--early-auxk-runtime-canary", type=Path)
    stage.add_argument("--project-storage-ceiling-bytes", type=int)
    complete = action.add_parser("verify-completion")
    complete.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    config = ExperimentC.load(args.config)
    if args.action == "verify-completion":
        report = read(args.report)
        if report["mode"] != "pilot" or report["config_fingerprint"] != config.fingerprint():
            raise PermissionError("bounded completion has the wrong stage or configuration")
        print(verify_checkpoint(report, BOUNDED_TRAINING_STEPS))
        return
    args.output = args.output.resolve()
    if args.action == "qualify-corpus":
        args.snapshots = args.snapshots.resolve(strict=True)
        prepare_static(config, args)
    else:
        prepare_stage(config, args)


if __name__ == "__main__":
    main()
