"""Validate Experiment C prerequisites from their digest-bound evidence files."""

from __future__ import annotations

import hashlib
import json
import math
import re
import stat
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from aspd.multimodel.v3.experiment_c import BOUNDED_TRAINING_STEPS, MILESTONES, ORDER, sha256

EARLY_AUXK_PROBE_DEAD_FEATURES = 2719


class EvidenceRef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: Path
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    def load(self) -> dict:
        if not self.path.is_absolute() or not self.path.is_file():
            raise PermissionError("evidence requires an existing absolute path")
        if sha256(self.path) != self.sha256:
            raise PermissionError(f"evidence SHA-256 mismatch for {self.path.name}")
        content = json.loads(self.path.read_bytes())
        if not isinstance(content, dict):
            raise PermissionError("expected a JSON object in evidence")
        return content


def existing_recovery_checkpoint_bytes(config, checkpoint: Path) -> int:
    """Measure one complete checkpoint already included in the live project usage."""
    project = Path(config.runtime["project_storage_roots"][0]).resolve(strict=True)
    job_root = Path(config.runtime["output_root"]).resolve(strict=True)
    if (
        checkpoint.resolve(strict=True) != checkpoint
        or not checkpoint.is_relative_to(job_root)
        or not job_root.is_relative_to(project)
    ):
        raise PermissionError("recovery slot is outside the measured project output root")
    device = project.stat().st_dev
    root_entry = checkpoint.stat()
    if root_entry.st_dev != device or not stat.S_ISDIR(root_entry.st_mode):
        raise PermissionError("recovery slot must be a local checkpoint directory")
    total = root_entry.st_blocks * 512
    for path in checkpoint.rglob("*"):
        entry = path.lstat()
        if entry.st_dev != device or (
            not stat.S_ISDIR(entry.st_mode)
            and (not stat.S_ISREG(entry.st_mode) or entry.st_nlink != 1)
        ):
            raise PermissionError("recovery slot must contain only dedicated local files")
        total += entry.st_blocks * 512
    return total


def validate_preflight_report(report: dict) -> None:
    if (
        report["status"] != "PASS"
        or report["mode"] != "preflight"
        or not 4 <= report["optimizer_steps"] <= 20
        or report["uninterrupted_vs_resumed_next_update"] != "BITWISE_EXACT"
        or report["checkpoint_parameter_and_adam_restore_probe"] != "PASS"
        or report["dcp_save_reload_resume_update"] != "PASS"
    ):
        raise PermissionError("engineering preflight did not verify exact recovery and replay")


def require_reviewed_ancestor(prior_commit, git_sha) -> None:
    if not all(re.fullmatch(r"[0-9a-f]{40}", commit) for commit in (prior_commit, git_sha)) or (
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", prior_commit, git_sha],
            capture_output=True,
            check=False,
        ).returncode
        != 0
    ):
        raise PermissionError("predecessor commit is not an ancestor of the reviewed successor")


def validate_bounded_pilot_lineage(previous, stage_report, *, git_sha, model_order=ORDER):
    """Bind a completed bounded pilot to its exact-resume preflight and successor commit."""
    preflight = EvidenceRef.model_validate(previous["original_preflight"]).load()
    validate_preflight_report(preflight)
    early = previous.get("early_auxk_runtime_canary")
    if early is not None:
        canary = EvidenceRef.model_validate(early)
        checkpoint_manifest = (
            json.dumps(preflight["checkpoint_manifest"], sort_keys=True, indent=2, allow_nan=False)
            + "\n"
        )
        validate_auxk_runtime_canary(
            canary,
            {"checkpoint_manifest": {"sha256": hashlib.sha256(checkpoint_manifest.encode()).hexdigest()}},
            preflight,
            initial=True,
            early_step=preflight["optimizer_steps"],
            model_order=model_order,
        )
        runtime = dict(stage_report["runtime"])
        if (
            runtime.pop("auxk_backend", None) != "dense_fp32_indexed_gradients"
            or runtime.pop("auxk_canary_sha256", None) != canary.sha256
            or stage_report.get("experiment_c_auxk_canary_sha256") != canary.sha256
            or runtime != preflight["runtime"]
        ):
            raise PermissionError("bounded pilot changed runtime beyond the qualified early AuxK backend")
        require_reviewed_ancestor(preflight["git_sha"], stage_report["git_sha"])
    if (
        stage_report["mode"] != "pilot"
        or stage_report["optimizer_steps"] != BOUNDED_TRAINING_STEPS
        or stage_report["external_resume_checkpoint"] != preflight["checkpoint_path"]
        or any(
            preflight[key] != stage_report[key]
            for key in (
                "config_fingerprint",
                "dataset_manifest_sha256",
                "alignment_manifest_sha256",
                "model_revisions",
            )
        )
        or (
            early is None
            and any(preflight[key] != stage_report[key] for key in ("git_sha", "runtime_fingerprint"))
        )
    ):
        raise PermissionError("bounded pilot is not linked to the verified preflight and successor")
    require_reviewed_ancestor(stage_report["git_sha"], git_sha)


def validate_auxk_runtime_canary(
    ref, predecessor, stage_report, *, initial, early_step=None, model_order=ORDER,
):
    """Require real-pool loss and gradient parity before changing AuxK execution."""
    evidence = ref.load()
    pools = evidence["pools"]
    if (
        evidence["status"] != "PASS"
        or evidence["scope"] != (
            "native_pool_auxk_fp32_parity_without_adam" if early_step is None
            else "preflight_native_pool_auxk_fp32_parity_with_probe_dead_mask"
        )
        or evidence["split"] != "validation"
        or evidence["optimizer_steps"] != (BOUNDED_TRAINING_STEPS if early_step is None else early_step)
        or evidence["unique_validation_anchors"] != 2048
        or len(pools) != 1
        or (
            initial
            and evidence["checkpoint_manifest_sha256"] != predecessor["checkpoint_manifest"]["sha256"]
        )
        or (
            initial
            and evidence["dataset_manifest_sha256"] != stage_report["dataset_manifest_sha256"]
        )
        or (
            not initial and stage_report.get("experiment_c_auxk_canary_sha256") != ref.sha256
        )
    ):
        raise PermissionError("AuxK runtime evidence is stale or incompatible")
    validate_auxk_backend_measurements(
        pools[0]["models"], model_order=model_order,
        probe_dead_count=EARLY_AUXK_PROBE_DEAD_FEATURES if early_step is not None else None,
    )


def auxk_memory_improved(backends, *, isolated=False):
    indexed, dense = backends["indexed"], backends["dense_fp32"]
    indexed_total = indexed["peak_allocated_bytes_without_adam"]
    dense_total = dense["peak_allocated_bytes_without_adam"]
    if not isolated:
        return 0 < dense_total < indexed_total
    indexed_only = indexed.get("auxk_peak_extra_bytes_by_bank", {})
    dense_only = dense.get("auxk_peak_extra_bytes_by_bank", {})
    return (
        0 < dense_total <= indexed_total
        and set(indexed_only) == set(dense_only) == {"pre", "mid"}
        and all(
            type(dense_only[site]) is int and type(indexed_only[site]) is int
            and 0 < dense_only[site] < indexed_only[site] <= indexed_total
            and dense_only[site] <= dense_total
            for site in ("pre", "mid")
        )
    )


def validate_auxk_backend_measurements(
    models, *, model_order, probe_dead_count=None, isolated_memory=False,
):
    """Apply the same measured loss, gradient and memory checks to both model owners."""
    if [model["model"] for model in models] != list(model_order):
        raise PermissionError("AuxK canary did not measure both model owners")
    for model in models:
        backends = model["backends"]
        indexed = backends["indexed"]
        losses = model["loss_relative_errors"]
        gradients = model["parameter_gradient_relative_errors"]
        if (
            model["passes"] is not True
            or (
                probe_dead_count is not None
                and model.get("dead_features") != dict.fromkeys(("pre", "mid"), probe_dead_count)
            )
            or indexed["losses"]["auxk"] <= 0
            or not auxk_memory_improved(backends, isolated=isolated_memory)
            or not {"activation", "auxk", "internal", "total"}.issubset(losses)
            or not all(math.isfinite(x) and 0 <= x <= 1e-5 for x in losses.values())
            or not all(
                any(name.startswith(prefix) for name in gradients)
                for prefix in ("activation_banks.", "shared_encoders.", "local_encoders.")
            )
            or not all(
                math.isfinite(x)
                and 0 <= x <= (1e-5 if name.startswith("activation_banks.") else 5e-3)
                for name, x in gradients.items()
            )
        ):
            raise PermissionError("AuxK canary did not verify loss, gradients and memory")


def validate_corpus_extension(config, dataset, alignment):
    extension = dataset.get("corpus_extension")
    if extension is None:
        return None
    if set(extension) != {"prior_dataset", "prior_alignment"}:
        raise PermissionError("invalid append-only corpus lineage")
    prior_dataset_ref = EvidenceRef.model_validate(extension["prior_dataset"])
    prior_alignment_ref = EvidenceRef.model_validate(extension["prior_alignment"])
    prior_dataset = prior_dataset_ref.load()
    prior_alignment = prior_alignment_ref.load()
    if (
        prior_dataset.get("corpus_extension") is not None
        or prior_dataset.get("related_order_pilot") is not None
        or not all(
            record.get("kind") == kind
            and record.get("experiment") == config.experiment_family
            and record.get("status") == "PASS"
            and record.get("source_revisions") == dataset["source_revisions"]
            for record, kind in ((prior_dataset, "dataset"), (prior_alignment, "alignment"))
        )
        or prior_dataset["general_dataset_revision"] != dataset["general_dataset_revision"]
        or prior_dataset["related_source_manifest_sha256"]
        != dataset["related_source_manifest_sha256"]
        or prior_alignment["dataset_sha256"] != prior_dataset_ref.sha256
        or prior_alignment["policy"] != alignment["policy"]
        or prior_alignment["tokenizer_sha256"] != alignment["tokenizer_sha256"]
        or alignment.get("extension_prefix_replay_verified") is not True
    ):
        raise PermissionError("corpus extension changed the admitted prefix or alignment")
    return prior_dataset_ref, prior_alignment_ref


def validate_related_order_pilot(dataset, *, stage, steps):
    """Keep source-order comparison artifacts bounded to the 10M pilot."""
    comparison = dataset.get("related_order_pilot")
    if comparison is not None and (
        comparison["arm"] not in {"interleaved", "pile_control"}
        or comparison["maximum_optimizer_steps"] != MILESTONES[0]
        or comparison["shared_general_stream_sha256"] != dataset["general_stream"]["sha256"]
        or dataset.get("corpus_extension") is not None
        or stage not in {"preflight", "pilot"}
        or steps > MILESTONES[0]
    ):
        raise PermissionError("related-source comparison requires its pinned 10M pilot scope")
    return comparison is not None


def validate_evidence(
    config,
    stage,
    evidence,
    *,
    steps,
    git_sha,
    predecessor_bound=False,
    authorized_storage_ceiling=None,
):
    expected = {"source_verification", "dataset", "alignment", "storage", "c0", "c1"}
    if stage != "preflight":
        expected.add("predecessor")
    if set(evidence) != expected:
        raise PermissionError("required Experiment C evidence is missing")
    revisions = {source.key: source.revision for source in config.models}
    records = {}
    try:
        for key, value in evidence.items():
            record = EvidenceRef.model_validate(value).load()
            if any(
                record.get(field) != target
                for field, target in {
                    "schema_version": 1,
                    "kind": key,
                    "experiment": config.experiment_family,
                    "source_revisions": revisions,
                    "status": "PASS",
                }.items()
            ):
                raise PermissionError(f"{key} evidence schema, identity or outcome is invalid")
            records[key] = record

        sources = records["source_verification"]
        if sources["weights"] != {source.key: source.weight_sha256 for source in config.models}:
            raise PermissionError("evidence has the wrong physical source weights")
        for source in config.models:
            source.verify_payload(Path(sources["snapshots"]) / source.key)

        exposures = steps * 8192
        dataset, alignment = records["dataset"], records["alignment"]
        comparison_pilot = validate_related_order_pilot(dataset, stage=stage, steps=steps)
        extension = validate_corpus_extension(config, dataset, alignment)
        if (
            Path(config.data["related_source_manifest"]).resolve()
            != Path(dataset["related_source_manifest"]).resolve()
        ):
            raise PermissionError("unapproved related-domain source manifest")
        related_manifest = EvidenceRef.model_validate(
            {
                "path": dataset["related_source_manifest"],
                "sha256": dataset["related_source_manifest_sha256"],
            }
        ).load()
        if (
            related_manifest.get("kind") != "related_sources"
            or related_manifest.get("experiment") != config.experiment_family
            or not related_manifest.get("sources")
        ):
            raise PermissionError("related source manifest schema or identity is invalid")
        required_capacity = max(exposures, 100_007_936)
        needed_related = required_capacity // 10
        if (
            dataset["general_dataset_revision"] != config.data["dataset_revision"]
            or dataset["aligned_train_anchors"]["general"] < required_capacity - needed_related
            or dataset["aligned_train_anchors"]["related"] < needed_related
            or not dataset.get("general_stream")
            or not dataset.get("related_stream")
            or dataset["deduplication_verified"] is not True
            or dataset["split_leakage_verified"] is not True
            or alignment["dataset_sha256"] != evidence["dataset"]["sha256"]
            or alignment["policy"] != "exact_canonical_prefix_intersection"
            or alignment["future_token_leakage"] is not False
            or alignment["pending_document_resume_verified"] is not True
        ):
            raise PermissionError("dataset or exact alignment evidence is incompatible")

        from aspd.multimodel.cli.experiment_c_confirm import validate_measurement
        from aspd.multimodel.v3.experiment_c_behavior_gate import validate_gate

        validate_gate(records["c0"], revisions)
        validate_measurement(records["c1"], config.selected_layers)

        storage = records["storage"]
        ceiling = (
            config.runtime["storage_ceiling_bytes"]
            if authorized_storage_ceiling is None
            else authorized_storage_ceiling
        )
        existing_bytes = storage.get("existing_recovery_checkpoint_bytes", 0)
        measured_at = datetime.fromisoformat(storage["measured_at"])
        if (
            not timedelta(0) <= datetime.now(UTC) - measured_at <= timedelta(days=7)
            or storage["authorized_exposures"] != exposures
            or storage["project_ceiling_bytes"] != ceiling
            or not 0 < storage["project_peak_estimate_bytes"] <= storage["project_ceiling_bytes"]
            or storage["project_deficit_bytes"] != 0
            or storage["project_storage_roots"] != config.runtime["project_storage_roots"]
            or storage["full_checkpoint_slots"] != config.runtime["keep_complete_checkpoints"] + 1
            or existing_bytes < 0
            or (stage == "preflight" and existing_bytes != 0)
            or not 0
            < storage["one_full_checkpoint_estimate_bytes"]
            <= storage["project_peak_estimate_bytes"]
            or storage["filesystem_remaining_after_peak_bytes"]
            < config.monitoring["storage_reserve_bytes"]
        ):
            raise PermissionError("storage admission failed or is stale")

        if stage != "preflight":
            previous = records["predecessor"]
            checkpoint = EvidenceRef.model_validate(previous["checkpoint_manifest"]).load()
            stage_report = EvidenceRef.model_validate(previous["stage_report"]).load()
            resumes_bounded = (
                stage == "pilot" and steps == MILESTONES[0] and previous["stage"] == "bounded_pilot"
            )
            if resumes_bounded:
                if not predecessor_bound:
                    raise PermissionError("bounded pilot resume requires stage-bound authorization")
                validate_bounded_pilot_lineage(previous, stage_report, git_sha=git_sha)
            auxk_canary = previous.get("auxk_runtime_canary")
            resumes_early_auxk = (
                auxk_canary is not None
                and comparison_pilot
                and stage == "pilot"
                and steps == BOUNDED_TRAINING_STEPS
                and previous["stage"] == "preflight"
            )
            if auxk_canary is not None:
                if not predecessor_bound or (stage == "pilot" and not (resumes_bounded or resumes_early_auxk)):
                    raise PermissionError("AuxK backend requires stage-bound continuation")
                validate_auxk_runtime_canary(
                    EvidenceRef.model_validate(auxk_canary),
                    previous,
                    stage_report,
                    initial=resumes_bounded or resumes_early_auxk,
                    early_step=previous["completed_steps"] if resumes_early_auxk else None,
                )
                if resumes_early_auxk:
                    require_reviewed_ancestor(stage_report["git_sha"], git_sha)
            elif stage_report.get("experiment_c_auxk_canary_sha256") is not None:
                raise PermissionError("continuation omitted the verified AuxK backend evidence")
            predecessor_dataset = evidence["dataset"]["sha256"]
            predecessor_alignment = evidence["alignment"]["sha256"]
            resumes_extension = (
                extension is not None
                and stage == "production"
                and steps == MILESTONES[-2]
                and previous["completed_steps"] == MILESTONES[-3]
                and stage_report["dataset_manifest_sha256"] == extension[0].sha256
            )
            if resumes_extension:
                if not predecessor_bound:
                    raise PermissionError(
                        "corpus extension resume requires stage-bound authorization"
                    )
                require_reviewed_ancestor(stage_report["git_sha"], git_sha)
                predecessor_dataset, predecessor_alignment = (ref.sha256 for ref in extension)
            source_states = stage_report["source_state_immutability_by_rank"]
            if (
                stage_report["status"] != "PASS"
                or (
                    not (resumes_bounded or resumes_extension or resumes_early_auxk)
                    and stage_report["git_sha"] != git_sha
                )
                or stage_report.get("pending_review") is not None
                or Path(stage_report["checkpoint_path"])
                != Path(previous["checkpoint_manifest"]["path"]).parent
                or stage_report["strategy"] != "model_owned"
                or stage_report["world_size"] != 2
                or stage_report["config_fingerprint"] != config.fingerprint()
                or stage_report["dataset_manifest_sha256"] != predecessor_dataset
                or stage_report["alignment_manifest_sha256"] != predecessor_alignment
                or stage_report["optimizer_steps"] != previous["completed_steps"]
                or stage_report["accepted_exposures"] != previous["completed_steps"] * 8192
                or stage_report["experiment_c_final_accounting"]["repeated_exposures"] != 0
                or stage_report["experiment_c_final_accounting"]["unique_anchors"]
                != stage_report["accepted_exposures"]
                or stage_report["model_revisions"] != revisions
                or len(source_states) != len(revisions)
                or {row["model"] for row in source_states} != set(revisions)
                or not all(
                    row["status"] == "PASS" and row["initial_sha256"] == row["final_sha256"]
                    for row in source_states
                )
            ):
                raise PermissionError(
                    "predecessor training evidence failed readiness or provenance checks"
                )
            if stage == "pilot" and not resumes_bounded:
                validate_preflight_report(stage_report)
            if (
                previous["reviewed_git_sha"] != git_sha
                or previous["scientific_configuration_sha256"] != config.fingerprint()
                or checkpoint["status"] != "COMPLETE"
                or checkpoint["world_size"] != 2
                or checkpoint["config_fingerprint"] != config.fingerprint()
                or checkpoint["step"] != previous["completed_steps"]
                or checkpoint["dataset_manifest_sha256"] != predecessor_dataset
                or json.loads(
                    (Path(previous["checkpoint_manifest"]["path"]).parent / "COMPLETE").read_bytes()
                )["manifest_sha256"]
                != previous["checkpoint_manifest"]["sha256"]
                or (
                    stage == "pilot"
                    and not resumes_bounded
                    and (
                        previous["stage"] != "preflight"
                        or not 4 <= previous["completed_steps"] <= 20
                    )
                )
                or (
                    stage == "production"
                    and (
                        previous["completed_steps"] != MILESTONES[MILESTONES.index(steps) - 1]
                        or (previous["stage"], stage_report["mode"])
                        != (
                            ("pilot", "pilot") if steps == MILESTONES[1] else ("production", "main")
                        )
                    )
                )
            ):
                raise PermissionError("continuation authorization is stale or mismatched")
            if existing_bytes and existing_bytes != existing_recovery_checkpoint_bytes(
                config, Path(previous["checkpoint_manifest"]["path"]).parent
            ):
                raise PermissionError(
                    "storage recovery-slot credit differs from the verified predecessor"
                )
    except (KeyError, TypeError, ValueError, OSError, ValidationError) as exc:
        raise PermissionError(f"could not validate Experiment C evidence: {exc}") from exc
