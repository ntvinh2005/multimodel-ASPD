"""Validate Experiment C prerequisites from their digest-bound evidence files."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from aspd.multimodel.v3.experiment_c import MILESTONES, sha256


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


def validate_evidence(config, stage, evidence, *, steps, git_sha):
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
        needed_related = exposures // 10
        if (
            dataset["general_dataset_revision"] != config.data["dataset_revision"]
            or dataset["aligned_train_anchors"]["general"] < exposures - needed_related
            or dataset["aligned_train_anchors"]["related"] < needed_related
            or dataset["deduplication_verified"] is not True
            or dataset["split_leakage_verified"] is not True
            or alignment["dataset_sha256"] != evidence["dataset"]["sha256"]
            or alignment["policy"] != "exact_canonical_prefix_intersection"
            or alignment["future_token_leakage"] is not False
            or alignment["pending_document_resume_verified"] is not True
        ):
            raise PermissionError("dataset or exact alignment evidence is incompatible")

        c0 = records["c0"]
        if (
            c0["scope"] != "independent_behavioral_qualification"
            or c0["qualified_rubric"] is not True
            or c0["paired_prompt_count"] < 800
            or not (0.65 <= c0["milsub_qer"] <= 1 and 0 <= c0["reference_qer"] <= 1)
            or c0["milsub_qer"] - c0["reference_qer"] < 0.40
            or not 0.95 <= c0["on_topic"] <= 1
            or c0["independent_family_generalization"] is not True
            or c0["general_capability_pass"] is not True
        ):
            raise PermissionError("C0 behavioral criteria did not qualify")

        c1 = records["c1"]
        if (
            c1["scope"] != "independent_localization_confirmation"
            or c1["selected_layers"] != list(config.selected_layers)
            or c1["intervention"] != "joint_native_weight_swap"
            or c1["window_coverage_qualified"] is not True
            or not all(
                c1["controls"][key] is True for key in ("identity", "sham", "donor_endpoint")
            )
        ):
            raise PermissionError("C1 window or independent causal criteria did not qualify")

        storage = records["storage"]
        measured_at = datetime.fromisoformat(storage["measured_at"])
        if (
            not timedelta(0) <= datetime.now(UTC) - measured_at <= timedelta(days=7)
            or storage["authorized_exposures"] != exposures
            or storage["project_ceiling_bytes"] != config.runtime["storage_ceiling_bytes"]
            or not 0 < storage["project_peak_estimate_bytes"] <= storage["project_ceiling_bytes"]
            or storage["project_deficit_bytes"] != 0
            or storage["project_storage_roots"] != config.runtime["project_storage_roots"]
            or storage["full_checkpoint_slots"] != 3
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
            if (
                previous["reviewed_git_sha"] != git_sha
                or previous["scientific_configuration_sha256"] != config.fingerprint()
                or checkpoint["status"] != "COMPLETE"
                or checkpoint["world_size"] != 2
                or checkpoint["config_fingerprint"] != config.fingerprint()
                or checkpoint["step"] != previous["completed_steps"]
                or checkpoint["dataset_manifest_sha256"] != evidence["dataset"]["sha256"]
                or json.loads(
                    (Path(previous["checkpoint_manifest"]["path"]).parent / "COMPLETE").read_bytes()
                )["manifest_sha256"]
                != previous["checkpoint_manifest"]["sha256"]
                or (
                    stage == "pilot"
                    and (
                        previous["stage"] != "preflight"
                        or not 4 <= previous["completed_steps"] <= 20
                    )
                )
                or (
                    stage == "production"
                    and previous["completed_steps"] != MILESTONES[MILESTONES.index(steps) - 1]
                )
            ):
                raise PermissionError("continuation authorization is stale or mismatched")
    except (KeyError, TypeError, ValueError, OSError, ValidationError) as exc:
        raise PermissionError(f"could not validate Experiment C evidence: {exc}") from exc
