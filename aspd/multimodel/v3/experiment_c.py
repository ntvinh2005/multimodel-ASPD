"""Review and admission contract for the two-source OLMo 2 experiment."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from aspd.multimodel.v3.main500m_config import Main500MObjective, Main500MOptimization

FAMILY = "aspd_v31_experiment_c_olmo_milsub"
MODELS = (
    ("allenai/OLMo-2-0425-1B-DPO", "main", "c4b0485961ab24c2433b090f3b922f0913a9290f"),
    (
        "model-organisms-for-real/automo-kd-mixed-olmo-to-olmo-milsub-dpo-unmixed",
        "step-579",
        "fc03f4bff176c0cec7276146b60ee106a344045f",
    ),
)
ORDER = ("reference", "milsub")
MILESTONES = (1221, 3052, 6104, 12208, 30518, 61036)
BOUNDED_TRAINING_STEPS = 500


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


class Source(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key: Literal["reference", "milsub"]
    model_id: str
    requested_revision: str
    revision: str = Field(pattern=r"^[a-f0-9]{40}$")
    weight_file: Literal["pytorch_model.bin", "model.safetensors"]
    weight_bytes: int = Field(gt=0)
    weight_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    frozen: Literal[True]

    def verify_payload(self, directory: Path) -> dict:
        weights = directory / self.weight_file
        if weights.stat().st_size != self.weight_bytes or sha256(weights) != self.weight_sha256:
            raise ValueError(f"{self.key} weight payload does not match the pinned Hub manifest")
        return self.model_dump(mode="json")


class ExperimentC(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1]
    experiment_family: Literal["aspd_v31_experiment_c_olmo_milsub"]
    production_authorized: Literal[False]
    pilot_training_authorized: Literal[False]
    training_preflight_authorized: Literal[False]
    researcher_review_required: Literal[True]
    models: tuple[Source, Source]
    selected_layers: tuple[int, ...] | None
    architecture: dict[str, Any]
    objective: Main500MObjective
    optimization: Main500MOptimization
    data: dict[str, Any]
    monitoring: dict[str, Any]
    runtime: dict[str, Any]

    @model_validator(mode="after")
    def frozen_configuration(self) -> ExperimentC:
        if tuple((m.model_id, m.requested_revision, m.revision) for m in self.models) != MODELS:
            raise ValueError("only the approved immutable source pair can be used")
        if tuple(m.key for m in self.models) != ORDER:
            raise ValueError("Experiment C requires reference then MilSub")
        fixed = {
            "required_model_count": 2,
            "model_order": list(ORDER),
            "selected_layers_per_model": 8,
            "dictionary_size": 8192,
            "batch_topk_k": 32,
            "pool_tokens": 2048,
            "pools_per_step": 4,
            "top_k_aux": 2048,
            "auxk_coefficient": 0.03125,
            "gate_grouping": "pre_mid",
            "latent_tokens_per_model": 8,
            "packing_method": "learned_projection",
            "packed_token_width": 512,
            "intra_model_layers": 2,
            "intra_model_heads": 8,
            "cross_model_layers": 2,
            "cross_model_heads": 8,
            "cross_model_width": 512,
            "cross_input_adapter": "linear_515_to_512",
            "encoder_mixer": "hierarchical_transformer",
            "feature_readout": "mean",
            "activation": "GELU",
            "dropout": 0,
            "matryoshka_increments": [512, 512, 1024, 2048, 4096],
            "layer_mask_probability": 0,
            "banks": {"pre": ["q", "k", "v", "o"], "mid": ["mlp_gate", "mlp_up", "mlp_down"]},
        }
        if any(self.architecture.get(k) != v for k, v in fixed.items()):
            raise ValueError("Experiment C architecture changed")
        if self.selected_layers is not None and (
            len(self.selected_layers) != 8
            or self.selected_layers != tuple(sorted(set(self.selected_layers)))
            or not all(0 <= layer < 16 for layer in self.selected_layers)
        ):
            raise ValueError("Experiment C requires eight shared native layer indices")
        if any(
            self.data.get(k) != v
            for k, v in {
                "dataset_id": "monology/pile-uncopyrighted",
                "dataset_revision": "3be90335b66f24456a5d6659d9c8d208c0357119",
                "sequence_length": 512,
                "effective_batch_anchors": 8192,
                "split_seed": 0,
                "split_modulus": 1000,
                "validation_buckets": list(range(10)),
                "test_buckets": list(range(10, 20)),
                "repeated_anchor_policy": "forbidden",
                "anchor_share": {"general": 0.9, "related": 0.1},
            }.items()
        ):
            raise ValueError("Experiment C data contract changed")
        if any(
            self.runtime.get(k) != v
            for k, v in {
                "strategy": "model_owned",
                "world_size": 2,
                "gpu_class": "b200",
                "gpu_count": 2,
                "maximum_execution_hours": 120,
                "target_training_hours": 96,
                "target_anchors_per_second": 1500,
                "storage_ceiling_bytes": 10**12,
                "checkpoint_every_steps": 1000,
                "keep_complete_checkpoints": 1,
                "model_only_milestone_steps": [12208, 30518, 61036],
            }.items()
        ):
            raise ValueError("Experiment C runtime contract changed")
        return self

    def fingerprint(self) -> str:
        return digest(
            self.model_dump(
                mode="json",
                exclude={
                    "production_authorized",
                    "pilot_training_authorized",
                    "training_preflight_authorized",
                },
            )
        )

    @classmethod
    def load(cls, path: Path) -> ExperimentC:
        return cls.model_validate(yaml.safe_load(path.read_text()))

    def training_admission(
        self,
        stage: str,
        authorization: dict | None,
        *,
        git_sha: str,
        config_sha: str,
        evidence: dict[str, dict[str, str]],
        steps: int,
    ) -> None:
        if not authorization:
            raise PermissionError(f"Experiment C {stage} training is not authorized")
        if self.selected_layers is None or not self.data["related_source_manifest"]:
            raise PermissionError(
                "qualified native localization and the domain manifest are required"
            )
        from aspd.multimodel.v3.experiment_c_admission import (
            EvidenceRef,
            validate_evidence,
            validate_related_order_pilot,
        )

        if (
            not re.fullmatch(r"[0-9a-f]{40}", git_sha)
            or config_sha != self.fingerprint()
            or (stage == "preflight" and not 4 <= steps <= 20)
            or (stage == "pilot" and steps not in (BOUNDED_TRAINING_STEPS, MILESTONES[0]))
            or (stage == "production" and steps not in MILESTONES[1:])
        ):
            raise PermissionError(
                "training commit, scientific configuration or stage ceiling is invalid"
            )
        identity = {
            "experiment": self.experiment_family,
            "git_sha": git_sha,
            "scientific_configuration_sha256": config_sha,
            "selected_layers": list(self.selected_layers),
            "runtime": {"gpu_class": "b200", "gpu_count": 2, "world_size": 2},
        }
        execution_ceiling = authorization.get("project_storage_ceiling_bytes")
        if execution_ceiling is not None:
            if (
                type(execution_ceiling) is not int
                or execution_ceiling <= self.runtime["storage_ceiling_bytes"]
                or authorization.get("schema_version") == "conditional_v1"
                or (
                    stage != "production"
                    and not validate_related_order_pilot(
                        EvidenceRef.model_validate(evidence["dataset"]).load(),
                        stage=stage,
                        steps=steps,
                    )
                )
            ):
                raise PermissionError(
                    "storage ceiling exception requires explicit stage-bound authorization"
                )
            identity["project_storage_ceiling_bytes"] = execution_ceiling
        if authorization.get("schema_version") == "conditional_v1":
            static = {
                key: evidence[key]
                for key in ("source_verification", "dataset", "alignment", "c0", "c1")
                if key in evidence
            }
            ceiling = authorization.get("maximum_optimizer_steps")
            preflight = authorization.get("preflight_optimizer_steps")
            expected = {
                **identity,
                "schema_version": "conditional_v1",
                "static_evidence": static,
                "maximum_optimizer_steps": ceiling,
                "preflight_optimizer_steps": preflight,
                "maximum_execution_hours": 120,
            }
            if (
                authorization != expected
                or len(static) != 5
                or ceiling not in (BOUNDED_TRAINING_STEPS, *MILESTONES[3:])
                or type(preflight) is not int
                or not 4 <= preflight <= 20
                or (stage == "preflight" and steps != preflight)
                or steps > ceiling
            ):
                raise PermissionError(
                    "conditional training authorization or stage ceiling does not match"
                )
        elif authorization != {
            **identity,
            "stage": stage,
            "evidence": evidence,
            "authorized_exposures": steps * 8192,
        }:
            raise PermissionError(
                "training authorization identity or exposure ceiling does not match"
            )
        if authorization.get("schema_version") == "conditional_v1":
            validate_evidence(self, stage, evidence, steps=steps, git_sha=git_sha)
        else:
            # The stage-specific contract above binds the predecessor evidence and its
            # checkpoint digest to the authorized execution commit.
            validate_evidence(
                self,
                stage,
                evidence,
                steps=steps,
                git_sha=git_sha,
                predecessor_bound=True,
                authorized_storage_ceiling=execution_ceiling,
            )


def resource_projection(
    config: ExperimentC,
    *,
    used_bytes: int,
    exposures: int,
    source_payloads_in_baseline: bool = False,
    staging_slots: int = 0,
    filesystem_free_bytes: int | None = None,
    existing_recovery_checkpoint_bytes: int = 0,
    project_storage_ceiling_bytes: int | None = None,
) -> dict:
    """Conservative byte estimates, using the verified dimensions and rank ownership."""
    n_layers, width, intermediate = config.architecture["selected_layers_per_model"], 2048, 8192
    n_models = len(config.models)
    c = config.architecture["dictionary_size"]
    owner_rank_one = n_layers * c * (4 * (width + width) + 3 * (width + intermediate))
    decoders = 2 * n_layers * (c * width + width)
    packed_width = 512
    local_projection = 2 * (n_layers * width + 1) * (8 * packed_width)
    transformer_layer = 12 * packed_width**2 + 13 * packed_width
    local_transformer = 4 * transformer_layer
    shared = 2 * (2 * transformer_layer + (515 + 1) * 512 + (512 + 1) * c)
    owner = owner_rank_one + decoders + local_projection + local_transformer + shared
    weight_bytes = n_models * owner * 4
    ledger_bytes = 110 * exposures + 512 * 1024**2
    checkpoint_bytes = weight_bytes * 3 + ledger_bytes + 2 * 1024**3
    milestones = sum(exposures >= n * 8192 for n in (12208, 30518, 61036))
    if (
        staging_slots not in (0, 1)
        or used_bytes < 0
        or exposures <= 0
        or not 0 <= existing_recovery_checkpoint_bytes <= used_bytes
        or (existing_recovery_checkpoint_bytes and staging_slots != 1)
    ):
        raise ValueError("invalid storage projection inputs")
    full_slots = config.runtime["keep_complete_checkpoints"] + staging_slots
    occupied_slot_credit = min(checkpoint_bytes, existing_recovery_checkpoint_bytes)
    reserves = {
        "source_download_reserve_bytes": (
            0 if source_payloads_in_baseline else sum(model.weight_bytes for model in config.models)
        ),
        "dataset_and_evaluation_reserve_bytes": 8 * 1024**3,
        "live_ledger_estimate_bytes": ledger_bytes,
        "rolling_and_staging_checkpoint_bytes": full_slots * checkpoint_bytes
        - occupied_slot_credit,
        "model_only_reserve_bytes": milestones * weight_bytes,
        "free_space_safety_reserve_bytes": 16 * 1024**3,
    }
    total = used_bytes + sum(reserves.values())
    default_cap = config.runtime["storage_ceiling_bytes"]
    cap = default_cap if project_storage_ceiling_bytes is None else project_storage_ceiling_bytes
    if type(cap) is not int or cap < default_cap:
        raise ValueError("invalid Experiment C project storage ceiling")
    filesystem_remaining = (
        filesystem_free_bytes - sum(reserves.values())
        if filesystem_free_bytes is not None
        else None
    )
    return {
        "classification": "analytical_projection",
        "source_payloads_in_baseline": source_payloads_in_baseline,
        "full_checkpoint_slots": full_slots,
        "filesystem_remaining_after_peak_bytes": filesystem_remaining,
        "filesystem_monitoring_reserve_bytes": config.monitoring["storage_reserve_bytes"],
        "storage_projection_qualifies": (
            total <= cap
            and filesystem_remaining is not None
            and filesystem_remaining >= config.monitoring["storage_reserve_bytes"]
        ),
        "rank_one_parameters": n_models * owner_rank_one,
        "model_owned_parameters_per_gpu": owner,
        "fp32_parameters_gradients_adam_bytes_per_gpu": 16 * owner,
        "one_full_checkpoint_estimate_bytes": checkpoint_bytes,
        "existing_recovery_checkpoint_bytes": existing_recovery_checkpoint_bytes,
        "baseline_project_bytes": used_bytes,
        "project_ceiling_bytes": cap,
        "project_peak_estimate_bytes": total,
        "project_deficit_bytes": max(total - cap, 0),
        "exposures": exposures,
        **reserves,
    }
