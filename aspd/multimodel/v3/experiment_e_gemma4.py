"""Training specification and evidence checks for the Gemma 4 Delta-ASPD pair."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import yaml

from aspd.multimodel.v3.experiment_c import digest
from aspd.multimodel.v3.gemma4_em import MODEL_ORDER, text_layout
from aspd.multimodel.v3.main500m_config import Main500MObjective, Main500MOptimization
from aspd.multimodel.v3.model_owned import model_owned_parameter_counts

FAMILY = "aspd_v31_experiment_e_gemma4_em"
ROOT = Path("/blue/thai/share/multimodel-ASPD")
OUTPUT = ROOT / "work/out/multimodel/aspd_v3/experiment-e/training"
GIB = 1024**3
LEGACY_ANCHOR_BYTES = 110
SINGLE_BTREE_ANCHOR_BYTES = 50


class ExperimentE:
    def __init__(self, path: Path, native_config: dict):
        self.settings = settings = yaml.safe_load(path.read_bytes())
        if settings["experiment_family"] != FAMILY:
            raise ValueError("Wrong Experiment E specification")
        stages = settings["stages"]
        arch = settings["architecture"]
        if (
            stages["production_steps"] * 8192 != stages["production_accepted_anchors"]
            or arch["natural_pool_size"] * arch["pools_per_step"] != 8192
            or arch["shared_capacity"] + arch["delta_capacity"] != arch["dictionary_size"]
            or arch["shared_k"] + arch["delta_k"] != 32
        ):
            raise ValueError("Experiment E accounting or dictionary budget changed")
        self.registry = {
            key: text_layout(key, native_config, arch["selected_layers"]) for key in MODEL_ORDER
        }
        parent = path.parent / settings["objective"]["architecture_and_optimizer_reference"]
        reference = yaml.safe_load(parent.read_bytes())
        for key in ("activation_target_normalization", "gate_logit_normalization"):
            if reference["objective"][key] != settings["objective"][key]:
                raise ValueError(f"Normalization changed at {key}")
        model_architecture = reference["architecture"] | {
            "required_model_count": 2, "model_order": MODEL_ORDER, "cross_input_adapter": "linear_515_to_512",
            "selected_layers_per_model": len(arch["selected_layers"]),
            "dictionary_size": arch["dictionary_size"], "batch_topk_k": arch["shared_k"] + arch["delta_k"],
            "pool_tokens": arch["natural_pool_size"], "pools_per_step": arch["pools_per_step"],
            "banks": {site: arch[site] for site in ("pre", "mid")},
        }
        matrices = sum(len(layout.targets()) for layout in self.registry.values())
        if matrices != 112:
            raise ValueError("The frozen study requires 112 physical targets")
        self.data = reference["data"] | {
            "dataset_revision": settings["data"]["general_revision"],
            "anchor_share": {"general": settings["data"]["general_fraction"],
                             "related": settings["data"]["benign_coding_fraction"]},
        }
        self.monitoring = reference["monitoring"] | {
            "expected_gate_groups": 4, "expected_activation_fvu_metrics": 32,
            "expected_internal_fvu_metrics": matrices, "expected_gradient_reports": 2,
        }
        self.runtime = reference["runtime"] | {
            "world_size": 2, "checkpoint_every_steps": 1221, "keep_complete_checkpoints": 1,
            "output_root": str(OUTPUT), "checkpoint_root": str(OUTPUT),
            "model_only_milestone_steps": [], "matrix_backward_chunk": 1,
            "activation_backward_chunk": 1, "sparse_backend": "indexed",
            "project_storage_roots": settings["runtime"]["project_storage_roots"],
            "checkpoint_recovery_databases": [
                "exposure_ledger.sqlite", "stream_dedup.sqlite", "stream_dedup_related.sqlite",
            ],
        }
        self.config = SimpleNamespace(
            experiment_family=FAMILY,
            architecture=SimpleNamespace(**model_architecture),
            objective=Main500MObjective.model_validate(reference["objective"]),
            optimization=Main500MOptimization.model_validate(reference["optimization"]),
            data=SimpleNamespace(**self.data), monitoring=SimpleNamespace(**self.monitoring),
            runtime=SimpleNamespace(**self.runtime),
            models=[
                SimpleNamespace(key=key, revision=self.registry[key].revision, selected_layers=tuple(arch["selected_layers"]))
                for key in MODEL_ORDER
            ],
            fingerprint=lambda: digest({"settings": settings, "inherited": {
                key: reference[key] for key in ("architecture", "objective", "optimization", "data", "monitoring", "runtime")
            }}),
        )

    def storage_plan(
        self, *, steps: int, used: int, filesystem_free: int, quota_free: int, existing_recovery_bytes: int = 0,
        single_anchor_btree: bool = False,
        compressed_payload_bytes: int | None = None, single_terminal_checkpoint: bool = False,
        model_only: bool = False,
        model_only_payload_bytes: int | None = None,
        full_payload_bytes: int | None = None,
    ) -> dict:
        if steps <= 0 or steps > self.settings["stages"]["production_steps"]:
            raise ValueError("Invalid storage planning scope")
        allocation = model_owned_parameter_counts(self.config, self.registry)
        parameters_and_adam = (
            allocation["estimated_checkpoint_bytes_model_plus_adam_fp32"]
            if full_payload_bytes is None else full_payload_bytes
        )
        if full_payload_bytes is not None and (model_only or compressed_payload_bytes is not None or full_payload_bytes <= 0):
            raise ValueError("Exact full payload estimates require an uncompressed full checkpoint")
        # The prior exact SQLite ledger measured around 110 bytes per accepted anchor.
        bytes_per_anchor = SINGLE_BTREE_ANCHOR_BYTES if single_anchor_btree else LEGACY_ANCHOR_BYTES
        ledger = bytes_per_anchor * steps * 8192 + GIB // 2
        payload_budget = parameters_and_adam if compressed_payload_bytes is None else compressed_payload_bytes
        if model_only:
            if not single_terminal_checkpoint or compressed_payload_bytes is not None:
                raise ValueError("Model-only storage is limited to uncompressed terminal evaluation checkpoints")
            payload_budget = ((parameters_and_adam + 2) // 3
                              if model_only_payload_bytes is None else model_only_payload_bytes)
        elif model_only_payload_bytes is not None:
            raise ValueError("Model-only size overrides require a model-only checkpoint")
        complete_slot = payload_budget + ledger + 2 * GIB
        # The retained slot must remain intact until the staged replacement verifies.
        if not 0 <= existing_recovery_bytes <= min(used, complete_slot):
            raise ValueError("Invalid dedicated predecessor checkpoint size")
        # The short diagnostic writes only once, at its stop. Its predecessor
        # already counts toward used bytes and is preserved until that write verifies.
        slots = complete_slot if single_terminal_checkpoint else 2 * complete_slot - existing_recovery_bytes
        growth = slots + ledger + 2 * GIB
        limits = self.settings["runtime"]
        project_deficit = max(0, used + growth - limits["project_storage_ceiling_bytes"])
        filesystem_deficit = max(0, growth + limits["physical_storage_reserve_bytes"] - filesystem_free)
        quota_deficit = max(0, growth + limits["project_quota_reserve_bytes"] - quota_free)
        return {
            "ready": project_deficit == filesystem_deficit == quota_deficit == 0,
            "target_steps": steps, "checkpoint_slot_bytes": complete_slot,
            "credited_existing_recovery_bytes": existing_recovery_bytes,
            "checkpoint_weights_and_adam_bytes": parameters_and_adam,
            "checkpoint_payload_budget_bytes": payload_budget,
            "exposure_ledger_budget_bytes_per_anchor": bytes_per_anchor,
            "live_ledger_bytes": ledger, "project_used_bytes": used, "added_peak_bytes": growth,
            "project_peak_bytes": used + growth, "project_deficit_bytes": project_deficit,
            "physical_filesystem_free_bytes": filesystem_free, "physical_deficit_bytes": filesystem_deficit,
            "lustre_quota_free_bytes": quota_free, "lustre_quota_deficit_bytes": quota_deficit,
            "allocation": allocation,
        }
