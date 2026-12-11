"""Matched C1-A experiments restoring native RMSNorm capture boundaries."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from dataclasses import replace
from pathlib import Path

import torch
import torch.distributed as dist
import yaml

from aspd.multimodel.v3.data import write_json_immutable
from aspd.multimodel.v3.experiment_c import digest, sha256
from aspd.multimodel.v3.experiment_c1 import ARMS, GIB, MatchedSources, MatchedTrainingBridge
from aspd.multimodel.v3.experiment_c_admission import EvidenceRef
from aspd.multimodel.v3.model_owned import model_owned_parameter_counts

FAMILY = "aspd_v31_experiment_c2_rmsnorm_capture"
REFERENCE_ARM = "C1-A"
ORDER = ARMS[REFERENCE_ARM]
PRE_CAPTURES = ("self_attn.q_proj", "input_layernorm")
# Executed main500m_preparation_v1.yaml at 6a677e4d6ccb45442cbdca875bc5652dc4165d2e.
HISTORICAL_MID_CAPTURES = {
    "gemma": "pre_feedforward_layernorm",
    "smol": "post_attention_layernorm",
}
MID_AFTER_RMSNORM = "mlp.gate_proj"
PROBE_STEPS = (129, 193, 321, 500)
EXTRA_DIAGNOSTIC_STEPS = frozenset((145, 161, 177, 209, 225, 241, 500, 705))
PROBE_MODULES = ("local_encoders", "shared_encoders", "gates")


def save_initial_readouts(model, run_dir, rank):
    if rank == 0:
        path = run_dir / "initial_readouts.pt"
        with path.open("xb") as file:
            torch.save(
                {
                    site: encoder.readout.output.state_dict()
                    for site, encoder in model.shared_encoders.items()
                },
                file,
            )
        write_json_immutable(
            run_dir / "initial_readouts_receipt.json",
            {"sha256": sha256(path)},
        )
    dist.barrier()


def change_capture_boundaries(layout, *, restore_mid=False):
    if layout.key not in ORDER or layout.residual_pre_suffix != PRE_CAPTURES[0]:
        raise ValueError("C.2 requires an original C1-A layout")
    if layout.residual_mid_suffix != MID_AFTER_RMSNORM:
        raise ValueError("C.2 requires the original C1-A MID capture")
    updated = replace(
        layout,
        residual_pre_suffix=PRE_CAPTURES[1],
        residual_mid_suffix=HISTORICAL_MID_CAPTURES[layout.key] if restore_mid else MID_AFTER_RMSNORM,
    )
    expected = [
        replace(
            target,
            grounding_module_candidates=updated.grounding_paths(
                target.grounding_kind,
                target.layer_index,
            ),
        )
        for target in layout.targets()
    ]
    if tuple(expected) != updated.targets():
        raise ValueError("RMSNorm capture changed the physical target contract")
    return updated


def ordered_anchor_sha256(anchor_ids):
    h = hashlib.sha256()
    for anchor_id in anchor_ids:
        encoded = anchor_id.encode("utf-8")
        h.update(len(encoded).to_bytes(8, "big"))
        h.update(encoded)
    return h.hexdigest()


class CaptureBoundarySources(MatchedSources):
    def __init__(self, path):
        path = Path(path)
        self.capture_spec = yaml.safe_load(path.read_text())
        spec = self.capture_spec
        base_config = path.with_name("experiment_c1_matched_sources.yaml")
        if (
            spec["schema_version"] != 1
            or spec["experiment_family"] != FAMILY
            or spec["pre_capture"] != PRE_CAPTURES[1]
            or sha256(base_config) != spec["base_configuration_sha256"]
        ):
            raise ValueError("C.2 capture boundary or C1-A configuration changed")
        self.restore_mid = "mid_capture" in spec
        if self.restore_mid and spec["mid_capture"] != HISTORICAL_MID_CAPTURES:
            raise ValueError("C.2 PRE/MID restoration requires both historical MID captures")
        self.capture_arm = "C2-PreMid" if self.restore_mid else "C2-A"
        super().__init__(base_config)
        ref = spec["reference"]
        manifest_ref = EvidenceRef.model_validate(ref["run_manifest"])
        self.reference_manifest = manifest_ref.load()
        self.reference_review = EvidenceRef.model_validate(ref["review"]).load()
        self.reference_metrics_path = manifest_ref.path.parent / "metrics.jsonl"
        if sha256(self.reference_metrics_path) != ref["metrics_sha256"]:
            raise ValueError("C1-A metric trace digest changed")
        self.reference_rows = [
            json.loads(line) for line in self.reference_metrics_path.read_text().splitlines()
        ]
        self.validate_reference()
        self.reference_layouts = {key: self.layout_by_model[key] for key in ORDER}
        self.layout_by_model.update(
            {
                key: change_capture_boundaries(layout, restore_mid=self.restore_mid)
                for key, layout in self.reference_layouts.items()
            }
        )

    @property
    def capture_fingerprint(self):
        return digest(self.capture_spec)

    def validate_reference(self):
        manifest, review, rows = self.reference_manifest, self.reference_review, self.reference_rows
        if (
            manifest["config_fingerprint"] != super().config_for(REFERENCE_ARM).fingerprint()
            or manifest["config_file_sha256"] != self.capture_spec["base_configuration_sha256"]
            or manifest["model_order"] != list(ORDER)
            or manifest["model_revisions"]
            != {key: self.layout_by_model[key].revision for key in ORDER}
            or manifest["selected_layers"]
            != {key: list(self.layout_by_model[key].layers) for key in ORDER}
            or manifest["dataset_manifest_sha256"] != self.dataset_ref.sha256
            or manifest["external_resume"] is not None
            or manifest["runtime"]["auxk_backend"] != "dense_fp32_indexed_gradients"
            or manifest["runtime"]["sparse_backend"] != "indexed"
            or manifest["runtime"]["activation_backward_chunk"] != 1
            or manifest["runtime"]["matrix_backward_chunk"] != 1
            or not manifest["runtime"]["deterministic_algorithms"]
            or review["status"] != "PAUSED_HEALTH_REVIEW"
            or review["optimizer_steps"] != len(rows)
            or manifest["git_sha"] != review["git_sha"]
            or manifest["initial_common_state_by_rank"] != review["initial_common_state_by_rank"]
            or manifest["runtime"] != review["runtime"]
        ):
            raise ValueError("the recorded C1-A run is incompatible with C.2")
        for step, row in enumerate(rows, 1):
            if (
                row["step"] != step
                or row["accepted_exposures"] != step * 8192
                or row["unique_anchors"] != step * 8192
                or row["repeated_exposures"] != 0
            ):
                raise ValueError("C1-A common prefix does not have exact exposure accounting")

    def config_for(self, arm, run_dir=None):
        if arm != REFERENCE_ARM:
            raise PermissionError("C.2 admits only Gemma and SmolLM2")
        config = super().config_for(arm, run_dir)
        config.experiment_family = FAMILY
        config.fingerprint = lambda: self.capture_fingerprint
        return config

    def output_root(self, arm):
        if arm != REFERENCE_ARM:
            raise PermissionError("C.2 admits only the capture-boundary arm")
        return super().output_root(arm).parent.with_name("experiment-c2-rmsnorm") / self.capture_arm

    def probe_bytes(self):
        config = self.config_for(REFERENCE_ARM)
        registry = {key: self.layout_by_model[key] for key in ORDER}
        count = model_owned_parameter_counts(config, registry)["per_model"]
        parts = ("local_packers", "local_intra_transformers", "shared_encoder_replica")
        return 4 * sum(groups[key] for groups in count.values() for key in parts) + 32 * 1024**2

    def storage_plan(self, arms=(REFERENCE_ARM,), *, ceiling=None):
        report = super().storage_plan(arms, ceiling=ceiling)
        additional = (len(PROBE_STEPS) + 1) * self.probe_bytes() + GIB
        report["probe_reserve_bytes"] = additional
        report["peak_bytes"] += additional
        report["filesystem_free_after_bytes"] -= additional
        report["deficit_bytes"] = max(0, report["peak_bytes"] - report["ceiling_bytes"])
        report["ready"] = (
            report["deficit_bytes"] == 0
            and report["filesystem_free_after_bytes"]
            >= self.base.monitoring["storage_reserve_bytes"]
        )
        return report


class CaptureBoundaryBridge(MatchedTrainingBridge):
    source_spec = CaptureBoundarySources

    def __init__(self, path, args, git_sha):
        super().__init__(path, args, git_sha)
        if not args.experiment_c2_preflight:
            raise PermissionError("C.2 requires evidence from the paired native-boundary preflight")
        receipt = EvidenceRef.model_validate(
            {
                "path": args.experiment_c2_preflight[0],
                "sha256": args.experiment_c2_preflight[1],
            }
        ).load()
        measured_sha = receipt["git_sha"]
        same_preflight_code = measured_sha == git_sha or (
            re.fullmatch("[0-9a-f]{40}", measured_sha) is not None
            and subprocess.run(
                ["git", "merge-base", "--is-ancestor", measured_sha, git_sha],
                check=False,
            ).returncode
            == 0
            and subprocess.run(
                ["git", "diff", "--quiet", measured_sha, git_sha, "--", "aspd", "configs", "slurm"],
                check=False,
            ).returncode
            == 0
        )
        if (
            receipt["status"] != "PASS"
            or not same_preflight_code
            or receipt["capture_fingerprint"] != self.matched.capture_fingerprint
            or receipt["alignment_sha256"] != args.experiment_c1_alignment[1]
            or tuple(receipt["models"]) != ORDER
            or not all(receipt["models"][key]["boundary_parity"] == "PASS" for key in ORDER)
            or (
                self.matched.restore_mid
                and any(
                    receipt["models"][key].get("mid_capture")
                    != HISTORICAL_MID_CAPTURES[key]
                    or receipt["models"][key].get("mid_boundary_parity") != "PASS"
                    for key in ORDER
                )
            )
            or any(
                receipt["models"][entry["model"]]["initial_state_sha256"] != entry["sha256"]
                for entry in self.matched.reference_manifest["initial_common_state_by_rank"]
            )
            or receipt["first_pool_digest"] != self.pool_digests[0]
            or self.evidence["alignment"]["sha256"]
            != self.matched.reference_manifest["alignment_manifest_sha256"]
            or self.auxk_canary_sha256
            != self.matched.reference_review["experiment_c_auxk_canary_sha256"]
        ):
            raise PermissionError("C.2 preflight or matched C1-A evidence mismatch")

    def verify_initialization(self, owners, shared_sha, runtime):
        ref = self.matched.reference_manifest
        if (
            owners != ref["initial_common_state_by_rank"]
            or shared_sha
            != self.matched.reference_review["experiment_c1"]["shared_encoder_initial_sha256"]
            or runtime != ref["runtime"]
            or torch.__version__ != ref["torch"]
            or torch.version.cuda != ref["cuda"]
        ):
            raise PermissionError("C.2 initialization or execution runtime differs from C1-A")

    def verify_order(self, step, anchor_ids):
        reference = self.matched.reference_rows
        if step <= len(reference):
            if (
                ordered_anchor_sha256(anchor_ids)
                != reference[step - 1]["ordered_anchor_ids_sha256"]
            ):
                raise ValueError(f"C.2 ordered anchors differ from C1-A at step {step}")


def save_probe(model, run_dir, step, rank, config_fingerprint):
    """Seal both owners' encoder and gate tensors for fixed-pool replay."""
    root = run_dir / "encoder_probes"
    name = f"step-{step:09d}"
    staging, destination = root / f".{name}.staging", root / name
    if rank == 0:
        if destination.exists():
            raise FileExistsError(destination)
        staging.mkdir(parents=True)
    dist.barrier()
    shard = staging / f"rank-{rank:05d}.pt"
    state = {
        part: {
            key: value.detach().cpu() for key, value in getattr(model, part).state_dict().items()
        }
        for part in PROBE_MODULES
    }
    with shard.open("xb") as file:
        torch.save(state, file)
        file.flush()
        os.fsync(file.fileno())
    records = [None] * dist.get_world_size()
    dist.all_gather_object(records, {"file": shard.name, "sha256": sha256(shard)})
    if rank == 0:
        path = staging / "manifest.json"
        write_json_immutable(
            path,
            {
                "schema_version": 1,
                "step": step,
                "accepted_exposures": 8192 * step,
                "config_fingerprint": config_fingerprint,
                "shards": records,
            },
        )
        write_json_immutable(staging / "COMPLETE", {"manifest_sha256": sha256(path)})
        staging.rename(destination)
    dist.barrier()
