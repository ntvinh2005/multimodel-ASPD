"""Experiment B's isolated, stateless training-time layer mask."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import torch
import yaml
from torch import Tensor

BASE_CONFIG_SHA256 = "f7a6d87436304956ca0baca955ec2e0e929a7207142f57fc35362369822f63be"
DATASET_MANIFEST_SHA256 = "a258974d21ceac3457529644be07459518fde7bc28501abde5c67e5e3719286f"
ALIGNMENT_MANIFEST_SHA256 = "44e9301642275e6175124ed79e209b089d47f133cfc51a45079fd3c5301f685e"
HISTORICAL_BASELINE_SHA256 = "f608064ca4c073e3971c6c23e9f79c601f2a964932bd4b354984263da0946eba"
MILESTONE_STEPS = (1221, 3052, 6104, 12208)
PREFLIGHT_STEPS = 4
PROJECT_STORAGE_CEILING_BYTES = 1_000_000_000_000
MAX_PREFLIGHT_STORAGE_CEILING_BYTES = 1_100_000_000_000
PRODUCTION_STORAGE_CEILING_BYTES = 1_120_000_000_000
PRODUCTION_STORAGE_MODE = "rolling_full_final_fp32_v1"
PREFLIGHT_EXECUTION_SHA = "efb8d853d4f87bc15d68d6ced6599d45c8a66315"
FINAL_WEIGHTS_ESTIMATE_BYTES = 42_422_330_604
LIVE_LEDGER_RESERVE_BYTES = 12 * 1024**3
RNG_DOMAIN = "aspd-v31-layer-masking-b-v1"
ARM_PROBABILITY = {"B0": 0.0, "B1": 0.05}


def sample_layer_keep(
    probability: float,
    *,
    seed: int,
    completed_steps: int,
    pool_index: int,
    model_rank: int,
    anchor_shape: tuple[int, int],
) -> Tensor | None:
    """Draw independent model/layer/anchor bits with a dedicated CPU RNG."""
    if probability == 0:
        return None
    if not 0 < probability < 1:
        raise ValueError("layer masking probability must be in [0, 1)")
    if completed_steps < 0 or pool_index not in range(4) or model_rank not in range(3):
        raise ValueError("invalid layer-mask replay coordinates")
    coordinate = f"{RNG_DOMAIN}/{seed}/{completed_steps}/{pool_index}/{model_rank}"
    counter_seed = int.from_bytes(hashlib.sha256(coordinate.encode()).digest()[:8], "big")
    generator = torch.Generator(device="cpu").manual_seed(counter_seed)
    return torch.rand((*anchor_shape, 8), generator=generator, dtype=torch.float32) >= probability


def mask_encoder_inputs(
    activations: Sequence[Tensor], keep: Tensor, valid_anchors: Tensor
) -> tuple[Tensor, ...]:
    """Zero only selected encoder reads. Leave padded rows and frozen captures intact."""
    if keep.dtype != torch.bool or keep.shape != (*valid_anchors.shape, len(activations)):
        raise ValueError("layer mask must be boolean [batch, anchor, layer]")
    keep = keep.to(device=valid_anchors.device) | ~valid_anchors.unsqueeze(-1)
    return tuple(
        value.masked_fill(~keep[..., layer, None], 0) for layer, value in enumerate(activations)
    )


def file_sha(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


@dataclass(frozen=True)
class LayerMaskingRun:
    config_sha256: str
    base_config_sha256: str
    arm: str
    root: Path
    storage_roots: tuple[Path, ...]
    storage_ceiling: int
    full_checkpoint_reference_bytes: int
    preflight_storage_ceiling: int | None = None
    historical_baseline: bool = False

    @classmethod
    def load(
        cls, path: Path, base: Path, arm: str, *, historical_baseline: Path | None = None
    ) -> LayerMaskingRun:
        if historical_baseline is not None and (
            arm != "B1" or file_sha(historical_baseline) != HISTORICAL_BASELINE_SHA256
        ):
            raise ValueError("historical baseline requires B1 and the pinned 100M diagnostics")
        data = yaml.safe_load(path.read_text())
        preflight_ceiling = data.get("preflight_storage_ceiling_bytes")
        if preflight_ceiling is not None and (
            type(preflight_ceiling) is not int
            or not PROJECT_STORAGE_CEILING_BYTES
            <= preflight_ceiling
            <= MAX_PREFLIGHT_STORAGE_CEILING_BYTES
        ):
            raise ValueError("Experiment B preflight storage exception is out of bounds")
        if (
            data["schema_version"] != 1
            or data["experiment"] != RNG_DOMAIN
            or arm not in ARM_PROBABILITY
            or data["probabilities"] != ARM_PROBABILITY
            or tuple(data["milestone_steps"]) != MILESTONE_STEPS
            or data["optimizer_steps"] != MILESTONE_STEPS[-1]
            or data["effective_batch_anchors"] != 8192
            or data["accepted_exposures"] != MILESTONE_STEPS[-1] * 8192
            or data["preflight_steps"] != PREFLIGHT_STEPS
            or file_sha(base) != BASE_CONFIG_SHA256
            or data["base_config_sha256"] != BASE_CONFIG_SHA256
            or data["storage_ceiling_bytes"] != PROJECT_STORAGE_CEILING_BYTES
        ):
            raise ValueError("Experiment B frozen scientific or storage contract changed")
        root = Path(data["output_root"])
        storage_roots = tuple(Path(p) for p in data["project_storage_roots"])
        if root.name != "layer-masking-b-v1" or not any(
            root.resolve().is_relative_to(p.resolve()) for p in storage_roots
        ):
            raise ValueError("Experiment B requires its dedicated accounted output namespace")
        reference = Path(data["checkpoint_size_reference"])
        if file_sha(reference) != data["checkpoint_size_reference_sha256"]:
            raise ValueError("historical checkpoint-size evidence checksum mismatch")
        manifest = json.loads(reference.read_text())
        if manifest["status"] != "COMPLETE" or manifest["world_size"] != 3:
            raise ValueError("checkpoint size reference must be a complete three-rank run")
        return cls(
            file_sha(path),
            BASE_CONFIG_SHA256,
            arm,
            root,
            storage_roots,
            data["storage_ceiling_bytes"],
            int(manifest["bytes_before_manifest"]),
            preflight_ceiling,
            historical_baseline is not None,
        )

    @property
    def probability(self) -> float:
        return ARM_PROBABILITY[self.arm]

    def run_dir(self, phase: str) -> Path:
        if phase not in {"main", "preflight"}:
            raise ValueError("Experiment B supports only preflight and main")
        return self.root / phase / self.arm

    def metadata(self) -> dict[str, str | float]:
        return {
            "experiment": RNG_DOMAIN,
            "arm": self.arm,
            "probability": self.probability,
            "contract_sha256": self.config_sha256,
        }

    def execution_fingerprint(self) -> str:
        return hashlib.sha256(
            (self.base_config_sha256 + json.dumps(self.metadata(), sort_keys=True)).encode()
        ).hexdigest()

    def _retained_peer_preflight_checkpoint(self) -> bool:
        peer = replace(self, arm="B1" if self.arm == "B0" else "B0")
        root = peer.run_dir("preflight")
        joint_report = root / "preflight_report.json"
        checkpoint = root / "checkpoints" / f"step-{PREFLIGHT_STEPS - 1:09d}"
        if not joint_report.is_file() or not (checkpoint / "COMPLETE").is_file():
            return False
        report = json.loads(joint_report.read_text())
        manifest_path = checkpoint / "manifest.json"
        marker = json.loads((checkpoint / "COMPLETE").read_text())
        manifest = json.loads(manifest_path.read_text())
        return (
            report.get("status") == "PASS"
            and report.get("optimizer_steps") == PREFLIGHT_STEPS
            and report.get("uninterrupted_vs_resumed_next_update") == "BITWISE_EXACT"
            and report.get("stochastic_layer_masking") == peer.metadata()
            and Path(report["checkpoint_path"]) == checkpoint
            and marker.get("manifest_sha256") == file_sha(manifest_path)
            and manifest.get("status") == "COMPLETE"
            and manifest.get("step") == PREFLIGHT_STEPS - 1
            and manifest.get("world_size") == 3
            and manifest.get("experiment_metadata", {}).get("stochastic_layer_masking")
            == peer.metadata()
        )

    def storage_projection(
        self, phase: str, used_bytes: int, *, lean_production: bool = False
    ) -> dict[str, int | str]:
        if lean_production and phase != "main":
            raise ValueError("rolling production policy requires main mode")
        if self.historical_baseline and (not lean_production or self.arm != "B1"):
            raise ValueError("historical baseline requires rolling B1 production")
        if used_bytes < 0:
            raise ValueError("project storage measurement must be nonnegative")
        # The main lane retains eight milestones, seven of which already exist
        # at the final write, plus the live rolling checkpoint at that boundary.
        # Reserve a second rolling copy for interruption/atomic retry headroom.
        self.run_dir(phase)
        if phase == "preflight":
            # The retained peer already contributes to used_bytes. Count only pending writes.
            snapshots = 2 - int(self._retained_peer_preflight_checkpoint())
            ceiling = self.preflight_storage_ceiling or self.storage_ceiling
        else:
            snapshots = 2 * len(MILESTONE_STEPS) + 2
            ceiling = self.storage_ceiling
        reserve = 16 * 1024**3
        weights = ledger = credit = 0
        if lean_production:
            ceiling = PRODUCTION_STORAGE_CEILING_BYTES
            snapshots = 2
            # B1's audit already includes B0's final weights and frozen run ledger.
            weights = (
                FINAL_WEIGHTS_ESTIMATE_BYTES
                if self.arm == "B0" or self.historical_baseline
                else 0
            )
            ledger = LIVE_LEDGER_RESERVE_BYTES * (2 if self.arm == "B0" else 1)
            # Existing complete checkpoints are already included in used_bytes on resume.
            # Count an allocated-byte lower bound for only unlinked regular shard files.
            for marker in self.run_dir("main").glob("checkpoints/step-*/COMPLETE"):
                manifest = marker.parent / "manifest.json"
                if json.loads(marker.read_text()).get("manifest_sha256") != file_sha(manifest):
                    raise ValueError("cannot credit a production checkpoint with an invalid seal")
                credit += sum(
                    file.stat().st_blocks * 512
                    for file in marker.parent.rglob("*")
                    if not file.is_symlink() and file.is_file() and file.stat().st_nlink == 1
                )
            credit = min(credit, used_bytes, snapshots * self.full_checkpoint_reference_bytes)
        projected = (
            used_bytes
            - credit
            + snapshots * self.full_checkpoint_reference_bytes
            + reserve
            + weights
            + ledger
        )
        return {
            "status": "PASS" if projected <= ceiling else "STORAGE_BLOCKED",
            "phase": phase,
            "used_bytes": used_bytes,
            "reference_checkpoint_bytes": self.full_checkpoint_reference_bytes,
            "checkpoint_slots": snapshots,
            "growth_and_staging_reserve_bytes": reserve,
            "projected_bytes": projected,
            "ceiling_bytes": ceiling,
            **(
                {"historical_b0_diagnostic_sha256": HISTORICAL_BASELINE_SHA256}
                if self.historical_baseline
                else {}
            ),
            **(
                {
                    "production_storage_mode": PRODUCTION_STORAGE_MODE,
                    "existing_checkpoint_credit_bytes": credit,
                    "retained_weights_reserve_bytes": weights,
                    "live_ledger_reserve_bytes": ledger,
                }
                if lean_production
                else {}
            ),
        }

    def project_usage_bytes(self) -> int:
        # A single invocation counts shared inodes once across the declared roots.
        # Filesystem quota/free space is checked separately from the project cap.
        roots = tuple(dict.fromkeys(path.resolve(strict=True) for path in self.storage_roots))
        output = subprocess.run(
            ["du", "-x", "-s", "-c", "-B1", *map(str, roots)],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        total = output.splitlines()[-1].split()
        if total[1:] != ["total"]:
            raise RuntimeError("could not account for project storage")
        return int(total[0])

    def measure_storage(self, phase: str, *, lean_production: bool = False) -> dict[str, int | str]:
        projection = self.storage_projection(
            phase, self.project_usage_bytes(), lean_production=lean_production
        )
        parent = self.root
        while not parent.exists():
            parent = parent.parent
        projection["filesystem_free_bytes"] = shutil.disk_usage(parent).free
        additional = int(projection["projected_bytes"]) - int(projection["used_bytes"])
        if projection["filesystem_free_bytes"] < additional:
            projection["status"] = "STORAGE_BLOCKED"
        return projection


def validate_paired_preflights(
    baseline: dict, treatment: dict, *, git_sha: str, contract_sha256: str
) -> None:
    for arm, reading in zip(ARM_PROBABILITY, (baseline, treatment), strict=True):
        metadata = reading.get("stochastic_layer_masking") or {}
        if (
            reading.get("status") != "PASS"
            or reading.get("mode") != "preflight"
            or reading.get("world_size") != 3
            or reading.get("logical_target_count") != 168
            or reading.get("optimizer_steps") != PREFLIGHT_STEPS
            or reading.get("git_sha") != git_sha
            or reading.get("config_file_sha256") != BASE_CONFIG_SHA256
            or reading.get("dataset_manifest_sha256") != DATASET_MANIFEST_SHA256
            or reading.get("alignment_manifest_sha256") != ALIGNMENT_MANIFEST_SHA256
            or reading.get("uninterrupted_vs_resumed_next_update") != "BITWISE_EXACT"
            or reading.get("dcp_save_reload_resume_update") != "PASS"
            or reading.get("checkpoint_parameter_and_adam_restore_probe") != "PASS"
            or reading.get("checkpoint_bytes", 0) <= 0
            or reading.get("layer_masking_support_agreement") != "PASS"
            or metadata
            != {
                "experiment": RNG_DOMAIN,
                "arm": arm,
                "probability": ARM_PROBABILITY[arm],
                "contract_sha256": contract_sha256,
            }
        ):
            raise ValueError(f"Experiment B preflight failed for arm {arm}")
        rows = reading.get("layer_masking_by_rank", ())
        if len(rows) != PREFLIGHT_STEPS or any(len(row) != 3 for row in rows):
            raise ValueError(f"Experiment B preflight has incomplete mask counts for {arm}")
        probability = ARM_PROBABILITY[arm]
        for rank, owner in enumerate(("gemma", "smol", "granite")):
            counts = [step[rank] for step in rows]
            if any(
                row["model"] != owner
                or row["eligible"] != 8192 * 8
                or not 0 <= row["masked"] <= row["eligible"]
                for row in counts
            ):
                raise ValueError(f"invalid layer-mask opportunities for {arm}/{owner}")
            observed = sum(row["masked"] for row in counts)
            total = sum(row["eligible"] for row in counts)
            tolerance = 6 * math.sqrt(total * probability * (1 - probability))
            if abs(observed - total * probability) > tolerance:
                raise ValueError(f"Experiment B mask frequency failed for {arm}/{owner}")
    for key in ("initial_common_state_by_rank", "layer_masking_preflight_anchor_digests"):
        if not baseline.get(key) or baseline[key] != treatment.get(key):
            raise ValueError(f"Experiment B preflight mismatch at {key}")


def require_layer_masking_evaluation_protocol(protocol: dict) -> None:
    """Keep final results closed until the experiment's confirmatory rules are registered."""
    fields = (
        "heldout_pool_manifest_sha256",
        "semantic_sampler_manifest_sha256",
        "judge_qualification_sha256",
        "causal_budget_manifest_sha256",
        "reconstruction_noninferiority_margins",
        "interpretability_minimum_improvement",
        "causal_acceptance_criteria",
        "precision_rules_by_stage",
    )
    if protocol.get("status") != "FROZEN_RESEARCHER_APPROVED" or any(
        not protocol.get(key) for key in fields
    ):
        raise ValueError("Experiment B confirmatory protocol is not frozen")
