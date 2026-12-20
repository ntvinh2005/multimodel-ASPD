"""Three-rank baseline/optimized trainer for ASPD v3 main-2b-v1.

``benchmark`` and ``preflight`` are authorized bounded engineering modes. ``main`` remains
fail-closed on explicit authorization and exact final-preflight provenance.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import shutil
import signal
import socket
import subprocess
import time
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import yaml
from torch.nn import functional as F

from aspd.multimodel.v3.controlled_retrain import (
    configure_controlled_trainables,
    load_controlled_retrain_contract,
    reduce_controlled_shared_gradients_,
)
from aspd.multimodel.v3.data import (
    ExposureLedgerReceipt,
    HashSplitPolicy,
    SQLiteExposureLedger,
    write_json_immutable,
)
from aspd.multimodel.v3.distributed_checkpoint import (
    MainV1DistributedCheckpoint,
    capture_rng_state,
)
from aspd.multimodel.v3.encoder_auxk_factorial_config import (
    EXPERIMENT_FAMILY as ENCODER_AUXK_FACTORIAL_FAMILY,
)
from aspd.multimodel.v3.encoder_auxk_factorial_config import (
    load_encoder_auxk_factorial_config,
)
from aspd.multimodel.v3.gate_collapse_recovery_config import (
    EXPERIMENT_FAMILY as GATE_COLLAPSE_RECOVERY_FAMILY,
)
from aspd.multimodel.v3.gate_collapse_recovery_config import (
    load_gate_collapse_recovery_config,
)
from aspd.multimodel.v3.gating import ORIGINAL_ASPD_N_POOLS_TO_DEAD
from aspd.multimodel.v3.granite_normalized_config import (
    load_granite_normalized_target_config,
)
from aspd.multimodel.v3.hooks import assert_frozen_backbone, logical_weight_bias
from aspd.multimodel.v3.layer_masking import (
    ALIGNMENT_MANIFEST_SHA256 as MASKING_ALIGNMENT_SHA256,
)
from aspd.multimodel.v3.layer_masking import (
    DATASET_MANIFEST_SHA256 as MASKING_DATASET_SHA256,
)
from aspd.multimodel.v3.layer_masking import (
    HISTORICAL_BASELINE_SHA256,
    PREFLIGHT_EXECUTION_SHA,
    PRODUCTION_STORAGE_CEILING_BYTES,
    PRODUCTION_STORAGE_MODE,
    LayerMaskingRun,
    sample_layer_keep,
    validate_paired_preflights,
)
from aspd.multimodel.v3.layer_masking import (
    MILESTONE_STEPS as MASKING_MILESTONE_STEPS,
)
from aspd.multimodel.v3.layer_masking import (
    PREFLIGHT_STEPS as MASKING_PREFLIGHT_STEPS,
)
from aspd.multimodel.v3.main500m_config import (
    EXPERIMENT_FAMILY as MAIN500M_EXPERIMENT_FAMILY,
)
from aspd.multimodel.v3.main500m_config import load_main500m_config
from aspd.multimodel.v3.main500m_continuation import (
    continuation_authorized_through,
    load_continuation_authorization,
    milestone_diagnostic_due,
    milestone_pause_due,
    milestone_scientific_summary,
    next_review_exposure,
)
from aspd.multimodel.v3.main500m_monitoring import SustainedMain500MHealthMonitor
from aspd.multimodel.v3.main_2b_config import (
    MODEL_ORDER_2B,
    V3Main2BV1Config,
    load_main_2b_v1_config,
)
from aspd.multimodel.v3.main_model import (
    MainV1CaptureBatch,
    MainV1TrainableModel,
    build_adam_optimizer,
    fully_shard_main_v1,
)
from aspd.multimodel.v3.model_owned import (
    LocalCaptureBatch,
    ModelOwnedMain2B,
    build_model_owned_adam,
    model_owned_parameter_counts,
)
from aspd.multimodel.v3.model_owned_checkpoint import ModelOwnedCheckpoint
from aspd.multimodel.v3.models import load_frozen_v3_model, load_v3_tokenizer
from aspd.multimodel.v3.production_stream import (
    AlignedAnchorPool,
    ModelPoolInputs,
    PileAlignedAnchorStream,
    load_pinned_pile_dataset,
)
from aspd.multimodel.v3.registry import build_model_registry_2b
from aspd.multimodel.v3.training_capture import (
    broadcast_family_capture,
    broadcast_family_native_biases,
    capture_family_pool,
)
from aspd.multimodel.v3.two_model_config import load_two_model_scale_config
from aspd.multimodel.v3.two_model_matryoshka_config import (
    EXPERIMENT_FAMILY as TWO_MODEL_MATRYOSHKA_FAMILY,
)
from aspd.multimodel.v3.two_model_matryoshka_config import (
    load_two_model_matryoshka_config,
)

SOURCE_RANK = {key: index for index, key in enumerate(MODEL_ORDER_2B)}
CHECKPOINT_GROWTH_MINIMUM_BYTES = 16 * 1024**3


def _effective_external_resume_lineage(
    *,
    proposed: dict[str, Any] | None,
    existing: dict[str, Any] | None,
    in_place_resume: bool,
) -> dict[str, Any] | None:
    """Preserve the immutable origin of an in-place resumed run.

    ``--resume-checkpoint`` is used only when a run namespace is first created.
    Later launches select the latest complete checkpoint inside that namespace, so
    their command line correctly omits the flag.  The originating external-resume
    record nevertheless remains part of the run's immutable provenance.
    """

    return existing if in_place_resume else proposed


def _checkpoint_storage_ready(
    *,
    free_bytes: int,
    checkpoint_bytes: int,
    reserve_bytes: int,
    growth_margin_bytes: int = 0,
) -> bool:
    """Return whether an atomic replacement can preserve the recovery reserve."""

    if min(free_bytes, checkpoint_bytes, reserve_bytes, growth_margin_bytes) < 0:
        raise ValueError("checkpoint storage accounting cannot use negative byte counts")
    return free_bytes >= checkpoint_bytes + growth_margin_bytes + reserve_bytes


def _checkpoint_storage_free_bytes(checkpoint_root: Path) -> int:
    """Measure capacity before the first checkpoint directory exists.

    An external resume starts in a fresh run namespace, so the checkpoint manager's
    root is intentionally absent until its first atomic save.  Capacity belongs to
    the containing filesystem; probe the nearest existing ancestor without creating
    a directory or weakening the checkpoint overwrite guard.
    """

    probe = checkpoint_root
    while not probe.exists():
        parent = probe.parent
        if parent == probe:
            raise FileNotFoundError(
                f"checkpoint storage has no existing ancestor: {checkpoint_root}"
            )
        probe = parent
    return shutil.disk_usage(probe).free


class _PoolPrefetcher:
    """One-pool deterministic rank-zero lookahead with checkpointable buffering."""

    def __init__(
        self,
        stream: PileAlignedAnchorStream,
        *,
        pool_anchors: int,
        buffered_payload: dict[str, Any] | None = None,
    ):
        self.stream = stream
        self.pool_anchors = pool_anchors
        self.buffered_payload = buffered_payload
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="aspd-align")
        self.future: Future[dict[str, Any]] | None = None

    def _produce(self) -> dict[str, Any]:
        return self.stream.next_pool(pool_anchors=self.pool_anchors).to_payload()

    def start(self) -> None:
        if self.buffered_payload is None and self.future is None:
            self.future = self.executor.submit(self._produce)

    def next_payload(self, *, schedule_next: bool = True) -> dict[str, Any]:
        if self.buffered_payload is not None:
            payload = self.buffered_payload
            self.buffered_payload = None
        else:
            self.start()
            assert self.future is not None
            payload = self.future.result()
            self.future = None
        if schedule_next:
            self.start()
        return payload

    def checkpoint_payload(self) -> dict[str, Any] | None:
        if self.buffered_payload is None and self.future is not None:
            self.buffered_payload = self.future.result()
            self.future = None
        return self.buffered_payload

    def restore(self, payload: dict[str, Any] | None) -> None:
        if self.future is not None:
            raise RuntimeError("cannot restore stream while alignment prefetch is active")
        self.buffered_payload = payload

    def close(self) -> None:
        if self.future is not None:
            self.future.result()
            self.future = None
        self.executor.shutdown(wait=True)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=(
            "benchmark",
            "preflight",
            "resume_validation",
            "pilot",
            "main",
            "controlled",
        ),
        required=True,
    )
    parser.add_argument("--strategy", choices=("fsdp_baseline", "model_owned"), required=True)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/multimodel/aspd_v3/main_2b_v1.yaml"),
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, required=True)
    parser.add_argument("--warmup-steps", type=int, default=1)
    parser.add_argument("--profile-stages", action="store_true")
    parser.add_argument("--torch-profiler", action="store_true")
    parser.add_argument("--activation-backward-chunk", type=int)
    parser.add_argument("--matrix-backward-chunk", type=int)
    parser.add_argument("--sparse-backend", choices=("indexed", "csr", "dense"))
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--skip-checkpoint", action="store_true")
    parser.add_argument("--controlled-contract", type=Path)
    parser.add_argument("--layer-masking-config", type=Path)
    parser.add_argument("--layer-masking-arm", choices=("B0", "B1"))
    parser.add_argument("--layer-masking-storage-report", type=Path)
    parser.add_argument("--layer-masking-lean-production", action="store_true")
    parser.add_argument("--layer-masking-historical-baseline", type=Path)
    parser.add_argument(
        "--resume-checkpoint",
        type=Path,
        help="immutable external checkpoint directory for exact cross-namespace resume",
    )
    parser.add_argument(
        "--resume-validation-contract",
        type=Path,
        help="immutable bounded authorization for real cross-process resume validation",
    )
    parser.add_argument(
        "--continuation-authorization",
        type=Path,
        help="immutable researcher decision for a checkpointed health/milestone pause",
    )
    parser.add_argument("--experiment-c-authorization", type=Path)
    parser.add_argument("--experiment-c-evidence", type=Path)
    parser.add_argument("--experiment-e-assets", type=Path)
    parser.add_argument("--experiment-e-evidence", type=Path)
    parser.add_argument("--experiment-e-contract", type=Path)
    parser.add_argument("--experiment-d-admission-only", action="store_true",
                        help="Verify Experiment D receipts and live storage without CUDA or writes")
    parser.add_argument("--delta-aspd-design", type=Path)
    parser.add_argument("--delta-aspd-arm", choices=("DA0", "DA1", "DA2", "DA3"))
    parser.add_argument("--experiment-c1-arm", choices=("C1-A", "C1-B"))
    parser.add_argument("--experiment-c1-alignment", nargs=2, metavar=("PATH", "SHA256"))
    parser.add_argument("--experiment-c1-auxk-receipt", nargs=2, metavar=("PATH", "SHA256"))
    parser.add_argument("--experiment-c1-storage-ceiling", type=int)
    parser.add_argument("--experiment-c2-preflight", nargs=2, metavar=("PATH", "SHA256"))
    return parser.parse_args()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _common_state_sha256(module: torch.nn.Module) -> str:
    """Hash all baseline/treatment-common tensors without perturbing RNG state."""

    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        if name == "reconstruction_log_scale":
            continue
        digest.update(name.encode("utf-8"))
        tensor = value.detach().cpu().contiguous()
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _load_training_config(path: Path) -> Any:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("ASPD v3 training config must be a mapping")
    if payload.get("experiment_family") == "aspd_v31_experiment_c_olmo_milsub":
        raise PermissionError("Experiment C preparation has no executable optimizer entry point")
    if payload.get("experiment_family") == "aspd_v3_gemma_smol_scale_pilot":
        return load_two_model_scale_config(path)
    if payload.get("experiment_family") == TWO_MODEL_MATRYOSHKA_FAMILY:
        return load_two_model_matryoshka_config(path)
    if payload.get("experiment_family") == GATE_COLLAPSE_RECOVERY_FAMILY:
        return load_gate_collapse_recovery_config(path)
    if payload.get("experiment_family") == ENCODER_AUXK_FACTORIAL_FAMILY:
        return load_encoder_auxk_factorial_config(path)
    if payload.get("experiment_family") == MAIN500M_EXPERIMENT_FAMILY:
        return load_main500m_config(path)
    granite_overlay_bases = {
        "granite_normalized_target_baseline_v1.yaml",
        "granite_normalized_target_treatment_v1.yaml",
    }
    if (
        payload.get("experiment_family") == "aspd_v3_granite_normalized_target_v1"
        or payload.get("extends") in granite_overlay_bases
    ):
        return load_granite_normalized_target_config(path)
    return load_main_2b_v1_config(path)


def _preflight_identity_requirements(
    config: Any,
    *,
    mode: str,
    git_sha: str,
    config_file_sha256: str,
) -> dict[str, str]:
    """Return the immutable identity expected from prerequisite preflight evidence.

    Historical main/pilot contracts require the exact execution config and commit to have
    produced their preflight.  The Granite stabilization pilot is intentionally a new bounded
    overlay and later commit; its authorization instead pins the complete preflight artifact SHA
    plus the approved preflight config fingerprint.
    """

    if (
        config.experiment_family
        in {
            "aspd_v3_granite_normalized_target_v1",
            "aspd_v3_granite_normalized_target_unconstrained_decoder_v1",
        }
        and mode == "pilot"
    ):
        authorization = config.pilot_authorization
        if authorization is None:
            raise RuntimeError("Granite pilot is missing its authorization record")
        return {"config_fingerprint": authorization.preflight_config_fingerprint}
    if config.experiment_family == MAIN500M_EXPERIMENT_FAMILY:
        return {
            "execution_contract_fingerprint": config.execution_contract_fingerprint()
        }
    return {
        "git_sha": git_sha,
        "config_file_sha256": config_file_sha256,
        "config_fingerprint": config.fingerprint(),
    }


def _authorize_main500m_mode(config: Any, args: argparse.Namespace) -> None:
    """Fail closed before NCCL or source loading, with separate preflight/main gates."""

    if args.mode == "preflight":
        if args.strategy != "model_owned":
            raise RuntimeError("ASPD v3.1 bounded preflight requires model-owned execution")
        if args.skip_checkpoint:
            raise RuntimeError("ASPD v3.1 bounded preflight cannot disable checkpoint recovery")
        if args.resume_checkpoint is not None:
            raise RuntimeError("ASPD v3.1 bounded preflight cannot resume an external run")
        config.require_preflight_authorized(
            optimizer_steps=args.max_steps,
            run_dir=args.run_dir,
        )
        return
    if args.mode == "resume_validation":
        if args.strategy != "model_owned" or args.skip_checkpoint:
            raise RuntimeError(
                "ASPD v3.1 resume validation requires checkpointed model-owned execution"
            )
        if args.resume_checkpoint is None or args.resume_validation_contract is None:
            raise RuntimeError(
                "ASPD v3.1 resume validation requires its checkpoint and contract"
            )
        contract = _load_resume_validation_contract(config, args)
        if args.max_steps != int(contract["target_optimizer_step"]):
            raise RuntimeError("resume-validation target step differs from authorization")
        if args.run_dir != Path(contract["output_namespace"]):
            raise RuntimeError("resume-validation namespace differs from authorization")
        if args.run_dir.exists():
            raise RuntimeError("resume-validation refuses to overwrite its namespace")
        return
    if args.mode == "main":
        if args.strategy != "model_owned":
            raise RuntimeError("ASPD v3.1 main requires model-owned execution")
        if args.skip_checkpoint:
            raise RuntimeError("ASPD v3.1 main cannot disable checkpoint recovery")
        config.require_main_authorized()
        if args.max_steps != config.data.optimizer_steps:
            raise RuntimeError("ASPD v3.1 main requires the exact 61,036-step budget")
        return
    raise RuntimeError(
        "ASPD v3.1 main contract permits only preflight, resume_validation, or main mode"
    )


def _load_resume_validation_contract(
    config: Any, args: argparse.Namespace
) -> dict[str, Any]:
    path = args.resume_validation_contract
    if path is None or not path.is_file():
        raise RuntimeError("RESUME_VALIDATION_CONTRACT_MISSING")
    contract = json.loads(path.read_text(encoding="utf-8"))
    required = {
        "schema_version": 1,
        "status": "AUTHORIZED_BOUNDED_RESUME_VALIDATION",
        "execution_contract_fingerprint": config.execution_contract_fingerprint(),
        "source_checkpoint": str(args.resume_checkpoint),
        "output_namespace": str(args.run_dir),
        "target_optimizer_step": args.max_steps,
    }
    mismatch = {
        key: {"expected": value, "observed": contract.get(key)}
        for key, value in required.items()
        if contract.get(key) != value
    }
    authorization_reference = contract.get("authorization_reference")
    if not isinstance(authorization_reference, str) or not authorization_reference.strip():
        mismatch["authorization_reference"] = "missing"
    checkpoint = Path(str(contract.get("source_checkpoint", "")))
    manifest = checkpoint / "manifest.json"
    preflight_report = Path(str(contract.get("preflight_report", "")))
    for label, artifact, expected_sha in (
        ("source_checkpoint_manifest", manifest, contract.get("source_checkpoint_manifest_sha256")),
        ("preflight_report", preflight_report, contract.get("preflight_report_sha256")),
    ):
        if not artifact.is_file():
            mismatch[label] = "missing"
        elif _sha256(artifact) != expected_sha:
            mismatch[label] = "sha256 mismatch"
    if mismatch:
        raise RuntimeError(f"RESUME_VALIDATION_CONTRACT_INVALID: {mismatch}")
    return contract


def _git_sha() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], check=True, text=True, capture_output=True
    ).stdout.strip()


def _require_clean_worktree() -> str:
    status = subprocess.run(
        ["git", "status", "--porcelain"],
        check=True,
        text=True,
        capture_output=True,
    ).stdout
    if status:
        raise RuntimeError("2B benchmark/preflight requires a clean Git worktree")
    return _git_sha()


def _init_distributed() -> tuple[int, int, torch.device]:
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    # Rank 0 transactionally snapshots the exact-resume SQLite state while the
    # other owners wait at a barrier.  Lustre latency can exceed NCCL's default
    # ten-minute timeout even though checkpoint progress is healthy.
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(hours=1))
    return dist.get_rank(), dist.get_world_size(), device


def _broadcast_object(value: Any, source: int = 0) -> Any:
    values = [value]
    dist.broadcast_object_list(values, src=source)
    return values[0]


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _record_continuation_authorization(path: Path, payload: dict[str, Any]) -> None:
    """Append one decision exactly once, rejecting conflicting audit records."""

    existing = []
    if path.is_file():
        existing = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    for record in existing:
        if record.get("artifact_sha256") == payload["artifact_sha256"]:
            if record != payload:
                raise ValueError("continuation authorization audit record changed")
            return
        if record.get("accepted_exposures") == payload["accepted_exposures"]:
            raise ValueError("conflicting continuation authorization for one paused exposure")
    _append_jsonl(path, payload)


def _start_gpu_telemetry(path: Path) -> tuple[subprocess.Popen[str], Any]:
    handle = path.open("x", encoding="utf-8")
    query = ",".join(
        (
            "timestamp",
            "index",
            "utilization.gpu",
            "utilization.memory",
            "memory.used",
            "power.draw",
            "clocks.sm",
        )
    )
    process = subprocess.Popen(
        [
            "nvidia-smi",
            f"--query-gpu={query}",
            "--format=csv,noheader,nounits",
            "-l",
            "1",
        ],
        stdout=handle,
        stderr=subprocess.STDOUT,
        text=True,
    )
    return process, handle


def _stop_gpu_telemetry(process: subprocess.Popen[str], handle: Any) -> None:
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)
    handle.close()


def _summarize_gpu_telemetry(path: Path) -> dict[str, dict[str, float | int]]:
    columns = (
        "gpu_utilization_percent_mean",
        "memory_utilization_percent_mean",
        "memory_used_mib_mean",
        "power_watts_mean",
        "sm_clock_mhz_mean",
    )
    values: dict[str, list[list[float]]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 7:
            continue
        try:
            row = [float(value) for value in parts[2:]]
        except ValueError:
            continue
        values.setdefault(parts[1], []).append(row)
    result: dict[str, dict[str, float | int]] = {}
    for index, rows in values.items():
        result[index] = {"samples": len(rows)}
        result[index].update(
            {
                name: sum(row[column] for row in rows) / len(rows)
                for column, name in enumerate(columns)
            }
        )
    return result


def _read_manifest(path: Path, kind: str) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("kind") != kind:
        raise ValueError(f"unexpected manifest kind: {path}")
    digest = payload.get("manifest_sha256")
    unhashed = dict(payload)
    unhashed.pop("manifest_sha256", None)
    observed = hashlib.sha256(
        json.dumps(unhashed, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if digest != observed:
        raise ValueError(f"manifest checksum mismatch: {path}")
    return payload


def _validate_main500m_alignment_manifest(
    config: Any,
    alignment_manifest: dict[str, Any],
    *,
    dataset_manifest_sha256: str,
) -> None:
    """Bind v3.1 execution to the canonical three-tokenizer alignment contract."""

    expected = {
        "schema_version": 4,
        "dataset_manifest_sha256": dataset_manifest_sha256,
        "model_order": list(config.architecture.model_order),
        "canonical_text": "identity",
        "alignment": config.data.canonical_text_policy,
        "alignment_acceptance": config.data.alignment_acceptance,
        "sequence_length_native_tokens_per_model": config.data.sequence_length,
        "tokenizers": [
            {
                "model_key": model.key,
                "tokenizer_id": model.tokenizer_id,
                "tokenizer_revision": model.tokenizer_revision,
            }
            for model in config.models
        ],
    }
    mismatch = {
        key: {"expected": value, "observed": alignment_manifest.get(key)}
        for key, value in expected.items()
        if alignment_manifest.get(key) != value
    }
    if mismatch:
        raise ValueError(f"ASPD v3.1 alignment manifest contract mismatch: {mismatch}")


def _pad_id(tokenizer: Any) -> int:
    value = tokenizer.pad_token_id
    if value is None:
        value = tokenizer.eos_token_id
    if value is None:
        raise ValueError("tokenizer exposes neither padding nor EOS token")
    return int(value)


def _load_sources(
    rank: int,
    registry: Any,
    device: torch.device,
    local_files_only: bool,
    *,
    model_order: tuple[str, ...],
):
    local_key = model_order[rank]
    tokenizer = load_v3_tokenizer(registry[local_key], local_files_only=local_files_only)
    loaded = load_frozen_v3_model(registry[local_key], device, local_files_only=local_files_only)
    alignment_tokenizers = None
    if rank == 0:
        alignment_tokenizers = {
            key: tokenizer
            if key == local_key
            else load_v3_tokenizer(registry[key], local_files_only=local_files_only)
            for key in model_order
        }
    return local_key, tokenizer, loaded, alignment_tokenizers


def _real_source_correctness_smoke(
    local_key: str,
    tokenizer: Any,
    loaded: Any,
    registry: Any,
    device: torch.device,
) -> dict[str, Any]:
    """Verify all 56 native projections, hook removal, and early-exit parity."""

    layout = registry[local_key]
    assert_frozen_backbone(loaded.forward_model)
    encoded = tokenizer(
        "ASPD hook parity: Unicode café — code x += 1.",
        add_special_tokens=True,
        return_attention_mask=True,
    )
    ids = tuple(int(value) for value in encoded["input_ids"])
    mask = tuple(int(value) for value in encoded["attention_mask"])
    anchor_count = min(8, len(ids))
    pool = ModelPoolInputs(
        input_ids=(ids,),
        attention_masks=(mask,),
        anchor_document_indices=(0,) * anchor_count,
        anchor_token_indices=tuple(range(anchor_count)),
    )
    model_inputs = {
        "input_ids": torch.tensor([ids], dtype=torch.long, device=device),
        "attention_mask": torch.tensor([mask], dtype=torch.long, device=device),
    }
    with torch.inference_mode():
        before = loaded.forward_model(
            **model_inputs, use_cache=False, return_dict=True
        ).logits.detach()
    full = capture_family_pool(
        loaded.forward_model,
        layout,
        pool,
        pad_token_id=_pad_id(tokenizer),
        device=device,
        early_exit=False,
    )
    early = capture_family_pool(
        loaded.forward_model,
        layout,
        pool,
        pad_token_id=_pad_id(tokenizer),
        device=device,
        early_exit=True,
    )
    with torch.inference_mode():
        after = loaded.forward_model(
            **model_inputs, use_cache=False, return_dict=True
        ).logits.detach()
    torch.testing.assert_close(after, before, rtol=0, atol=0)
    maximum_projection_error = 0.0
    for target in layout.targets():
        weight, bias, _path = logical_weight_bias(loaded.forward_model, target)
        expected = F.linear(full.matrix_inputs[target.key], weight, bias)
        observed = full.matrix_outputs[target.key]
        torch.testing.assert_close(observed, expected, rtol=2e-2, atol=2e-2)
        maximum_projection_error = max(
            maximum_projection_error,
            float((observed.float() - expected.float()).abs().max()),
        )
        torch.testing.assert_close(
            early.matrix_inputs[target.key], full.matrix_inputs[target.key], rtol=0, atol=0
        )
        torch.testing.assert_close(
            early.matrix_outputs[target.key], full.matrix_outputs[target.key], rtol=0, atol=0
        )
    for full_values, early_values in (
        (full.residual_pre, early.residual_pre),
        (full.residual_mid, early.residual_mid),
    ):
        for full_value, early_value in zip(full_values, early_values, strict=True):
            torch.testing.assert_close(early_value, full_value, rtol=0, atol=0)
    assert_frozen_backbone(loaded.forward_model)
    return {
        "model": local_key,
        "status": "PASS",
        "targets": len(layout.targets()),
        "early_exit_capture_parity": "PASS",
        "hook_forward_immutability": "PASS",
        "frozen_parameters": "PASS",
        "maximum_native_projection_absolute_error": maximum_projection_error,
    }


def _capture_local(
    pool: AlignedAnchorPool,
    *,
    local_key: str,
    tokenizer: Any,
    loaded: Any,
    registry: Any,
    device: torch.device,
    early_exit: bool,
) -> LocalCaptureBatch:
    family = capture_family_pool(
        loaded.forward_model,
        registry[local_key],
        pool.models[local_key],
        pad_token_id=_pad_id(tokenizer),
        device=device,
        early_exit=early_exit,
    )
    return LocalCaptureBatch(
        model_key=local_key,
        activations={"pre": family.residual_pre, "mid": family.residual_mid},
        matrix_inputs=family.matrix_inputs,
        matrix_outputs=family.matrix_outputs,
        valid_anchors=torch.ones(1, pool.anchor_count, dtype=torch.bool, device=device),
    )


def _capture_fsdp(
    pool: AlignedAnchorPool,
    *,
    rank: int,
    local_key: str,
    tokenizer: Any,
    loaded: Any,
    registry: Any,
    device: torch.device,
) -> MainV1CaptureBatch:
    activations: dict[str, dict[str, Any]] = {"pre": {}, "mid": {}}
    matrix_inputs: dict[str, torch.Tensor] = {}
    matrix_outputs: dict[str, torch.Tensor] = {}
    for key in MODEL_ORDER_2B:
        source = SOURCE_RANK[key]
        local = None
        if rank == source:
            local = capture_family_pool(
                loaded.forward_model,
                registry[key],
                pool.models[key],
                pad_token_id=_pad_id(tokenizer),
                device=device,
                early_exit=False,
            )
        family = broadcast_family_capture(
            local,
            registry[key],
            anchor_count=pool.anchor_count,
            source_rank=source,
            device=device,
        )
        activations["pre"][key] = family.residual_pre
        activations["mid"][key] = family.residual_mid
        matrix_inputs.update(family.matrix_inputs)
        matrix_outputs.update(family.matrix_outputs)
    return MainV1CaptureBatch(
        activations=activations,
        matrix_inputs=matrix_inputs,
        matrix_outputs=matrix_outputs,
        valid_anchors=torch.ones(1, pool.anchor_count, dtype=torch.bool, device=device),
    )


def _chunked(iterator, size: int):
    while True:
        values = list(itertools.islice(iterator, size))
        if not values:
            return
        yield values


def _model_owned_backward(
    model: ModelOwnedMain2B,
    capture: LocalCaptureBatch,
    config: V3Main2BV1Config,
    *,
    pool_scale: float,
    activation_backward_chunk: int,
    matrix_backward_chunk: int,
    auxk_may_be_active: bool,
    collect_diagnostics: bool = False,
    layer_keep: torch.Tensor | None = None,
    verify_shared_support: bool = False,
    update_gate_statistics: bool = True,
    delta_training=None,
) -> dict[str, float]:
    scores, sparse, continuous_support, binary_support = model.encode(
        capture,
        collect_diagnostics=collect_diagnostics,
        layer_keep=layer_keep,
        update_statistics=update_gate_statistics,
    )
    if verify_shared_support:
        support_digests = {
            site: hashlib.sha256(
                (sparse[site].values > 0).nonzero().cpu().numpy().tobytes()
            ).hexdigest()
            for site in ("pre", "mid")
        }
        peers = [None] * dist.get_world_size()
        dist.all_gather_object(peers, support_digests)
        if any(value != support_digests for value in peers):
            raise RuntimeError("Shared BatchTopK support differs across ranks")
    activation_values: list[torch.Tensor] = []
    auxk_values: list[torch.Tensor] = []
    details: dict[str, torch.Tensor] = {}
    activation_chunks = math.ceil(16 / activation_backward_chunk)
    activation_diagnostics: dict[str, float] | None = {} if collect_diagnostics else None
    terms = model.activation_loss_terms(
        capture,
        scores,
        sparse,
        continuous_support,
        auxk_may_be_active=auxk_may_be_active,
        diagnostics=activation_diagnostics,
    )
    for chunk_index, chunk in enumerate(_chunked(terms, activation_backward_chunk)):
        with torch.profiler.record_function("aspd/activation_chunk_forward_backward"):
            loss = sum(
                coefficient * (activation + config.architecture.auxk_coefficient * auxk)
                for _name, activation, auxk, coefficient in chunk
            )
            (loss * pool_scale).backward(retain_graph=chunk_index + 1 < activation_chunks)
        activation_values.extend(
            (coefficient * value).detach().float() for _, value, _, coefficient in chunk
        )
        auxk_values.extend(
            (coefficient * value).detach().float() for _, _, value, coefficient in chunk
        )
        for name, activation, auxk, _coefficient in chunk:
            details[f"loss/activation/{name}"] = activation.detach().float()
            details[f"loss/auxk/{name}"] = auxk.detach().float()

    internal_values: list[torch.Tensor] = []
    for chunk in _chunked(
        model.internal_loss_terms(
            capture,
            binary_support,
            dense_code={site: value.values for site, value in sparse.items()},
        ),
        matrix_backward_chunk,
    ):
        with torch.profiler.record_function("aspd/internal_chunk_forward_backward"):
            loss = sum(coefficient * value for _key, _site, value, coefficient in chunk)
            (loss * pool_scale).backward()
        internal_values.extend(
            (coefficient * value).detach().float() for _, _, value, coefficient in chunk
        )
        for name, _site, value, _coefficient in chunk:
            details[f"loss/internal/{name}"] = value.detach().float()
    tensors = {
        "activation": torch.stack(activation_values).sum(),
        "auxk": torch.stack(auxk_values).sum(),
        "internal": torch.stack(internal_values).sum(),
        **details,
    }
    names = tuple(tensors)
    values = torch.stack(tuple(tensors.values())).tolist()
    result = dict(zip(names, values, strict=True))
    if collect_diagnostics:
        for site, values_by_name in model.latest_gate_diagnostics.items():
            for name, value in values_by_name.items():
                result[f"diagnostic/gate/{site}/{model.local_model_key}/{name}"] = float(value)
        assert activation_diagnostics is not None
        result.update(
            {
                f"diagnostic/activation/{name}": value
                for name, value in activation_diagnostics.items()
            }
        )
    result["total"] = (
        result["activation"]
        + config.architecture.auxk_coefficient * result["auxk"]
        + result["internal"]
    )
    if delta_training is not None:
        measured = delta_training.backward(
            capture, binary_support, {site: value.values for site, value in sparse.items()}, pool_scale,
        )
        # Both owners differentiate the joint loss locally. Count its scalar only once in reporting.
        result["delta"] = measured if dist.get_rank() == 0 else 0.0
        result["total"] += delta_training.coefficient * result["delta"]
    return result


def _controlled_activation_backward(
    model: ModelOwnedMain2B,
    capture: LocalCaptureBatch,
    config: V3Main2BV1Config,
    *,
    pool_scale: float,
    activation_backward_chunk: int,
) -> dict[str, float]:
    """Activation-only continuation with frozen rank-one matrix factors."""

    scores, sparse, continuous_support, _binary_support = model.encode(capture)
    activation_values: list[torch.Tensor] = []
    auxk_values: list[torch.Tensor] = []
    details: dict[str, torch.Tensor] = {}
    terms = list(
        model.activation_loss_terms(
            capture,
            scores,
            sparse,
            continuous_support,
            auxk_may_be_active=True,
        )
    )
    chunks = list(_chunked(iter(terms), activation_backward_chunk))
    for chunk_index, chunk in enumerate(chunks):
        loss = sum(
            coefficient * (activation + config.architecture.auxk_coefficient * auxk)
            for _name, activation, auxk, coefficient in chunk
        )
        (loss * pool_scale).backward(retain_graph=chunk_index + 1 < len(chunks))
        activation_values.extend(
            (coefficient * value).detach().float() for _, value, _, coefficient in chunk
        )
        auxk_values.extend(
            (coefficient * value).detach().float() for _, _, value, coefficient in chunk
        )
        for name, activation, auxk, _coefficient in chunk:
            details[f"loss/activation/{name}"] = activation.detach().float()
            details[f"loss/auxk/{name}"] = auxk.detach().float()
    activation = torch.stack(activation_values).sum()
    auxk = torch.stack(auxk_values).sum()
    result = {
        "activation": float(activation),
        "auxk": float(auxk),
        "internal": 0.0,
        **{name: float(value) for name, value in details.items()},
    }
    result["total"] = result["activation"] + config.architecture.auxk_coefficient * result["auxk"]
    return result


def _fsdp_backward(model, capture: MainV1CaptureBatch, pool_index: int) -> dict[str, float]:
    model.set_requires_gradient_sync(pool_index == 3, recurse=True)
    scores, sparse, binary = model.encode(capture)
    activation = 0.0
    auxk = 0.0
    for index, (_prefix, value, auxiliary, coefficient) in enumerate(
        model.activation_loss_terms(capture, scores, sparse)
    ):
        ((coefficient * (value + 0.03125 * auxiliary)) / 4).backward(retain_graph=index + 1 < 48)
        activation += float((coefficient * value).detach().float())
        auxk += float((coefficient * auxiliary).detach().float())
    internal = 0.0
    for _key, _site, value, coefficient in model.internal_loss_terms(capture, binary):
        (coefficient * value / 4).backward()
        internal += float((coefficient * value).detach().float())
    return {
        "activation": activation,
        "auxk": auxk,
        "internal": internal,
        "total": activation + 0.03125 * auxk + internal,
    }


def _finite_gradients(model: torch.nn.Module) -> dict[str, Any]:
    gradients = []
    missing = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if parameter.grad is None:
            missing.append(name)
        else:
            gradients.append(parameter.grad)
    if any(type(gradient).__name__ == "DTensor" for gradient in gradients):
        nonfinite = any(not bool(torch.isfinite(gradient).all()) for gradient in gradients)
        return {
            "status": "PASS" if not missing and not nonfinite else "FAIL",
            "missing": missing,
            "nonfinite": nonfinite,
        }
    found_inf = torch.zeros((), device=next(model.parameters()).device)
    inverse_scale = torch.ones((), device=found_inf.device)
    if gradients:
        torch._amp_foreach_non_finite_check_and_unscale_(gradients, found_inf, inverse_scale)
    return {
        "status": "PASS" if not missing and not bool(found_inf.item()) else "FAIL",
        "missing": missing,
        "nonfinite": bool(found_inf.item()),
    }


@torch.no_grad()
def _gradient_norm_report(model: torch.nn.Module, *, rank: int) -> dict[str, Any]:
    """Measure model-owned gradient groups only on scheduled monitoring steps."""

    groups = {
        "local_encoder": model.local_encoders,
        "shared_encoder": model.shared_encoders,
        "activation_decoder": model.activation_banks,
        "rank_one": model.matrix_bank,
    }
    l2: dict[str, float] = {}
    for name, module in groups.items():
        squared = torch.zeros((), dtype=torch.float64, device=next(model.parameters()).device)
        for parameter in module.parameters():
            if parameter.grad is not None:
                squared.add_(parameter.grad.detach().double().square().sum())
        l2[name] = float(squared.sqrt().cpu())
    return {"rank": rank, "model": model.local_model_key, "l2": l2}


def _timed(profile: bool, values: dict[str, float], name: str):
    class Timer:
        def __enter__(self):
            if profile:
                torch.cuda.synchronize()
            self.started = time.perf_counter()
            torch.cuda.nvtx.range_push(name)
            return self

        def __exit__(self, exc_type, exc, traceback):
            torch.cuda.nvtx.range_pop()
            if profile:
                torch.cuda.synchronize()
                values[name] = values.get(name, 0.0) + time.perf_counter() - self.started

    return Timer()


def _update_exact_state_digest(digest: Any, value: Any, path: str) -> None:
    """Hash nested training state without materializing whole GPU tensors on CPU."""

    digest.update(path.encode("utf-8"))
    digest.update(b"\0")
    if isinstance(value, torch.Tensor):
        tensor = value.detach().contiguous()
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(json.dumps(list(tensor.shape), separators=(",", ":")).encode())
        raw = tensor.reshape(-1).view(torch.uint8).reshape(-1)
        chunk_bytes = 64 * 1024 * 1024
        for start in range(0, raw.numel(), chunk_bytes):
            chunk = raw[start : start + chunk_bytes].cpu().numpy()
            digest.update(memoryview(chunk))
        return
    if isinstance(value, dict):
        for key in sorted(value, key=lambda item: (type(item).__name__, repr(item))):
            _update_exact_state_digest(digest, value[key], f"{path}/{key!r}")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _update_exact_state_digest(digest, item, f"{path}/{index}")
        return
    digest.update(json.dumps(value, sort_keys=True, default=repr).encode("utf-8"))


def _exact_training_state_digest(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
) -> str:
    digest = hashlib.sha256()
    _update_exact_state_digest(digest, model.state_dict(), "model")
    for site, gate in getattr(model, "gates", {}).items():
        thresholds = getattr(gate, "partition_thresholds", None)
        if thresholds is not None:
            _update_exact_state_digest(digest, thresholds, f"delta-aspd-thresholds/{site}")
    _update_exact_state_digest(digest, optimizer.state_dict(), "optimizer")
    _update_exact_state_digest(digest, scheduler.state_dict(), "scheduler")
    _update_exact_state_digest(digest, capture_rng_state(), "rng")
    return digest.hexdigest()


def _module_state_digest(module: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    _update_exact_state_digest(digest, module.state_dict(), "module")
    return digest.hexdigest()


def _canonical_metric_rows(
    raw_rows: list[dict[str, Any]],
    *,
    exact_replay_step: int | None,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    if not raw_rows:
        raise RuntimeError("training produced no metric rows")
    grouped: dict[int, list[dict[str, Any]]] = {}
    for row in raw_rows:
        grouped.setdefault(int(row["step"]), []).append(row)
    replay_evidence = None
    if exact_replay_step is not None:
        unexpected = {
            step: len(rows)
            for step, rows in grouped.items()
            if len(rows) != (2 if step == exact_replay_step else 1)
        }
        if unexpected or exact_replay_step not in grouped:
            raise RuntimeError(
                "exact-resume metric replay multiplicity mismatch: "
                f"expected_step={exact_replay_step}, observed={unexpected}"
            )
        reference, resumed = grouped[exact_replay_step]
        compared_fields = (
            "ordered_anchor_ids_sha256",
            "accepted_exposures",
            "unique_anchors",
            "repeated_exposures",
        )
        mismatch = {
            field: {"uninterrupted": reference.get(field), "resumed": resumed.get(field)}
            for field in compared_fields
            if reference.get(field) != resumed.get(field)
        }
        if mismatch:
            raise RuntimeError(f"exact-resume data replay mismatch: {mismatch}")
        replay_evidence = {
            "step": exact_replay_step,
            **{field: resumed[field] for field in compared_fields},
        }
    rows = [grouped[step][-1] for step in sorted(grouped)]
    return rows, replay_evidence


def _authorize_layer_masking(args: argparse.Namespace, git_sha: str) -> LayerMaskingRun | None:
    options = (args.layer_masking_config, args.layer_masking_arm, args.layer_masking_storage_report)
    if not any(options):
        if args.layer_masking_lean_production or args.layer_masking_historical_baseline:
            raise ValueError("lean production and historical baseline require Experiment B")
        return None
    if not all(options):
        raise ValueError("Experiment B requires config, arm, and a Slurm storage audit")
    run = LayerMaskingRun.load(
        args.layer_masking_config,
        args.config,
        args.layer_masking_arm,
        historical_baseline=args.layer_masking_historical_baseline,
    )
    expected_steps = MASKING_PREFLIGHT_STEPS if args.mode == "preflight" else MASKING_MILESTONE_STEPS[-1]
    if (
        args.run_dir != run.run_dir(args.mode)
        or args.max_steps != expected_steps
        or args.strategy != "model_owned"
        or args.skip_checkpoint
        or args.resume_checkpoint is not None
    ):
        raise ValueError("Experiment B requires the frozen mode, namespace, and exact step budget")
    if args.mode == "preflight" and args.continuation_authorization is not None:
        raise ValueError("Experiment B preflight has no continuation path")
    if args.mode == "preflight" and args.run_dir.exists():
        raise ValueError("Experiment B preflight output already exists")
    if args.mode == "main" and args.run_dir.exists() and not sorted(
        args.run_dir.glob("checkpoints/step-*/COMPLETE")
    ):
        raise ValueError("Experiment B cannot resume an existing directory without a complete checkpoint")
    job_id = os.environ.get("SLURM_JOB_ID")
    audit = json.loads(args.layer_masking_storage_report.read_text())
    expected = run.storage_projection(
        args.mode, int(audit["used_bytes"]), lean_production=args.layer_masking_lean_production
    )
    if (
        not job_id
        or audit.get("slurm_job_id") != job_id
        or audit.get("git_sha") != git_sha
        or audit.get("contract_sha256") != run.config_sha256
        or any(audit.get(key) != value for key, value in expected.items())
        or expected["status"] != "PASS"
        or int(audit["filesystem_free_bytes"]) < expected["projected_bytes"] - expected["used_bytes"]
    ):
        raise RuntimeError("Experiment B project storage admission failed")
    if args.mode == "main":
        reports = [
            json.loads((run.root / "preflight" / arm / "preflight_report.json").read_text())
            for arm in ("B0", "B1")
        ]
        validate_paired_preflights(
            *reports,
            git_sha=PREFLIGHT_EXECUTION_SHA if args.layer_masking_lean_production else git_sha,
            contract_sha256=run.config_sha256,
        )
        if args.layer_masking_lean_production and run.arm == "B1" and not run.historical_baseline:
            peer_receipt = run.root / "main" / "B0" / "FINAL_WEIGHTS.json"
            peer = json.loads(peer_receipt.read_text())
            weights = run.root / "main" / "B0" / "weights" / f"step-{MASKING_MILESTONE_STEPS[-1]:09d}"
            marker = json.loads((weights / "COMPLETE").read_text())
            if (
                peer.get("status") != "PASS"
                or peer.get("source_git_sha") != git_sha
                or peer.get("removed_full_checkpoints") is not True
                or marker["manifest_sha256"] != _sha256(weights / "manifest.json")
                or peer["weights_manifest_sha256"] != marker["manifest_sha256"]
            ):
                raise ValueError("B1 requires B0's sealed compact final weights and reclaimed rolling storage")
    return run


def main() -> None:
    args = _parse_args()
    git_sha = _require_clean_worktree()
    layer_masking = _authorize_layer_masking(args, git_sha)
    from aspd.multimodel.v3.experiment_c import FAMILY as EXPERIMENT_C_FAMILY
    from aspd.multimodel.v3.experiment_c1 import FAMILY as EXPERIMENT_C1_FAMILY
    from aspd.multimodel.v3.experiment_c2 import FAMILY as EXPERIMENT_C2_FAMILY
    from aspd.multimodel.v3.experiment_d import FAMILY as EXPERIMENT_D_FAMILY
    from aspd.multimodel.v3.experiment_e_gemma4 import FAMILY as EXPERIMENT_E_FAMILY

    experiment_c = None
    config_identity = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    experiment_d = (
        isinstance(config_identity, dict)
        and config_identity.get("experiment_family") == EXPERIMENT_D_FAMILY
    )
    experiment_e = (
        isinstance(config_identity, dict)
        and config_identity.get("experiment_family") == EXPERIMENT_E_FAMILY
    )
    e_arguments = (args.experiment_e_assets, args.experiment_e_evidence, args.experiment_e_contract)
    if not experiment_e and any(e_arguments):
        raise PermissionError("Experiment E inputs require its dedicated configuration")
    d_delta = args.delta_aspd_design is not None or args.delta_aspd_arm is not None
    delta_aspd = d_delta or experiment_e
    if d_delta and (not experiment_d or args.delta_aspd_design is None or args.delta_aspd_arm is None):
        raise PermissionError("Delta-ASPD requires its design, arm and original Experiment D config")
    if args.experiment_d_admission_only and not experiment_d:
        raise PermissionError("Experiment D admission-only check requires its dedicated configuration")
    capture_ablation = (
        isinstance(config_identity, dict)
        and config_identity.get("experiment_family") == EXPERIMENT_C2_FAMILY
    )
    matched_sources = (
        isinstance(config_identity, dict)
        and config_identity.get("experiment_family") in (EXPERIMENT_C1_FAMILY, EXPERIMENT_C2_FAMILY)
    )
    if args.experiment_c2_preflight is not None and not capture_ablation:
        raise PermissionError("C.2 preflight evidence requires its dedicated configuration")
    if not matched_sources and any((
        args.experiment_c1_arm, args.experiment_c1_alignment, args.experiment_c1_auxk_receipt,
        args.experiment_c1_storage_ceiling is not None,
    )):
        raise PermissionError("Experiment C.1 arguments require its dedicated configuration")
    if (
        isinstance(config_identity, dict)
        and (config_identity.get("experiment_family") == EXPERIMENT_C_FAMILY or matched_sources or experiment_d or experiment_e)
    ):
        from aspd.multimodel.v3.experiment_c_training import TrainingBridge

        if layer_masking is not None or args.continuation_authorization is not None:
            raise PermissionError("historical authorization paths cannot admit Experiment C")
        if experiment_e:
            from aspd.multimodel.v3.experiment_e_training import ExperimentEBridge

            if args.experiment_c_authorization or args.experiment_c_evidence:
                raise PermissionError("Experiment C authorization cannot be used for Experiment E")
            experiment_c = ExperimentEBridge(args.config, args, git_sha)
        elif experiment_d:
            from aspd.multimodel.v3.experiment_c2 import save_initial_readouts, save_probe
            from aspd.multimodel.v3.experiment_d import (
                EXTRA_DIAGNOSTICS as EXTRA_DIAGNOSTIC_STEPS,
            )
            from aspd.multimodel.v3.experiment_d import (
                PROBE_STEPS,
                ExperimentDBridge,
            )

            if delta_aspd:
                from aspd.multimodel.v3.delta_aspd_training import DeltaBridge

                experiment_c = DeltaBridge(args.config, args, git_sha)
            else:
                experiment_c = ExperimentDBridge(args.config, args, git_sha)
        elif capture_ablation:
            from aspd.multimodel.v3.experiment_c2 import (
                EXTRA_DIAGNOSTIC_STEPS,
                PROBE_STEPS,
                CaptureBoundaryBridge,
                save_initial_readouts,
                save_probe,
            )

            experiment_c = CaptureBoundaryBridge(args.config, args, git_sha)
        elif matched_sources:
            from aspd.multimodel.v3.experiment_c1 import MatchedTrainingBridge

            experiment_c = MatchedTrainingBridge(args.config, args, git_sha)
        else:
            experiment_c = TrainingBridge(args.config, args, git_sha)
        config = experiment_c.config
        if args.experiment_d_admission_only:
            storage = experiment_c.verify_initial_storage()
            print(json.dumps(storage, indent=2, sort_keys=True))
            if not storage["ready"]:
                raise PermissionError("Experiment D measured storage admission failed")
            return
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.use_deterministic_algorithms(True)
        if experiment_e:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        if (
            int(os.environ.get("WORLD_SIZE", "0")) != 2
            or torch.cuda.device_count() != 2
            or any("B200" not in torch.cuda.get_device_name(index) for index in range(2))
        ):
            raise PermissionError("This experiment requires a two-rank, two-B200 allocation")
    else:
        if args.experiment_c_authorization is not None or args.experiment_c_evidence is not None:
            raise PermissionError("Experiment C authorization has a different experiment identity")
        config = _load_training_config(args.config)
    if layer_masking is not None:
        config.validate_three_way_alignment_evidence()
    elif config.experiment_family == MAIN500M_EXPERIMENT_FAMILY:
        # This happens before NCCL initialization or any source-model/tokenizer load.
        _authorize_main500m_mode(config, args)
    elif args.continuation_authorization is not None:
        raise ValueError(
            "--continuation-authorization is valid only for ASPD v3.1 main execution"
        )
    resume_validation_contract = (
        _load_resume_validation_contract(config, args)
        if args.mode == "resume_validation"
        else None
    )
    rank, world, device = _init_distributed()
    if experiment_c is not None:
        initial_storage = _broadcast_object(
            experiment_c.verify_initial_storage() if rank == 0 else None
        )
        if not initial_storage["ready"]:
            raise PermissionError(f"Experiment C live storage admission failed: {initial_storage}")
    if config.experiment_family in {
        "aspd_v3_granite_normalized_target_v1",
        "aspd_v3_granite_normalized_target_unconstrained_decoder_v1",
    }:
        if args.strategy != config.runtime.strategy:
            raise RuntimeError("Granite normalized-target runtime strategy changed")
        if args.mode == "preflight":
            if not config.gpu_preflight_authorized:
                raise RuntimeError("Granite normalized-target preflight is not authorized")
            if (
                config.preflight_authorization is None
                or args.max_steps != config.preflight_authorization.optimizer_steps
            ):
                raise RuntimeError("Granite normalized-target preflight must run exactly three steps")
        elif args.mode == "pilot":
            authorization = config.pilot_authorization
            if not config.short_pilot_authorized or authorization is None:
                raise RuntimeError("Granite normalized-target pilot is not authorized")
            if args.max_steps != authorization.optimizer_steps:
                raise RuntimeError("Granite pilot step budget differs from its authorization")
            preflight_path = Path(config.runtime.preflight_evidence)
            if _sha256(preflight_path) != authorization.preflight_report_sha256:
                raise RuntimeError("Granite pilot preflight evidence checksum mismatch")
            preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
            if (
                preflight.get("status") != "PASS"
                or preflight.get("config_fingerprint")
                != authorization.preflight_config_fingerprint
            ):
                raise RuntimeError("Granite pilot preflight evidence is not the authorized PASS")
            for artifact in authorization.gate_evidence:
                path = Path(artifact["path"])
                if not path.is_file() or _sha256(path) != artifact["sha256"]:
                    raise RuntimeError(
                        f"Granite pilot gate evidence checksum mismatch: {artifact['name']}"
                    )
        else:
            raise RuntimeError(
                "Granite normalized-target family is authorized only for bounded preflight/pilot"
            )
    elif config.experiment_family == ENCODER_AUXK_FACTORIAL_FAMILY:
        if args.strategy != "model_owned":
            raise RuntimeError("encoder/AuxK factorial requires model-owned execution")
        if args.mode == "benchmark":
            if args.max_steps != config.preflight_authorization.optimizer_steps:
                raise RuntimeError("factorial engineering smoke must run exactly three steps")
            if not args.skip_checkpoint:
                raise RuntimeError("factorial engineering smoke must skip checkpoint creation")
        elif args.mode == "pilot":
            if args.max_steps != config.pilot_authorization.optimizer_steps:
                raise RuntimeError("factorial screen must run exactly 256 steps")
        else:
            raise RuntimeError("encoder/AuxK factorial is limited to benchmark and pilot modes")
    elif config.experiment_family == TWO_MODEL_MATRYOSHKA_FAMILY:
        if args.strategy != "model_owned":
            raise RuntimeError("two-model Matryoshka ablation requires model-owned execution")
        if tuple(config.architecture.model_order) != ("gemma", "smol"):
            raise RuntimeError("two-model Matryoshka ablation model order changed")
        if any("qwen" in model.model_id.lower() for model in config.models):
            raise RuntimeError("Qwen is forbidden in the two-model Matryoshka ablation")
        if args.mode == "preflight":
            if args.max_steps != 3 or args.skip_checkpoint:
                raise RuntimeError("Matryoshka preflight requires three checkpointed steps")
        elif args.mode == "pilot":
            if args.max_steps != 1221 or args.skip_checkpoint:
                raise RuntimeError("Matryoshka pilot requires 1,221 checkpointed steps")
            preflight_path = Path(config.runtime.preflight_evidence)
            if not preflight_path.is_file():
                raise RuntimeError("Matryoshka pilot requires arm-matched preflight evidence")
            preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
            expected_preflight = {
                "status": "PASS",
                "mode": "preflight",
                "optimizer_steps": 3,
                "world_size": 2,
                "logical_target_count": 112,
                "git_sha": git_sha,
                "config_file_sha256": _sha256(args.config),
                "config_fingerprint": config.fingerprint(),
                "checkpoint_parameter_and_adam_restore_probe": "PASS",
            }
            mismatch = {
                key: {"expected": value, "observed": preflight.get(key)}
                for key, value in expected_preflight.items()
                if preflight.get(key) != value
            }
            if mismatch:
                raise RuntimeError(f"Matryoshka preflight evidence mismatch: {mismatch}")
        else:
            raise RuntimeError("Matryoshka ablation is limited to preflight and pilot modes")
    elif config.experiment_family == GATE_COLLAPSE_RECOVERY_FAMILY:
        if args.strategy != "model_owned":
            raise RuntimeError("gate-collapse recovery requires model-owned execution")
        if tuple(config.architecture.model_order) != ("gemma", "smol"):
            raise RuntimeError("gate-collapse recovery model order changed")
        if any("qwen" in model.model_id.lower() for model in config.models):
            raise RuntimeError("Qwen is forbidden in the gate-collapse recovery pilot")
        if args.mode == "preflight":
            if args.max_steps != 3 or args.skip_checkpoint:
                raise RuntimeError("gate-collapse preflight requires three checkpointed steps")
        elif args.mode == "pilot":
            if args.max_steps != 1221 or args.skip_checkpoint:
                raise RuntimeError("gate-collapse pilot requires 1,221 checkpointed steps")
            preflight_path = Path(config.runtime.preflight_evidence)
            if not preflight_path.is_file():
                raise RuntimeError("gate-collapse pilot requires arm-matched preflight evidence")
            preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
            expected_preflight = {
                "status": "PASS",
                "mode": "preflight",
                "optimizer_steps": 3,
                "world_size": 2,
                "logical_target_count": 112,
                "git_sha": git_sha,
                "config_file_sha256": _sha256(args.config),
                "config_fingerprint": config.fingerprint(),
                "checkpoint_parameter_and_adam_restore_probe": "PASS",
            }
            mismatch = {
                key: {"expected": value, "observed": preflight.get(key)}
                for key, value in expected_preflight.items()
                if preflight.get(key) != value
            }
            if mismatch:
                raise RuntimeError(f"gate-collapse preflight evidence mismatch: {mismatch}")
        else:
            raise RuntimeError("gate-collapse recovery is limited to preflight and pilot modes")
    model_order = tuple(config.architecture.model_order)
    logical_target_count = (
        len(model_order)
        * (8 if experiment_c is None else config.architecture.selected_layers_per_model)
        * 7
    )
    masking_metadata = None if layer_masking is None else layer_masking.metadata()
    review_milestones = (
        tuple(step * 8192 for step in MASKING_MILESTONE_STEPS)
        if layer_masking is not None
        else getattr(getattr(config, "monitoring", None), "staged_milestone_exposures", ())
    )
    controlled = None
    controlled_sha = None
    source_runtime = None
    source_checkpoint_manifest = None
    if args.mode == "controlled":
        if args.controlled_contract is None:
            raise ValueError("controlled mode requires --controlled-contract")
        if args.strategy != "model_owned" or args.skip_checkpoint:
            raise ValueError("controlled mode requires checkpointed model-owned execution")
        controlled = load_controlled_retrain_contract(args.controlled_contract)
        controlled_sha = _sha256(args.controlled_contract)
        if args.max_steps != controlled.additional_optimizer_steps:
            raise ValueError("controlled mode must run the frozen 1,221-step first stage")
        if _sha256(Path(controlled.source_config)) != controlled.source_config_sha256:
            raise ValueError("controlled source configuration checksum mismatch")
        if config.fingerprint() != controlled.source_config_fingerprint:
            raise ValueError("controlled source configuration fingerprint mismatch")
        source_manifest_path = Path(controlled.source_checkpoint) / "manifest.json"
        if _sha256(source_manifest_path) != controlled.source_checkpoint_manifest_sha256:
            raise ValueError("controlled source checkpoint manifest checksum mismatch")
        if args.run_dir.parent != Path(controlled.output_root) or not args.run_dir.name.startswith(
            "job_"
        ):
            raise ValueError("controlled run directory must be job-specific under output_root")
    elif args.controlled_contract is not None:
        raise ValueError("--controlled-contract is valid only in controlled mode")
    if world != len(model_order) or world != config.runtime.world_size:
        raise RuntimeError(f"training contract requires exactly {len(model_order)} ranks")
    if len(model_order) == 2 and args.strategy != "model_owned":
        raise RuntimeError("two-model pilots require model-owned execution")
    if args.mode == "main" and experiment_c is None:
        if not config.full_training_authorized:
            raise RuntimeError("full 500M training is not authorized by main_2b_v1.yaml")
        if args.skip_checkpoint:
            raise RuntimeError("main mode cannot disable recoverable checkpoints")
        required_main_steps = getattr(config.data, "minimum_optimizer_steps", None)
        if required_main_steps is None:
            required_main_steps = config.data.optimizer_steps
        required_main_steps = int(required_main_steps)
        if layer_masking is None and args.max_steps != required_main_steps:
            raise RuntimeError("main mode cannot reduce the frozen 61,036-step budget")
    if args.resume_checkpoint is not None and (
        args.strategy != "model_owned" or args.skip_checkpoint
    ):
        raise ValueError("external exact resume requires checkpointed model-owned execution")
    if args.mode == "pilot" and experiment_c is None:
        if not getattr(config, "short_pilot_authorized", False):
            raise RuntimeError("short pilot is not authorized by this config")
        if args.skip_checkpoint:
            raise RuntimeError("pilot mode cannot disable recoverable checkpoints")
        expected_pilot_steps = getattr(config.data, "optimizer_steps", None)
        if expected_pilot_steps is None:
            expected_pilot_steps = getattr(config.data, "approved_optimizer_steps", None)
        if args.max_steps != expected_pilot_steps:
            raise RuntimeError("pilot mode must run the frozen short-pilot step budget")
        if args.run_dir.parent != Path(
            config.runtime.output_root
        ) or not args.run_dir.name.startswith("job_"):
            raise ValueError("pilot run directory must be job-specific under output_root")
    if args.mode == "preflight" and not delta_aspd and not 3 <= args.max_steps <= config.runtime.max_preflight_steps:
        raise ValueError("preflight requires 3..20 optimizer steps")
    if args.warmup_steps < 0 or args.warmup_steps >= args.max_steps:
        raise ValueError("warmup steps must leave at least one measured optimizer step")
    activation_backward_chunk = (
        config.runtime.activation_backward_chunk
        if args.activation_backward_chunk is None
        else args.activation_backward_chunk
    )
    matrix_backward_chunk = (
        config.runtime.matrix_backward_chunk
        if args.matrix_backward_chunk is None
        else args.matrix_backward_chunk
    )
    if not 1 <= activation_backward_chunk <= 16:
        raise ValueError("activation backward chunk must be in 1..16")
    if not 1 <= matrix_backward_chunk <= 56:
        raise ValueError("matrix backward chunk must be in 1..56")
    sparse_backend = (
        config.runtime.sparse_backend if args.sparse_backend is None else args.sparse_backend
    )
    if args.mode != "benchmark" and (
        args.activation_backward_chunk is not None
        or args.matrix_backward_chunk is not None
        or args.sparse_backend is not None
    ):
        raise ValueError("runtime execution overrides are benchmark-only")
    if args.strategy != "model_owned" and sparse_backend != "indexed":
        raise ValueError("dense/CSR execution backends require model-owned strategy")
    runtime_payload = {
        "activation_backward_chunk": activation_backward_chunk,
        "matrix_backward_chunk": matrix_backward_chunk,
        "early_exit_after_selected_layers": config.runtime.early_exit_after_selected_layers,
        "sparse_backend": sparse_backend,
        "data_prefetch_depth": config.runtime.data_prefetch_depth,
        "ledger_anchor_storage": config.runtime.ledger_anchor_storage,
    }
    if experiment_c is not None:
        runtime_payload["deterministic_algorithms"] = torch.are_deterministic_algorithms_enabled()
        runtime_payload["cublas_workspace_config"] = os.environ["CUBLAS_WORKSPACE_CONFIG"]
        if experiment_c.auxk_canary_sha256 is not None:
            runtime_payload["auxk_backend"] = "dense_fp32_indexed_gradients"
            runtime_payload["auxk_canary_sha256"] = experiment_c.auxk_canary_sha256
    if delta_aspd:
        runtime_payload["delta_aspd"] = experiment_c.identity
    if experiment_e and experiment_c.compressed_checkpoint_payload_bytes is not None:
        runtime_payload["compressed_checkpoint_payload_bytes"] = experiment_c.compressed_checkpoint_payload_bytes
    if (
        getattr(experiment_c, "uab_resume", None) is not None
        and runtime_payload != experiment_c.uab_resume_runtime
    ):
        raise RuntimeError("UAB exact resume changed the recorded training runtime")
    runtime_fingerprint = hashlib.sha256(
        json.dumps(runtime_payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if experiment_c is not None:
        registry = experiment_c.layouts()
        config_sha = config.fingerprint()
        dataset_manifest = {
            "manifest_sha256": experiment_c.evidence["dataset"]["sha256"],
            "resolved_revision": experiment_c.dataset["general_dataset_revision"],
        }
        alignment_manifest = {
            "manifest_sha256": experiment_c.evidence["alignment"]["sha256"],
            "model_order": list(model_order),
        }
    else:
        registry = build_model_registry_2b(config)
        config_sha = _sha256(args.config)
        dataset_manifest = _read_manifest(
            Path(config.runtime.dataset_manifest), "ASPD_V3_ON_THE_FLY_DATASET_MANIFEST"
        )
        alignment_manifest = _read_manifest(
            Path(config.runtime.alignment_manifest), "ASPD_V3_ON_THE_FLY_ALIGNMENT_MANIFEST"
        )
    if controlled is not None and config_sha != controlled.source_config_sha256:
        raise ValueError("controlled --config is not the frozen source configuration")
    if layer_masking is not None and (
        dataset_manifest["manifest_sha256"] != MASKING_DATASET_SHA256
        or alignment_manifest["manifest_sha256"] != MASKING_ALIGNMENT_SHA256
    ):
        raise ValueError("Experiment B requires the historical v3.1 training stream provenance")
    if dataset_manifest["resolved_revision"] != config.data.dataset_revision:
        raise ValueError("dataset manifest does not resolve to the pinned revision")
    if alignment_manifest["model_order"] != list(model_order):
        raise ValueError("alignment manifest model order differs from main-2b-v1")
    if config.experiment_family == MAIN500M_EXPERIMENT_FAMILY:
        _validate_main500m_alignment_manifest(
            config,
            alignment_manifest,
            dataset_manifest_sha256=dataset_manifest["manifest_sha256"],
        )
    if experiment_c is None and layer_masking is None and args.mode in {"main", "pilot"}:
        preflight_path = Path(config.runtime.preflight_evidence)
        if not preflight_path.is_file():
            raise RuntimeError("main-2b-v1 requires immutable distributed preflight evidence")
        preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
        if config.experiment_family == ENCODER_AUXK_FACTORIAL_FAMILY:
            required_smoke = {
                "status": "PASS",
                "mode": "benchmark",
                "strategy": "model_owned",
                "git_sha": git_sha,
                "config_file_sha256": config_sha,
                "config_fingerprint": config.fingerprint(),
                "dataset_manifest_sha256": dataset_manifest["manifest_sha256"],
                "alignment_manifest_sha256": alignment_manifest["manifest_sha256"],
                "world_size": len(model_order),
                "logical_target_count": logical_target_count,
                "runtime_fingerprint": runtime_fingerprint,
                "optimizer_steps": config.preflight_authorization.optimizer_steps,
                "checkpoint_path": None,
                "checkpoint_bytes": 0,
                "dcp_save_reload_resume_update": "NOT_RUN",
            }
            mismatch = {
                key: {"expected": value, "observed": preflight.get(key)}
                for key, value in required_smoke.items()
                if preflight.get(key) != value
            }
            if mismatch:
                raise RuntimeError(f"factorial engineering smoke mismatch: {mismatch}")
        else:
            required = {
                "status": "PASS",
                "mode": "preflight",
                "strategy": "model_owned",
                **_preflight_identity_requirements(
                    config,
                    mode=args.mode,
                    git_sha=git_sha,
                    config_file_sha256=config_sha,
                ),
                "dataset_manifest_sha256": dataset_manifest["manifest_sha256"],
                "alignment_manifest_sha256": alignment_manifest["manifest_sha256"],
                "world_size": len(model_order),
                "logical_target_count": logical_target_count,
                "dcp_save_reload_resume_update": "PASS",
                "checkpoint_parameter_and_adam_restore_probe": "PASS",
                "runtime_fingerprint": runtime_fingerprint,
            }
            mismatch = {
                key: {"expected": value, "observed": preflight.get(key)}
                for key, value in required.items()
                if preflight.get(key) != value
            }
            checkpoint_manifest = preflight.get("checkpoint_manifest")
            recovery_mismatch: dict[str, Any] = {}
            if not isinstance(checkpoint_manifest, dict):
                recovery_mismatch["checkpoint_manifest"] = "missing"
            else:
                for key, expected in (
                    ("status", "COMPLETE"),
                    ("world_size", len(model_order)),
                ):
                    if checkpoint_manifest.get(key) != expected:
                        recovery_mismatch[f"checkpoint_manifest.{key}"] = {
                            "expected": expected,
                            "observed": checkpoint_manifest.get(key),
                        }
            if int(preflight.get("checkpoint_bytes", 0)) <= 0:
                recovery_mismatch["checkpoint_bytes"] = "must be positive"
            if int(preflight.get("optimizer_steps", 0)) < 3:
                recovery_mismatch["optimizer_steps"] = "must be at least three"
            if mismatch or recovery_mismatch:
                raise RuntimeError(
                    "main-2b-v1 preflight evidence mismatch: "
                    f"provenance={mismatch}, recovery={recovery_mismatch}"
                )
    if rank == 0:
        args.run_dir.mkdir(
            parents=True,
            exist_ok=args.mode in {"main", "controlled", "pilot"},
        )
    dist.barrier()

    torch.manual_seed(config.optimization.seed)
    torch.cuda.manual_seed_all(config.optimization.seed)
    if experiment_c is None:
        local_key, tokenizer, loaded, alignment_tokenizers = _load_sources(
            rank, registry, device, args.local_files_only, model_order=model_order
        )
    else:
        local_key, tokenizer, loaded, alignment_tokenizers = experiment_c.load_sources(
            rank, registry, device
        )
    local_source_smoke = _real_source_correctness_smoke(
        local_key, tokenizer, loaded, registry, device
    )
    if matched_sources:
        local_source_smoke["weight_sha256"] = loaded.weight_sha256
    initial_source_state_sha256 = _module_state_digest(loaded.forward_model)
    source_smokes = [None] * world
    dist.all_gather_object(source_smokes, local_source_smoke)

    if experiment_e:
        # The frozen partition and gradient scale are calibrated at this fresh ASPD seed.
        # Native model loading, merging, and hook probes must not shift that initialization.
        torch.manual_seed(config.optimization.seed)
        torch.cuda.manual_seed_all(config.optimization.seed)

    if args.strategy == "model_owned":
        native_biases = {target.key: None for target in registry[local_key].targets()}
        model: Any = ModelOwnedMain2B(
            config,
            registry,
            local_key,
            native_biases=native_biases,
            device=device,
            dtype=torch.float32,
            sparse_backend=sparse_backend,
            dense_auxk=bool(experiment_c is not None and experiment_c.auxk_canary_sha256),
            shared_seed=config.optimization.seed if matched_sources else None,
        )
        if experiment_e and getattr(experiment_c, "uab_calibration_population", None) is not None:
            from aspd.multimodel.v3.uab_aspd import install_interface

            install_interface(model, config, experiment_c.staged_design)
        if experiment_e and experiment_c.centered_packer_centers is not None:
            from aspd.multimodel.v3.experiment_e_training import install_centered_packer

            install_centered_packer(model, experiment_c.centered_packer_centers)
        model.synchronize_shared_state_()
        matched_shared_initial_sha256 = (
            _common_state_sha256(model.shared_encoders) if matched_sources else None
        )
        checkpoint_manager: Any = ModelOwnedCheckpoint(
            args.run_dir / "checkpoints",
            keep_complete=config.runtime.keep_complete_checkpoints,
            verified_rolling=experiment_c is not None,
            compressed_payload_bytes=getattr(experiment_c, "compressed_checkpoint_payload_bytes", None),
            model_only=getattr(experiment_c, "model_only_checkpoint", False),
            protected_steps=(
                MASKING_MILESTONE_STEPS
                if layer_masking is not None and not args.layer_masking_lean_production
                else ()
            ),
        )
        if controlled is not None:
            source_runtime, source_checkpoint_manifest = checkpoint_manager.load_model_only(
                path=controlled.source_checkpoint,
                model=model,
                config_fingerprint=config.fingerprint(),
                config_file_sha256=config_sha,
                dataset_manifest_sha256=dataset_manifest["manifest_sha256"],
                expected_model_key=local_key,
            )
            if int(source_checkpoint_manifest["step"]) != controlled.source_checkpoint_step:
                raise ValueError("controlled source checkpoint step mismatch")
            if int(source_runtime["accepted_exposures"]) != controlled.source_accepted_exposures:
                raise ValueError("controlled source exposure count mismatch")
            groups = configure_controlled_trainables(model)
            groups[0]["lr"] = config.optimization.activation_decoder_lr
            groups[1]["lr"] = config.optimization.encoder_lr
            groups[2]["lr"] = config.optimization.encoder_lr
            optimizer = torch.optim.Adam(
                groups,
                betas=config.optimization.betas,
                weight_decay=config.optimization.weight_decay,
            )
        else:
            optimizer = build_model_owned_adam(model, config)
    else:
        native_biases: dict[str, torch.Tensor | None] = {}
        source_rank = {key: index for index, key in enumerate(model_order)}
        for key in model_order:
            native_biases.update(
                broadcast_family_native_biases(
                    loaded.forward_model if rank == source_rank[key] else None,
                    registry[key],
                    source_rank=source_rank[key],
                    device=device,
                )
            )
        model = MainV1TrainableModel(
            config,
            registry,
            native_biases=native_biases,
            device=device,
            dtype=torch.float32,
        )
        model = fully_shard_main_v1(model, expected_world_size=world)
        optimizer = build_adam_optimizer(model, config)
        checkpoint_manager = MainV1DistributedCheckpoint(
            args.run_dir / "checkpoints",
            keep_complete=config.runtime.keep_complete_checkpoints,
        )
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _step: 1.0)
    optimizer.zero_grad(set_to_none=True)
    initial_common_state = {
        "rank": rank,
        "model": local_key,
        "sha256": _common_state_sha256(model),
    }
    initial_common_states = [None] * world
    dist.all_gather_object(initial_common_states, initial_common_state)
    if experiment_e and getattr(experiment_c, "uab_convergence", None) is not None:
        if initial_common_states != experiment_c.uab_pilot_initial_states:
            raise RuntimeError("UAB replay initialization differs from the audited pilot")
    if experiment_e and getattr(experiment_c, "staged_control", None) is not None:
        if any(record["initial_common_state_by_rank"] != initial_common_states
               for record in experiment_c.staged_control.values()):
            raise RuntimeError("Matched staged and centered parameters differ at initialization")
    if capture_ablation:
        experiment_c.verify_initialization(
            initial_common_states, matched_shared_initial_sha256, runtime_payload
        )
        save_initial_readouts(model, args.run_dir, rank)
    qwen_smol_group = None
    if controlled is not None:
        # All ranks must construct groups in the same order, including Gemma rank 1.
        qwen_smol_group = dist.new_group(ranks=list(controlled.qwen_smol_group))

    external_resume_manifest = None
    resume_dataset_sha = (
        experiment_c.predecessor_dataset_sha256
        if experiment_c is not None
        else dataset_manifest["manifest_sha256"]
    )
    if args.resume_checkpoint is not None:
        if checkpoint_manager.complete_checkpoints():
            raise ValueError(
                "external resume cannot be mixed with checkpoints already in the new run"
            )
        if rank == 0:
            external_resume_manifest = checkpoint_manager.restore_recovery_databases(
                path=args.resume_checkpoint,
                destination_root=args.run_dir,
                config_fingerprint=config.fingerprint(),
                config_file_sha256=config_sha,
                dataset_manifest_sha256=resume_dataset_sha,
                expected_world_size=world,
                include_related_domain=experiment_c is not None,
            )
        external_resume_manifest = _broadcast_object(external_resume_manifest)
        dist.barrier()

    stream = None
    ledger = None
    if rank == 0:
        stream_dedup_path = args.run_dir / "stream_dedup.sqlite"
        source_dedup_sha = None
        if controlled is not None:
            source_dedup = Path(controlled.source_checkpoint).parents[1] / "stream_dedup.sqlite"
            if not source_dedup.is_file():
                raise FileNotFoundError(f"missing source stream dedup snapshot: {source_dedup}")
            source_dedup_sha = _sha256(source_dedup)
            if not stream_dedup_path.exists():
                shutil.copy2(source_dedup, stream_dedup_path)
                if _sha256(stream_dedup_path) != source_dedup_sha:
                    raise ValueError("controlled stream dedup copy differs from its source")
        if experiment_c is not None:
            stream = experiment_c.mixed_stream(args.run_dir, registry, alignment_tokenizers)
        else:
            dataset = load_pinned_pile_dataset(config.data.dataset_id, config.data.dataset_revision)
            stream = PileAlignedAnchorStream(
                dataset=dataset,
                dataset_id=config.data.dataset_id,
                dataset_revision=config.data.dataset_revision,
                tokenizers=alignment_tokenizers,
                tokenizer_revisions={key: registry[key].tokenizer_revision for key in model_order},
                split_policy=HashSplitPolicy(
                    modulus=config.data.split_modulus,
                    validation_buckets=frozenset(config.data.validation_buckets),
                    test_buckets=frozenset(config.data.test_buckets),
                    seed=config.data.split_seed,
                ),
                dedup_path=stream_dedup_path,
                sequence_length=config.data.sequence_length,
                model_order=model_order,
                canonical_text_policy=config.data.canonical_text_policy,
            )
        ledger_path = args.run_dir / "exposure_ledger.sqlite"
        single_anchor_btree = experiment_e and experiment_c.single_anchor_btree
        if single_anchor_btree and args.resume_checkpoint is not None:
            SQLiteExposureLedger.compact_restored_anchor_table(ledger_path)
        ledger = SQLiteExposureLedger(
            ledger_path,
            dataset_manifest_sha256=(
                experiment_c.ledger_dataset_sha256
                if experiment_c is not None
                else dataset_manifest["manifest_sha256"]
            ),
            world_size=world,
            model_order=model_order,
            compact_anchor_ids=True,
            single_anchor_btree=single_anchor_btree,
        )
        run_manifest_path = args.run_dir / "run_manifest.json"
        run_manifest = {
            "schema_version": 1,
            "mode": args.mode,
            "strategy": args.strategy,
            "git_sha": git_sha,
            "config_path": str(args.config),
            "config_file_sha256": _sha256(args.config),
            "config_fingerprint": config.fingerprint(),
            "dataset_manifest_sha256": dataset_manifest["manifest_sha256"],
            "alignment_manifest_sha256": alignment_manifest["manifest_sha256"],
            "model_order": list(model_order),
            "model_revisions": {model.key: model.revision for model in config.models},
            "selected_layers": {model.key: list(model.selected_layers) for model in config.models},
            "logical_target_count": logical_target_count,
            "hardware": torch.cuda.get_device_name(device),
            "hostname": socket.gethostname(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "parameter_analysis": model_owned_parameter_counts(config, registry),
            "source_correctness": source_smokes,
            "scientific_approvals": (
                config.approvals.model_dump(mode="json")
                if config.experiment_family == MAIN500M_EXPERIMENT_FAMILY
                else None
            ),
            "initial_common_state_by_rank": initial_common_states,
            "runtime": runtime_payload,
            "runtime_fingerprint": runtime_fingerprint,
            "external_resume": (
                None
                if args.resume_checkpoint is None
                else {
                    "checkpoint": str(args.resume_checkpoint),
                    "manifest_sha256": _sha256(args.resume_checkpoint / "manifest.json"),
                    "step": int(external_resume_manifest["step"]),
                }
            ),
        }
        if layer_masking is not None:
            run_manifest["stochastic_layer_masking"] = masking_metadata
            run_manifest["optimizer_step_budget"] = args.max_steps
            if args.layer_masking_lean_production:
                run_manifest["production_storage_mode"] = PRODUCTION_STORAGE_MODE
            if layer_masking.historical_baseline:
                run_manifest["historical_b0_diagnostic_sha256"] = HISTORICAL_BASELINE_SHA256
        if controlled is not None:
            run_manifest["controlled_retrain"] = {
                "contract_path": str(args.controlled_contract),
                "contract_file_sha256": controlled_sha,
                "contract_fingerprint": controlled.fingerprint(),
                "arm": controlled.arm,
                "source_checkpoint": controlled.source_checkpoint,
                "source_checkpoint_manifest_sha256": controlled.source_checkpoint_manifest_sha256,
                "source_stream_dedup_sha256": source_dedup_sha,
                "source_checkpoint_step": controlled.source_checkpoint_step,
                "source_accepted_exposures": controlled.source_accepted_exposures,
                "additional_optimizer_steps": controlled.additional_optimizer_steps,
                "additional_accepted_exposures": controlled.additional_accepted_exposures,
                "optimizer_state": controlled.optimizer_state,
                "trainable_scope": list(controlled.trainable_scope),
                "frozen_scope": list(controlled.frozen_scope),
            }
        if experiment_c is not None and experiment_c.prefix_dataset is not None:
            run_manifest["corpus_extension"] = {
                "ledger_dataset_manifest_sha256": experiment_c.ledger_dataset_sha256,
                "restored_dataset_manifest_sha256": resume_dataset_sha,
            }
        if run_manifest_path.is_file():
            existing_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
            run_manifest["external_resume"] = _effective_external_resume_lineage(
                proposed=run_manifest["external_resume"],
                existing=existing_manifest.get("external_resume"),
                in_place_resume=args.resume_checkpoint is None,
            )
            for key in (
                "strategy",
                "git_sha",
                "config_file_sha256",
                "config_fingerprint",
                "dataset_manifest_sha256",
                "alignment_manifest_sha256",
                "runtime_fingerprint",
                "external_resume",
            ):
                if existing_manifest.get(key) != run_manifest[key]:
                    raise ValueError(f"existing run manifest changed at {key}")
            if any(
                existing_manifest.get(key) != run_manifest.get(key)
                for key in (
                    "stochastic_layer_masking",
                    "optimizer_step_budget",
                    "production_storage_mode",
                    "historical_b0_diagnostic_sha256",
                )
            ):
                raise ValueError("existing Experiment B run identity changed")
            if existing_manifest.get("controlled_retrain") != run_manifest.get(
                "controlled_retrain"
            ):
                raise ValueError("existing controlled retrain manifest changed")
        else:
            write_json_immutable(run_manifest_path, run_manifest)
    dist.barrier()

    health_monitor = (
        SustainedMain500MHealthMonitor(config.monitoring)
        if rank == 0
        and (config.experiment_family == MAIN500M_EXPERIMENT_FAMILY or experiment_c is not None)
        else None
    )
    completed_steps = 0
    restored_prefetched_pool = None
    consumed_continuation_authorizations: list[dict[str, Any]] = []
    pending_review: dict[str, Any] | None = None
    initial_runtime_path = args.run_dir / "initial_runtime.json"
    checkpoints = (
        [args.resume_checkpoint]
        if args.resume_checkpoint is not None
        else checkpoint_manager.complete_checkpoints()
    )
    uab_resume = getattr(experiment_c, "uab_resume", None)
    if uab_resume is not None:
        from aspd.multimodel.v3.staged_aspd import freeze_representation

        freeze_representation(model)
    if checkpoints:
        latest = checkpoints[-1]
        if args.strategy == "model_owned":
            restored_runtime, _ = checkpoint_manager.load(
                path=latest,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                config_fingerprint=config.fingerprint(),
                config_file_sha256=config_sha,
                dataset_manifest_sha256=resume_dataset_sha,
                expected_model_key=local_key,
            )
        else:
            restored_runtime, _ = checkpoint_manager.load(
                path=latest,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                config_fingerprint=config.fingerprint(),
                config_file_sha256=config_sha,
                dataset_manifest_sha256=dataset_manifest["manifest_sha256"],
            )
        if controlled is not None:
            expected_resume = {
                "source_completed_steps": controlled.source_checkpoint_step,
                "source_accepted_exposures": controlled.source_accepted_exposures,
                "controlled_contract_fingerprint": controlled.fingerprint(),
            }
            mismatch = {
                key: {"expected": value, "observed": restored_runtime.get(key)}
                for key, value in expected_resume.items()
                if restored_runtime.get(key) != value
            }
            if mismatch:
                raise ValueError(f"controlled checkpoint resume provenance mismatch: {mismatch}")
        if restored_runtime.get("stochastic_layer_masking") != masking_metadata:
            raise ValueError("checkpoint stochastic layer masking identity changed")
        completed_steps = int(restored_runtime["completed_steps"])
        consumed_continuation_authorizations = list(
            restored_runtime.get("consumed_continuation_authorizations", [])
        )
        pending_review = restored_runtime.get("pending_review")
        if rank == 0:
            if health_monitor is not None:
                health_state = restored_runtime.get("health_monitor")
                if not isinstance(health_state, dict):
                    raise ValueError(
                        "ASPD v3.1 checkpoint is missing the sustained health-monitor state"
                    )
                health_monitor.load_state_dict(health_state)
            stream.load_state_dict(restored_runtime["stream"])
            restored_prefetched_pool = restored_runtime.get("prefetched_pool")
            ledger.recover_to_receipt(
                ExposureLedgerReceipt.from_payload(restored_runtime["ledger_receipt"])
            )
        if uab_resume is not None:
            if (
                completed_steps != uab_resume["source_step"]
                or int(restored_runtime["accepted_exposures"]) != uab_resume["source_exposures"]
                or pending_review != experiment_c.uab_resume_pending_review
            ):
                raise RuntimeError("Restored UAB state differs from the authorized resume boundary")
            if rank == 0:
                for name, src in experiment_c.uab_resume_artifacts.items():
                    shutil.copyfile(src, args.run_dir / name)
                write_json_immutable(args.run_dir / "uab-resumed-checkpoint.json", {
                    "status": "PASS",
                    "source_checkpoint": str(latest),
                    "source_manifest_sha256": uab_resume["source_checkpoint_manifest_sha256"],
                    "restored_step": completed_steps,
                    "first_new_update": completed_steps + 1,
                    "accepted_anchors": uab_resume["source_exposures"],
                    "restored_pending_review": pending_review,
                    "soft_reconstruction_policy": uab_resume["monitoring"],
                    "target_exposures": uab_resume["target_exposures"],
                })
            pending_review = None
        if config.experiment_family == MAIN500M_EXPERIMENT_FAMILY:
            continuation_record = None
            if pending_review is not None and completed_steps < args.max_steps:
                if args.mode != "main":
                    raise RuntimeError(
                        "a paused ASPD v3.1 checkpoint can continue only in main mode"
                    )
                if args.continuation_authorization is None:
                    raise RuntimeError(
                        "paused ASPD v3.1 checkpoint requires --continuation-authorization"
                    )
                if rank == 0:
                    continuation_record = load_continuation_authorization(
                        args.continuation_authorization,
                        authorization_root=(
                            layer_masking.root / "continuation_authorizations"
                            if layer_masking is not None
                            else Path(config.runtime.continuation_authorization_root)
                        ),
                        pending_review=pending_review,
                        execution_contract_fingerprint=(
                            layer_masking.execution_fingerprint()
                            if layer_masking is not None
                            else config.execution_contract_fingerprint()
                        ),
                        checkpoint_manifest_sha256=_sha256(latest / "manifest.json"),
                        approved_through_exposures=next_review_exposure(
                            int(pending_review["accepted_exposures"]),
                            review_milestones,
                        ),
                        final_approved_through_exposures=(
                            review_milestones[-1]
                        ),
                    )
                continuation_record = _broadcast_object(continuation_record)
                consumed_continuation_authorizations.append(continuation_record)
                if rank == 0:
                    _record_continuation_authorization(
                        args.run_dir / "continuation_authorizations.jsonl",
                        continuation_record,
                    )
                pending_review = None
            elif args.continuation_authorization is not None:
                raise ValueError(
                    "continuation authorization supplied without a pending checkpoint review"
                )
    elif args.continuation_authorization is not None:
        raise ValueError("continuation authorization cannot be used for a fresh run")
    elif rank == 0:
        if initial_runtime_path.is_file():
            initial = json.loads(initial_runtime_path.read_text(encoding="utf-8"))
            if initial["config_fingerprint"] != config.fingerprint():
                raise ValueError("initial runtime config fingerprint changed")
            if controlled is not None and initial.get("controlled_contract_fingerprint") != (
                controlled.fingerprint()
            ):
                raise ValueError("initial controlled retrain contract changed")
            stream.load_state_dict(initial["stream"])
            restored_prefetched_pool = initial.get("prefetched_pool")
            ledger.recover_to_receipt(ExposureLedgerReceipt.from_payload(initial["ledger_receipt"]))
        else:
            initial_stream = stream.state_dict()
            if controlled is not None:
                if source_runtime is None or source_runtime.get("prefetched_pool") is not None:
                    raise ValueError(
                        "controlled source checkpoint must expose an unbuffered exact stream state"
                    )
                initial_stream = source_runtime["stream"]
                stream.load_state_dict(initial_stream)
            write_json_immutable(
                initial_runtime_path,
                {
                    "schema_version": 1,
                    "config_fingerprint": config.fingerprint(),
                    "controlled_contract_fingerprint": (
                        None if controlled is None else controlled.fingerprint()
                    ),
                    "source_completed_steps": (
                        None if controlled is None else controlled.source_checkpoint_step
                    ),
                    "source_accepted_exposures": (
                        None if controlled is None else controlled.source_accepted_exposures
                    ),
                    "stream": initial_stream,
                    "prefetched_pool": None,
                    "ledger_receipt": ledger.checkpoint_receipt(
                        expected_optimizer_steps=0
                    ).payload(),
                },
            )
    completed_steps = int(_broadcast_object(completed_steps))
    delta_training = None
    if delta_aspd:
        from aspd.multimodel.v3.delta_aspd_training import START_STEP, DeltaTraining

        if not experiment_e and (completed_steps != START_STEP or restored_runtime.get("delta_aspd") is not None):
            raise PermissionError("Delta-ASPD arms must branch from the original D checkpoint")
        delta_training = DeltaTraining(model, loaded.forward_model, experiment_c, device)
        if experiment_e and completed_steps:
            delta_training.restore(restored_runtime["delta_aspd"])
    staged_design = getattr(experiment_c, "staged_design", None)
    dense_warmup = None
    frozen_representation_sha = None
    staged_auxk_sha = None
    dense_steps = 0
    if staged_design is not None:
        from aspd.multimodel.v3.experiment_c2 import ordered_anchor_sha256
        from aspd.multimodel.v3.staged_aspd import (
            DenseWarmup,
            compare_heldout,
            encoder_modules,
            freeze_representation,
            representation_ranks,
        )

        model.indexed_auxk_rows_per_chunk = 128

        if experiment_c.arm == staged_design["staged_arm"]:
            dense_steps = staged_design["dense_steps"]
            if uab_resume is not None:
                recovered = restored_runtime["staged_aspd"]
                frozen_representation_sha = _common_state_sha256(torch.nn.ModuleList(encoder_modules(model)))
                uab_transition_sha = recovered["uab_transition_sha256"]
                staged_auxk_sha = recovered["auxk_canary_sha256"]
                if (
                    frozen_representation_sha != recovered["frozen_representation_sha256"]
                    or recovered["dense_steps"] != dense_steps
                    or recovered["sparse_steps"] != completed_steps - dense_steps
                    or staged_auxk_sha != uab_resume["auxk_sha256"]
                    or uab_transition_sha != uab_resume["transition_sha256"]
                    or recovered["uab_replay_sha256"] != uab_resume["replay_sha256"]
                ):
                    raise RuntimeError("Restored UAB encoder or sparse checkpoints do not match the recorded state")
            elif getattr(model, "uab_interface", False):
                from aspd.multimodel.v3.uab_aspd import BusWarmup

                dense_warmup = BusWarmup(model, config, staged_design)
            else:
                dense_warmup = DenseWarmup(model, config, staged_design)
    dist.barrier()
    prefetcher = None
    if rank == 0:
        prefetcher = _PoolPrefetcher(
            stream,
            pool_anchors=config.architecture.pool_tokens,
            buffered_payload=restored_prefetched_pool,
        )
        prefetcher.start()

    stop_requested = False
    stop_request_file = os.environ.get("ASPD_STOP_REQUEST_FILE")
    signal_completion_artifact = os.environ.get(
        "ASPD_SIGNAL_COMPLETION_ARTIFACT"
    )

    def request_stop(_signum, _frame):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGUSR1, request_stop)
    metrics_path = args.run_dir / "metrics.jsonl"
    checkpoint_seconds = 0.0
    checkpoint_save_seconds = 0.0
    checkpoint_reload_seconds = 0.0
    checkpoint_restore_probe = "NOT_RUN"
    checkpoint_path: Path | None = None
    checkpoint_manifest = None
    resumed = bool(checkpoints)
    exact_resume_parity_enabled = bool(
        args.mode == "preflight"
        and (config.experiment_family == MAIN500M_EXPERIMENT_FAMILY or experiment_c is not None)
    )
    exact_resume_replay = False
    exact_resume_reference_digests: list[str] | None = None
    exact_resume_replayed_digests: list[str] | None = None
    exact_resume_parity = "NOT_RUN"
    checkpoint_probe_parameter = None
    checkpoint_probe_parameter_value = None
    checkpoint_probe_optimizer_key = None
    checkpoint_probe_optimizer_value = None
    checkpoint_retry_pending = False
    mask_replay_reference = None
    health_pause_requested = False
    milestone_pause_requested = False
    diagnostic_steps = {1, 2, 10, 50, 128, 256, 300, 500, 800, 1000, 1221}
    diagnostic_parameter_steps = set(
        getattr(config.runtime, "diagnostic_parameter_steps", ())
    )
    initial_decoder_norms_by_rank = None
    if args.strategy == "model_owned":
        initial_decoder_norms_by_rank = [None] * world
        dist.all_gather_object(
            initial_decoder_norms_by_rank, model.activation_decoder_norm_report()
        )
    started = time.perf_counter()
    telemetry_path = args.run_dir / "gpu_telemetry.csv"
    telemetry = _start_gpu_telemetry(telemetry_path) if rank == 0 else None
    profiler = None
    if args.torch_profiler:
        profiler = torch.profiler.profile(
            activities=(
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ),
            record_shapes=False,
            profile_memory=True,
            with_stack=False,
        )
        profiler.__enter__()

    staged_pilot_stop = False
    while completed_steps < args.max_steps:
        dense_phase = dense_warmup is not None
        torch.cuda.synchronize()
        step_started = time.perf_counter()
        stage: dict[str, float] = {}
        step_anchor_ids: list[str] = []
        local_mask_digest = hashlib.sha256() if layer_masking is not None else None
        local_masked_entries = 0
        pool_losses: list[dict[str, float]] = []
        milestone_diagnostics_required = bool(
            (config.experiment_family == MAIN500M_EXPERIMENT_FAMILY or experiment_c is not None)
            and milestone_diagnostic_due(
                (completed_steps + 1) * 8192,
                review_milestones,
            )
        )
        if diagnostic_parameter_steps:
            collect_step_diagnostics = (
                completed_steps in diagnostic_parameter_steps
                or milestone_diagnostics_required
            )
            diagnostic_parameter_step = completed_steps if collect_step_diagnostics else None
        elif getattr(config, "monitoring", None) is not None:
            interval = int(config.monitoring.monitor_every_steps)
            collect_step_diagnostics = (
                completed_steps == 0
                or completed_steps % interval == 0
                or milestone_diagnostics_required
            )
            diagnostic_parameter_step = completed_steps if collect_step_diagnostics else None
        else:
            collect_step_diagnostics = completed_steps + 1 in diagnostic_steps
            diagnostic_parameter_step = (
                completed_steps if collect_step_diagnostics else None
            )
        observe_gate_health = collect_step_diagnostics and not dense_phase
        if staged_design is not None and completed_steps in {127, 128, 193, 257, 321, 385, 512}:
            collect_step_diagnostics = True
            diagnostic_parameter_step = completed_steps
        if (capture_ablation or experiment_d) and completed_steps + 1 in EXTRA_DIAGNOSTIC_STEPS:
            collect_step_diagnostics = True
            diagnostic_parameter_step = completed_steps
        for pool_index in range(config.architecture.pools_per_step):
            with _timed(args.profile_stages, stage, "data_alignment_and_broadcast"):
                payload = None
                if rank == 0:
                    final_planned_pool = (
                        completed_steps + 1 >= args.max_steps
                        and pool_index + 1 >= config.architecture.pools_per_step
                    )
                    payload = prefetcher.next_payload(schedule_next=not final_planned_pool)
                    pool = AlignedAnchorPool.from_payload(payload)
                    for observation in pool.source_observations:
                        ledger.observe_raw_tokens(
                            str(observation["observation_id"]),
                            observation["raw_tokens"],
                            before_optimizer_step=completed_steps,
                        )
                payload = _broadcast_object(payload)
                pool = AlignedAnchorPool.from_payload(payload)
                pool.validate(
                    expected_anchors=config.architecture.pool_tokens,
                    sequence_length=config.data.sequence_length,
                    model_order=model_order,
                )
                step_anchor_ids.extend(pool.anchor_ids)
            with _timed(args.profile_stages, stage, "frozen_backbone_and_capture"):
                if args.strategy == "model_owned":
                    capture = _capture_local(
                        pool,
                        local_key=local_key,
                        tokenizer=tokenizer,
                        loaded=loaded,
                        registry=registry,
                        device=device,
                        early_exit=config.runtime.early_exit_after_selected_layers,
                    )
                else:
                    capture = _capture_fsdp(
                        pool,
                        rank=rank,
                        local_key=local_key,
                        tokenizer=tokenizer,
                        loaded=loaded,
                        registry=registry,
                        device=device,
                    )
            if staged_design is not None and completed_steps == dense_steps and pool_index == 0:
                from aspd.multimodel.cli.evaluate_experiment_c_pilot import measure_early_auxk
                from aspd.multimodel.cli.evaluate_gemma4_em_pilot import (
                    measure_auxk_incremental_peaks,
                )
                from aspd.multimodel.v3.experiment_c_admission import (
                    EARLY_AUXK_PROBE_DEAD_FEATURES,
                    validate_auxk_backend_measurements,
                )

                if frozen_representation_sha is not None:
                    for module in encoder_modules(model):
                        module.requires_grad_(True)
                owner_probe = measure_early_auxk(
                    model, capture, config, device, isolated_memory_probe=measure_auxk_incremental_peaks,
                )
                if frozen_representation_sha is not None:
                    freeze_representation(model)
                probes = [None] * world
                dist.all_gather_object(probes, owner_probe)
                validate_auxk_backend_measurements(
                    probes, model_order=model_order, probe_dead_count=EARLY_AUXK_PROBE_DEAD_FEATURES,
                    isolated_memory=True,
                )
                if rank == 0:
                    auxk_artifact = args.run_dir / "staged-auxk-canary.json"
                    write_json_immutable(auxk_artifact, {
                        "status": "PASS", "arm": experiment_c.arm, "git_sha": git_sha,
                        "parameter_step": completed_steps, "optimizer_updates_in_canary": 0,
                        "ordered_anchors_sha256": ordered_anchor_sha256(pool.anchor_ids),
                        "models": probes,
                    })
                    staged_auxk_sha = _sha256(auxk_artifact)
                staged_auxk_sha = _broadcast_object(staged_auxk_sha)
            rank_probe = (
                representation_ranks(model, capture.valid_anchors, staged_design["rank_probe_anchors_per_pool"])
                if staged_design is not None and collect_step_diagnostics else nullcontext({})
            )
            with rank_probe as rank_metrics, _timed(args.profile_stages, stage, "trainable_forward_backward"):
                if args.strategy == "model_owned":
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True):
                        if dense_phase:
                            losses = dense_warmup.backward(capture, pool_scale=1 / 4)
                        elif controlled is None:
                            layer_keep = None
                            if layer_masking is not None:
                                with _timed(args.profile_stages, stage, "layer_mask_sampling"):
                                    layer_keep = sample_layer_keep(
                                        layer_masking.probability,
                                        seed=config.optimization.seed,
                                        completed_steps=completed_steps,
                                        pool_index=pool_index,
                                        model_rank=rank,
                                        anchor_shape=tuple(capture.valid_anchors.shape),
                                    )
                                    if layer_keep is not None and local_mask_digest is not None:
                                        local_mask_digest.update(layer_keep.numpy().tobytes())
                                        local_masked_entries += layer_keep.numel() - int(layer_keep.sum())
                            losses = _model_owned_backward(
                                model,
                                capture,
                                config,
                                pool_scale=1 / 4,
                                activation_backward_chunk=activation_backward_chunk,
                                matrix_backward_chunk=matrix_backward_chunk,
                                auxk_may_be_active=(
                                    completed_steps * config.architecture.pools_per_step
                                    + pool_index
                                    + 1
                                    >= ORIGINAL_ASPD_N_POOLS_TO_DEAD
                                ),
                                collect_diagnostics=collect_step_diagnostics,
                                layer_keep=layer_keep,
                                delta_training=delta_training,
                                verify_shared_support=experiment_c is not None or (layer_masking is not None and args.mode == "preflight"),
                            )
                        else:
                            losses = _controlled_activation_backward(
                                model,
                                capture,
                                config,
                                pool_scale=1 / 4,
                                activation_backward_chunk=activation_backward_chunk,
                            )
                else:
                    losses = _fsdp_backward(model, capture, pool_index)
            losses.update(rank_metrics)
            pool_losses.append(losses)
            del capture, pool

        if capture_ablation or experiment_d or experiment_e:
            experiment_c.verify_order(completed_steps + 1, step_anchor_ids)
        with _timed(args.profile_stages, stage, "gradient_sync_validation_normalization"):
            if args.strategy == "model_owned":
                if controlled is None:
                    model.all_reduce_shared_gradients_()
                else:
                    reduce_controlled_shared_gradients_(
                        model,
                        arm=controlled.arm,
                        qwen_smol_group=qwen_smol_group,
                    )
            gradient_report = _finite_gradients(model)
            if dense_phase:
                if len(dense_warmup.heads):
                    head_gradient_report = _finite_gradients(dense_warmup.heads)
                    if head_gradient_report["status"] != "PASS":
                        gradient_report = {**head_gradient_report, "module": "temporary_dense_heads"}
                if any(p.grad is not None for p in model.parameters() if not p.requires_grad):
                    gradient_report = {"status": "FAIL", "error": "Dense-stage gradient escaped the encoder"}
            elif frozen_representation_sha is not None and any(
                p.grad is not None for module in encoder_modules(model) for p in module.parameters()
            ):
                gradient_report = {"status": "FAIL", "error": "Frozen representation received a gradient"}
            reports = [None] * world
            dist.all_gather_object(reports, gradient_report)
            if any(report["status"] != "PASS" for report in reports):
                raise FloatingPointError(f"missing/nonfinite gradients: {reports}")
            gradient_norms_by_rank = None
            if args.strategy == "model_owned" and collect_step_diagnostics:
                local_gradient_norms = _gradient_norm_report(model, rank=rank)
                gradient_norms_by_rank = [None] * world
                dist.all_gather_object(gradient_norms_by_rank, local_gradient_norms)
            if dense_phase:
                pass
            elif args.strategy == "model_owned":
                if controlled is None:
                    model.project_decoder_gradients_()
                else:
                    for bank in model.activation_banks.values():
                        bank.project_decoder_gradients_()
            else:
                model.normalize_decoders_(project_gradients=True)
        local_scale_gradient = None
        if (
            args.strategy == "model_owned"
            and model.reconstruction_log_scale is not None
            and model.reconstruction_log_scale.grad is not None
        ):
            local_scale_gradient = model.reconstruction_log_scale.grad.detach().cpu().tolist()
        scale_gradients = [None] * world
        dist.all_gather_object(scale_gradients, local_scale_gradient)
        global_loss_names = ("total", "activation", "auxk", "internal")
        if dense_phase:
            global_loss_names += ("dense_difference",)
        elif delta_training is not None:
            global_loss_names += ("delta",)
        step_loss_tensor = torch.tensor(
            [sum(value[name] for value in pool_losses) / 4 for name in global_loss_names],
            dtype=torch.float64,
            device=device,
        )
        detailed_losses: dict[str, float] = {}
        if args.strategy == "model_owned":
            dist.all_reduce(step_loss_tensor, op=dist.ReduceOp.SUM)
            local_details = {
                name: sum(pool[name] for pool in pool_losses) / 4
                for name in pool_losses[0]
                if name.startswith(("loss/", "diagnostic/"))
            }
            gathered_details = [None] * world
            dist.all_gather_object(gathered_details, local_details)
            for rank_details in gathered_details:
                overlap = set(detailed_losses) & set(rank_details)
                if overlap:
                    raise RuntimeError(f"model-owned detailed loss keys overlap: {overlap}")
                detailed_losses.update(rank_details)
        step_loss_values = step_loss_tensor.tolist()
        step_loss = dict(zip(global_loss_names, step_loss_values, strict=True))
        if not all(math.isfinite(value) for value in step_loss.values()):
            raise FloatingPointError(f"non-finite global ASPD objective: {step_loss}")
        with _timed(args.profile_stages, stage, "adam_and_post_normalization"):
            if dense_phase:
                dense_warmup.optimizer.step()
                dense_warmup.optimizer.zero_grad(set_to_none=True)
            else:
                optimizer.step()
                if controlled is None:
                    model.normalize_decoders_(project_gradients=False)
                else:
                    for bank in model.activation_banks.values():
                        bank.normalize_decoders_(project_gradients=False)
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
        completed_steps += 1
        counters = None
        if rank == 0:
            counters = ledger.observe_replicated_optimizer_step(
                completed_steps - 1, step_anchor_ids
            )
            if counters.accepted_aligned_anchor_exposures != completed_steps * 8192:
                raise RuntimeError("accepted-anchor exposure accounting drifted")
        counter_payload = _broadcast_object(
            None
            if counters is None
            else {
                "accepted": counters.accepted_aligned_anchor_exposures,
                "unique": counters.unique_aligned_anchors,
                "repeated": counters.repeated_anchor_exposures,
            }
        )
        torch.cuda.synchronize()
        seconds = time.perf_counter() - step_started
        local_memory = {
            "rank": rank,
            "model": local_key,
            "allocated": torch.cuda.memory_allocated(device),
            "reserved": torch.cuda.memory_reserved(device),
            "peak_allocated": torch.cuda.max_memory_allocated(device),
            "peak_reserved": torch.cuda.max_memory_reserved(device),
        }
        memories = [None] * world
        dist.all_gather_object(memories, local_memory)
        local_scales = (
            model.reconstruction_scale_report() if args.strategy == "model_owned" else None
        )
        scales_by_rank = [None] * world
        dist.all_gather_object(scales_by_rank, local_scales)
        decoder_norms_by_rank = None
        if args.strategy == "model_owned" and collect_step_diagnostics:
            decoder_norms_by_rank = [None] * world
            dist.all_gather_object(
                decoder_norms_by_rank, model.activation_decoder_norm_report()
            )
        mask_diagnostics = None
        if local_mask_digest is not None:
            mask_diagnostics = [None] * world
            dist.all_gather_object(
                mask_diagnostics,
                {
                    "model": local_key,
                    "sha256": local_mask_digest.hexdigest(),
                    "masked": local_masked_entries,
                    "eligible": len(step_anchor_ids) * 8,
                },
            )
        health = None
        if rank == 0:
            ordered_anchor_digest = hashlib.sha256()
            for anchor_id in step_anchor_ids:
                encoded = anchor_id.encode("utf-8")
                ordered_anchor_digest.update(len(encoded).to_bytes(8, "big"))
                ordered_anchor_digest.update(encoded)
            metrics_row = {
                    "step": completed_steps,
                    "warmup": completed_steps <= args.warmup_steps,
                    "seconds": seconds,
                    "anchors_per_second": 8192 / seconds,
                    "accepted_exposures": counter_payload["accepted"],
                    "unique_anchors": counter_payload["unique"],
                    "repeated_exposures": counter_payload["repeated"],
                    "ordered_anchor_ids_sha256": ordered_anchor_digest.hexdigest(),
                    "loss": {
                        **step_loss,
                        **detailed_losses,
                    },
                    "stage_seconds": stage,
                    "gpu_memory": memories,
                    "reconstruction_scales_by_rank": scales_by_rank,
                    "reconstruction_log_scale_gradients_by_rank": scale_gradients,
                    "activation_decoder_norms_by_rank": decoder_norms_by_rank,
                    "gradient_norms_by_rank": gradient_norms_by_rank,
                    "storage_free_bytes": shutil.disk_usage(args.run_dir).free,
                    "diagnostic_parameter_step": diagnostic_parameter_step,
                }
            if staged_design is not None:
                metrics_row.update(
                    stage="dense" if dense_phase else "sparse",
                    completed_sparse_steps=max(0, completed_steps - dense_steps),
                )
            if mask_diagnostics is not None:
                metrics_row["layer_masking_by_rank"] = mask_diagnostics
            if capture_ablation or experiment_d:
                metrics_row["diagnostic_only"] = collect_step_diagnostics and not observe_gate_health
            if getattr(config, "monitoring", None) is not None and observe_gate_health:
                if health_monitor is None:
                    raise RuntimeError(
                        "ASPD v3.1 diagnostic step has no stateful health monitor"
                    )
                health = health_monitor.observe(metrics_row)
                metrics_row["health"] = health
                if staged_design is not None and health["action"] == "CHECKPOINT_AND_PAUSE":
                    pause_codes = {event["code"] for event in health["events"] if event["severity"] == "PAUSE"}
                    gate_candidate_collapse = any(event["code"] == "GATE_CANDIDATE_COLLAPSE"
                                                  for event in health["events"])
                    if pause_codes == {"SUSTAINED_GATE_HEALTH_FAILURE"} and not gate_candidate_collapse:
                        metrics_row["health_interpretation"] = "gate_concentration_observation_only"
                        health = {**health, "action": "CONTINUE"}
                    if (
                        uab_resume is not None
                        and uab_resume["monitoring"] == "record_sustained_reconstruction_alerts_through_bound"
                        and pause_codes == {"SUSTAINED_RECONSTRUCTION_FAILURE"}
                    ):
                        metrics_row["health_interpretation"] = "reconstruction_observation_only_after_authorized_resume"
                        health = {**health, "action": "CONTINUE"}
            _append_jsonl(metrics_path, metrics_row)
        if dense_phase and completed_steps == dense_steps and getattr(model, "uab_interface", False):
            from aspd.multimodel.cli.evaluate_gemma4_em_pilot import measure_uab_transition

            uab_transition_sha = measure_uab_transition(
                experiment_c, dense_warmup, loaded, tokenizer, alignment_tokenizers, args.run_dir,
            )
        if dense_phase and completed_steps == dense_steps:
            dense_warmup.finish()
            dense_warmup = None
            frozen_representation_sha = _common_state_sha256(torch.nn.ModuleList(encoder_modules(model)))
        if (
            experiment_e and getattr(experiment_c, "uab_convergence", None) is not None
            and completed_steps == experiment_c.uab_convergence["replay_steps"]
        ):
            from aspd.multimodel.v3.uab_aspd import compare_replayed_owner

            checkpoint = experiment_c.uab_replay_checkpoint
            replay = compare_replayed_owner(model, checkpoint, rank)
            sidecar = json.loads((checkpoint / f"rank-{rank:05d}/sidecar.json").read_bytes())["runtime_state"]
            replay["gate_thresholds_match"] = delta_training.checkpoint_state() == sidecar["delta_aspd"]
            replay["frozen_bus_match"] = frozen_representation_sha == sidecar["staged_aspd"]["frozen_representation_sha256"]
            peers = [None] * world
            dist.all_gather_object(peers, replay)
            replay_passed = all(not row["mismatches"] and row["gate_thresholds_match"] and row["frozen_bus_match"]
                                for row in peers)
            if rank == 0:
                write_json_immutable(args.run_dir / "uab-pilot-replay.json", {
                    "status": "PASS" if replay_passed else "FAIL",
                    "steps": completed_steps,
                    "accepted_anchors": counter_payload["accepted"],
                    "optimizer_source": "deterministic_replay_from_original_seed",
                    "reference_manifest_sha256": _sha256(checkpoint / "manifest.json"),
                    "owners": peers,
                })
            if not replay_passed:
                raise RuntimeError("UAB pilot replay diverged before its 50M continuation")
        health = _broadcast_object(health)
        if health is not None and health["status"] == "ABORT":
            raise RuntimeError(f"ASPD v3.1 health monitor requested abort: {health['events']}")
        stop_requested = bool(
            _broadcast_object(
                (
                    stop_requested
                    or bool(
                        stop_request_file
                        and Path(stop_request_file).is_file()
                    )
                )
                if rank == 0
                else None
            )
        )
        health_pause_requested = bool(
            health is not None and health["action"] == "CHECKPOINT_AND_PAUSE"
        )
        milestone_diagnostic_requested = bool(
            config.experiment_family == MAIN500M_EXPERIMENT_FAMILY
            and args.mode == "main"
            and milestone_diagnostic_due(
                counter_payload["accepted"],
                review_milestones,
            )
        )
        final_continuation_authorized = bool(
            config.experiment_family == MAIN500M_EXPERIMENT_FAMILY
            and continuation_authorized_through(
                consumed_continuation_authorizations,
                review_milestones[-1],
            )
        )
        milestone_pause_requested = bool(
            milestone_diagnostic_requested
            and layer_masking is None
            and not final_continuation_authorized
            and milestone_pause_due(
                counter_payload["accepted"],
                review_milestones,
            )
        )
        pause_reasons = [
            reason
            for reason, requested in (
                ("HEALTH", health_pause_requested),
                ("MILESTONE", milestone_pause_requested),
            )
            if requested
        ]
        if pause_reasons:
            pending_review = {
                "policy_version": config.monitoring.milestone_policy_version,
                "reasons": pause_reasons,
                "accepted_exposures": int(counter_payload["accepted"]),
            }

        if staged_design is not None and not (stop_requested or health_pause_requested):
            control_match = dense_steps == 0 and experiment_c.model_only_checkpoint and completed_steps == (
                staged_design["pilot_steps"] - staged_design["dense_steps"]
            )
            staged_review = (
                dense_steps > 0 and completed_steps == staged_design["pilot_steps"]
                and experiment_c.staged_control is not None
            )
            if control_match or staged_review:
                from aspd.multimodel.cli.evaluate_gemma4_em_pilot import (
                    measure_pool_set,
                    summarize_pools,
                )

                pools = measure_pool_set(
                    experiment_c.spec, experiment_c.staged_population, experiment_c.calibration,
                    model, loaded, tokenizer, alignment_tokenizers, delta_training,
                    arm=experiment_c.arm, design=staged_design,
                )
                decision = None
                if rank == 0:
                    heldout_health, heldout_banks = summarize_pools(pools, experiment_c.spec.monitoring, experiment_c.arm)
                    review_payload = {
                        "git_sha": git_sha, "arm": experiment_c.arm, "optimizer_steps": completed_steps,
                        "population_sha256": staged_design["heldout_population_sha256"],
                        "pools": pools, "banks": heldout_banks, "dictionary_health": heldout_health,
                        "initial_common_state_by_rank": initial_common_states,
                        "accepted_exposures": completed_steps * 8192,
                        "completed_sparse_steps": completed_steps - dense_steps,
                    }
                    if staged_review:
                        decision = compare_heldout(review_payload, experiment_c.staged_control, staged_design["decision"])
                        review_payload["decision"] = decision
                    write_json_immutable(args.run_dir / "matched-heldout.json", review_payload)
                if staged_review:
                    decision = _broadcast_object(decision)
                    staged_pilot_stop = not decision["extend_sparse_training"]
        preflight_reload_due = args.mode == "preflight" and completed_steps == args.max_steps - 1
        checkpoint_boundary_required = bool(
            health_pause_requested
            or milestone_pause_requested
            or milestone_diagnostic_requested
            or preflight_reload_due
            or completed_steps == args.max_steps
            or stop_requested
            or staged_pilot_stop
        )
        experiment_d_export_due = (
            experiment_d and args.mode == "main"
            and completed_steps in config.runtime.model_only_milestone_steps
        )
        checkpoint_due = not args.skip_checkpoint and (
            checkpoint_retry_pending
            or experiment_d_export_due
            or health_pause_requested
            or milestone_pause_requested
            or milestone_diagnostic_requested
            or preflight_reload_due
            or staged_pilot_stop
            or (
                (args.mode in {"main", "controlled", "pilot"} or experiment_c is not None)
                and (
                    completed_steps % config.runtime.checkpoint_every_steps == 0
                    or completed_steps == args.max_steps
                    or stop_requested
                )
            )
        )
        exact_resume_final_update = exact_resume_parity_enabled and completed_steps == args.max_steps
        reference_only_update = exact_resume_final_update and not exact_resume_replay
        if experiment_c is not None and exact_resume_final_update:
            if reference_only_update:
                # Keep the step-before-final checkpoint as the replay source.
                checkpoint_due = False
            else:
                state_digests = [None] * world
                dist.all_gather_object(state_digests, _exact_training_state_digest(model, optimizer, scheduler))
                if state_digests != exact_resume_reference_digests:
                    raise RuntimeError(
                        "Experiment C next-update parity failed before checkpoint publication. "
                        f"Uninterrupted state={exact_resume_reference_digests}, "
                        f"resumed state={state_digests}"
                    )
        if (
            checkpoint_due
            and args.strategy == "model_owned"
            and args.mode == "main"
            and experiment_c is None
        ):
            checkpoint_manager.prune_before_atomic_replacement()
            storage_preflight = None
            if rank == 0:
                complete = checkpoint_manager.complete_checkpoints()
                storage_reference = (
                    complete[-1]
                    if complete
                    else args.resume_checkpoint
                )
                if storage_reference is not None:
                    latest_manifest = json.loads(
                        (storage_reference / "manifest.json").read_text(encoding="utf-8")
                    )
                    estimated_checkpoint_bytes = int(latest_manifest["bytes_before_manifest"])
                elif layer_masking is not None:
                    estimated_checkpoint_bytes = layer_masking.full_checkpoint_reference_bytes
                else:
                    raise RuntimeError(
                        "main checkpoint replacement has no complete recovery source"
                    )
                growth_margin_bytes = max(
                    CHECKPOINT_GROWTH_MINIMUM_BYTES,
                    estimated_checkpoint_bytes // 10,
                )
                free_bytes = _checkpoint_storage_free_bytes(checkpoint_manager.root)
                reserve_bytes = int(config.monitoring.storage_reserve_bytes)
                storage_preflight = {
                    "step": completed_steps,
                    "storage_reference": str(storage_reference),
                    "free_bytes": free_bytes,
                    "estimated_checkpoint_bytes": estimated_checkpoint_bytes,
                    "growth_margin_bytes": growth_margin_bytes,
                    "reserve_bytes": reserve_bytes,
                    "required_free_bytes": (
                        estimated_checkpoint_bytes
                        + growth_margin_bytes
                        + reserve_bytes
                    ),
                    "ready": _checkpoint_storage_ready(
                        free_bytes=free_bytes,
                        checkpoint_bytes=estimated_checkpoint_bytes,
                        reserve_bytes=reserve_bytes,
                        growth_margin_bytes=growth_margin_bytes,
                    ),
                }
                if args.layer_masking_lean_production:
                    project_used_bytes = layer_masking.project_usage_bytes()
                    next_write_bytes = max(
                        estimated_checkpoint_bytes, layer_masking.full_checkpoint_reference_bytes
                    ) + growth_margin_bytes
                    storage_preflight["project_used_bytes"] = project_used_bytes
                    storage_preflight["project_ceiling_bytes"] = PRODUCTION_STORAGE_CEILING_BYTES
                    storage_preflight["project_peak_bytes"] = project_used_bytes + next_write_bytes
                    storage_preflight["ready"] &= (
                        storage_preflight["project_peak_bytes"] <= PRODUCTION_STORAGE_CEILING_BYTES
                    )
                _append_jsonl(
                    args.run_dir / "checkpoint_storage_preflight.jsonl",
                    storage_preflight,
                )
            storage_preflight = _broadcast_object(storage_preflight)
            if not bool(storage_preflight["ready"]):
                if checkpoint_boundary_required:
                    raise RuntimeError(
                        "mandatory checkpoint lacks atomic-write headroom: "
                        f"{storage_preflight}"
                    )
                checkpoint_retry_pending = True
                checkpoint_due = False
            else:
                checkpoint_retry_pending = False
        if staged_design is not None:
            if dense_phase and stop_requested:
                raise RuntimeError("Dense phase interrupted before a resumable sparse checkpoint")
            checkpoint_due &= not dense_phase and checkpoint_boundary_required
        if checkpoint_due and experiment_c is not None:
            # Retain both complete checkpoints until the staged replacement verifies.
            c_storage = _broadcast_object(
                experiment_c.storage_ready(
                    experiment_c.storage["one_full_checkpoint_estimate_bytes"]
                )
                if rank == 0
                else None
            )
            if not c_storage["ready"]:
                raise RuntimeError(f"Experiment C checkpoint storage admission failed: {c_storage}")
        if checkpoint_due:
            torch.cuda.synchronize()
            checkpoint_started = time.perf_counter()
            receipt = None
            stream_state = None
            prefetched_pool = None
            if rank == 0:
                prefetched_pool = prefetcher.checkpoint_payload()
                receipt = ledger.checkpoint_receipt(
                    expected_optimizer_steps=completed_steps
                ).payload()
                stream_state = stream.state_dict()
            receipt = _broadcast_object(receipt)
            health_monitor_state = _broadcast_object(
                health_monitor.state_dict() if health_monitor is not None else None
            )
            runtime_state = {
                "completed_steps": completed_steps,
                "accepted_exposures": completed_steps * 8192,
                "source_completed_steps": (
                    None if controlled is None else controlled.source_checkpoint_step
                ),
                "source_accepted_exposures": (
                    None if controlled is None else controlled.source_accepted_exposures
                ),
                "controlled_contract_fingerprint": (
                    None if controlled is None else controlled.fingerprint()
                ),
                "ledger_receipt": receipt,
                "stream": stream_state,
                "prefetched_pool": prefetched_pool,
                "health_monitor": health_monitor_state,
                "pending_review": pending_review,
                "consumed_continuation_authorizations": (
                    consumed_continuation_authorizations
                ),
            }
            if layer_masking is not None:
                runtime_state["stochastic_layer_masking"] = masking_metadata
            if delta_training is not None:
                runtime_state["delta_aspd"] = delta_training.checkpoint_state()
            if staged_design is not None:
                runtime_state["staged_aspd"] = {
                    "dense_steps": dense_steps,
                    "sparse_steps": completed_steps - dense_steps,
                    "frozen_representation_sha256": frozen_representation_sha,
                    "auxk_canary_sha256": staged_auxk_sha,
                }
                if getattr(model, "uab_interface", False):
                    runtime_state["staged_aspd"]["uab_transition_sha256"] = uab_transition_sha
                if (getattr(experiment_c, "uab_convergence", None) is not None
                        and completed_steps >= experiment_c.uab_convergence["replay_steps"]):
                    runtime_state["staged_aspd"]["uab_replay_sha256"] = _sha256(args.run_dir / "uab-pilot-replay.json")
                if frozen_representation_sha is not None and _common_state_sha256(
                    torch.nn.ModuleList(encoder_modules(model))
                ) != frozen_representation_sha:
                    raise RuntimeError("Frozen dense representation changed during sparse training")
            save_started = time.perf_counter()
            if args.strategy == "model_owned":
                checkpoint_manifest = checkpoint_manager.save(
                    step=completed_steps,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    runtime_state=runtime_state,
                    config_fingerprint=config.fingerprint(),
                    config_file_sha256=config_sha,
                    dataset_manifest_sha256=dataset_manifest["manifest_sha256"],
                    model_key=local_key,
                    experiment_metadata={
                        "experiment_family": config.experiment_family,
                        "model_order": list(model_order),
                        "activation_target_normalization": getattr(
                            config.objective, "activation_target_normalization", "none"
                        ),
                        "activation_target_epsilon": float(
                            getattr(config.objective, "activation_target_epsilon", 1e-6)
                        ),
                        "activation_reconstruction_scale": getattr(
                            config.objective, "activation_reconstruction_scale", "none"
                        ),
                        "oracle_norm_evaluation": bool(
                            getattr(config.objective, "oracle_norm_evaluation", False)
                        ),
                        "factorial_arm_id": getattr(config, "arm_id", None),
                        **({"delta_aspd": delta_training.identity} if delta_training is not None else {}),
                        **(
                            {"stochastic_layer_masking": masking_metadata}
                            if layer_masking is not None
                            else {}
                        ),
                        "encoder_mixer": getattr(
                            config.architecture, "encoder_mixer", "hierarchical_transformer"
                        ),
                        "auxk_score_source": getattr(
                            config.objective, "auxk_score_source", "post_relu"
                        ),
                        "auxk_softplus_temperature": getattr(
                            config.objective, "auxk_softplus_temperature", None
                        ),
                    },
                    recovery_databases=(
                        {
                            "exposure_ledger.sqlite": ledger.path,
                            **(
                                stream.recovery_databases()
                                if experiment_c is not None
                                else {"stream_dedup.sqlite": stream.dedup.path}
                            ),
                        }
                        if rank == 0
                        else None
                    ),
                )
            else:
                checkpoint_manifest = checkpoint_manager.save(
                    step=completed_steps,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    runtime_state=runtime_state,
                    config_fingerprint=config.fingerprint(),
                    config_file_sha256=config_sha,
                    dataset_manifest_sha256=dataset_manifest["manifest_sha256"],
                )
            checkpoint_save_seconds = time.perf_counter() - save_started
            checkpoint_path = args.run_dir / "checkpoints" / f"step-{completed_steps:09d}"
            if preflight_reload_due and exact_resume_parity_enabled:
                checkpoint_probe_parameter = next(model.parameters())
                checkpoint_probe_parameter_value = (
                    checkpoint_probe_parameter.detach().reshape(-1)[0].clone()
                )
                optimizer_state = optimizer.state.get(checkpoint_probe_parameter, {})
                optimizer_probes = [
                    (key, value)
                    for key, value in optimizer_state.items()
                    if isinstance(value, torch.Tensor) and value.numel() > 1
                ]
                if not optimizer_probes:
                    raise RuntimeError(
                        "preflight found no materialized Adam tensor to restore"
                    )
                checkpoint_probe_optimizer_key, checkpoint_probe_optimizer = (
                    optimizer_probes[0]
                )
                checkpoint_probe_optimizer_value = (
                    checkpoint_probe_optimizer.detach().reshape(-1)[0].clone()
                )
            elif preflight_reload_due:
                probe_parameter = next(model.parameters())
                probe_parameter_value = probe_parameter.detach().reshape(-1)[0].clone()
                optimizer_state = optimizer.state.get(probe_parameter, {})
                optimizer_probes = [
                    (key, value)
                    for key, value in optimizer_state.items()
                    if isinstance(value, torch.Tensor) and value.numel() > 1
                ]
                if not optimizer_probes:
                    raise RuntimeError("preflight found no materialized Adam tensor to restore")
                probe_optimizer_key, probe_optimizer = optimizer_probes[0]
                probe_optimizer_value = probe_optimizer.detach().reshape(-1)[0].clone()
                with torch.no_grad():
                    probe_parameter.reshape(-1)[0].add_(1)
                    probe_optimizer.reshape(-1)[0].add_(1)
                reload_started = time.perf_counter()
                if args.strategy == "model_owned":
                    restored_runtime, _ = checkpoint_manager.load(
                        path=checkpoint_path,
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        config_fingerprint=config.fingerprint(),
                        config_file_sha256=config_sha,
                        dataset_manifest_sha256=dataset_manifest["manifest_sha256"],
                        expected_model_key=local_key,
                    )
                else:
                    restored_runtime, _ = checkpoint_manager.load(
                        path=checkpoint_path,
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        config_fingerprint=config.fingerprint(),
                        config_file_sha256=config_sha,
                        dataset_manifest_sha256=dataset_manifest["manifest_sha256"],
                    )
                if int(restored_runtime["completed_steps"]) != completed_steps:
                    raise RuntimeError("checkpoint restored the wrong optimizer step")
                if rank == 0:
                    if health_monitor is not None:
                        health_state = restored_runtime.get("health_monitor")
                        if not isinstance(health_state, dict):
                            raise RuntimeError(
                                "preflight checkpoint omitted sustained health-monitor state"
                            )
                        health_monitor.load_state_dict(health_state)
                    stream.load_state_dict(restored_runtime["stream"])
                    prefetcher.restore(restored_runtime.get("prefetched_pool"))
                    ledger.recover_to_receipt(
                        ExposureLedgerReceipt.from_payload(
                            restored_runtime["ledger_receipt"]
                        )
                    )
                dist.barrier()
                checkpoint_reload_seconds = time.perf_counter() - reload_started
                checkpoint_seconds += checkpoint_reload_seconds
                if not torch.equal(
                    probe_parameter.detach().reshape(-1)[0], probe_parameter_value
                ) or not torch.equal(
                    optimizer.state[probe_parameter][probe_optimizer_key].detach().reshape(-1)[0],
                    probe_optimizer_value,
                ):
                    raise RuntimeError(
                        "DCP reload did not restore the perturbed parameter/Adam probe"
                    )
                checkpoint_restore_probe = "PASS"
                resumed = True
            if experiment_c is not None:
                checkpoint_manager.verify_and_rotate(
                    checkpoint_path,
                    predecessor=None if getattr(experiment_c, "preserve_predecessor", False)
                    else experiment_c.predecessor,
                    allowed_job_root=experiment_c.output_root,
                )
            elif not preflight_reload_due and args.mode in {"main", "controlled", "pilot"}:
                checkpoint_manager.prune_after_verified_replacement()
            if experiment_c is not None and completed_steps in config.runtime.model_only_milestone_steps:
                from aspd.multimodel.v3.experiment_c_training import finalize_model_only

                export_storage = _broadcast_object(
                    experiment_c.storage_ready(
                        experiment_c.storage["one_full_checkpoint_estimate_bytes"]
                    )
                    if rank == 0 else None
                )
                if export_storage["ready"]:
                    finalize_model_only(model, checkpoint_path, args.run_dir, step=completed_steps)
                elif rank == 0:
                    _append_jsonl(args.run_dir / "model_only_storage_blockers.jsonl", export_storage)
            torch.cuda.synchronize()
            checkpoint_seconds = time.perf_counter() - checkpoint_started
            if rank == 0 and milestone_diagnostic_requested:
                if checkpoint_path is None or checkpoint_manifest is None:
                    raise RuntimeError("milestone diagnostic has no complete checkpoint")
                if args.layer_masking_lean_production:
                    ledger_dir = args.run_dir / "milestone_manifests"
                    ledger_dir.mkdir(exist_ok=True)
                    write_json_immutable(
                        ledger_dir / f"step-{completed_steps:09d}.json", checkpoint_manifest
                    )
                write_json_immutable(
                    args.run_dir
                    / f"milestone_diagnostic_step_{completed_steps:09d}.json",
                    {
                        "schema_version": 1,
                        "status": "CONTINUE_TO_FINAL"
                        if final_continuation_authorized or layer_masking is not None
                        else "PENDING_RESEARCHER_REVIEW",
                        "optimizer_step": completed_steps,
                        "accepted_exposures": int(counter_payload["accepted"]),
                        "checkpoint_path": str(checkpoint_path),
                        "checkpoint_manifest_sha256": _sha256(
                            checkpoint_path / "manifest.json"
                        ),
                        "scientific_review": milestone_scientific_summary(metrics_row),
                        "consumed_continuation_authorizations": (
                            consumed_continuation_authorizations
                        ),
                    },
                )
        # The first terminal update is the in-memory parity reference. Publish the
        # probe only after the replay has matched and its checkpoint is complete.
        if (
            (capture_ablation or experiment_d)
            and not reference_only_update
            and (completed_steps in PROBE_STEPS or checkpoint_boundary_required)
        ):
            if experiment_d:
                probe_bytes = experiment_c.spec.storage_projection(
                    used=0, steps=1221, free=0, ceiling=0,
                )["encoder_probe_bytes"]
            else:
                probe_bytes = experiment_c.matched.probe_bytes()
            reserve = _broadcast_object(
                experiment_c.storage_ready(probe_bytes) if rank == 0 else None
            )
            if not reserve["ready"]:
                raise RuntimeError(f"C.2 encoder probe lacks storage admission: {reserve}")
            save_probe(model, args.run_dir, completed_steps, rank, config.fingerprint())
        if exact_resume_final_update:
            local_digest = _exact_training_state_digest(model, optimizer, scheduler)
            gathered_digests = [None] * world
            dist.all_gather_object(gathered_digests, local_digest)
            if reference_only_update:
                exact_resume_reference_digests = gathered_digests
                mask_replay_reference = mask_diagnostics
                if (
                    checkpoint_path is None
                    or checkpoint_probe_parameter is None
                    or checkpoint_probe_parameter_value is None
                    or checkpoint_probe_optimizer_key is None
                    or checkpoint_probe_optimizer_value is None
                ):
                    raise RuntimeError(
                        "exact-resume parity probe has no step-before-final checkpoint"
                    )
                with torch.no_grad():
                    checkpoint_probe_parameter.reshape(-1)[0].add_(1)
                    optimizer.state[checkpoint_probe_parameter][
                        checkpoint_probe_optimizer_key
                    ].reshape(-1)[0].add_(1)
                reload_started = time.perf_counter()
                restored_runtime, _ = checkpoint_manager.load(
                    path=checkpoint_path,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    config_fingerprint=config.fingerprint(),
                    config_file_sha256=config_sha,
                    dataset_manifest_sha256=dataset_manifest["manifest_sha256"],
                    expected_model_key=local_key,
                )
                if delta_training is not None:
                    delta_training.restore(restored_runtime["delta_aspd"])
                if int(restored_runtime["completed_steps"]) != args.max_steps - 1:
                    raise RuntimeError("exact-resume probe restored the wrong step")
                if rank == 0:
                    if health_monitor is not None:
                        health_state = restored_runtime.get("health_monitor")
                        if not isinstance(health_state, dict):
                            raise RuntimeError(
                                "preflight checkpoint omitted sustained health-monitor state"
                            )
                        health_monitor.load_state_dict(health_state)
                    stream.load_state_dict(restored_runtime["stream"])
                    prefetcher.restore(restored_runtime.get("prefetched_pool"))
                    ledger.recover_to_receipt(
                        ExposureLedgerReceipt.from_payload(restored_runtime["ledger_receipt"])
                    )
                dist.barrier()
                checkpoint_reload_seconds = time.perf_counter() - reload_started
                checkpoint_seconds += checkpoint_reload_seconds
                if not torch.equal(
                    checkpoint_probe_parameter.detach().reshape(-1)[0],
                    checkpoint_probe_parameter_value,
                ) or not torch.equal(
                    optimizer.state[checkpoint_probe_parameter][
                        checkpoint_probe_optimizer_key
                    ]
                    .detach()
                    .reshape(-1)[0],
                    checkpoint_probe_optimizer_value,
                ):
                    raise RuntimeError(
                        "DCP reload did not restore the perturbed parameter/Adam probe"
                    )
                checkpoint_restore_probe = "PASS"
                resumed = True
                exact_resume_replay = True
                completed_steps = int(restored_runtime["completed_steps"])
                health_pause_requested = False
                milestone_pause_requested = False
                continue
            exact_resume_replayed_digests = gathered_digests
            if exact_resume_replayed_digests != exact_resume_reference_digests:
                raise RuntimeError(
                    "real three-model uninterrupted/resumed state digests differ: "
                    f"reference={exact_resume_reference_digests}, "
                    f"resumed={exact_resume_replayed_digests}"
                )
            if mask_replay_reference != mask_diagnostics:
                raise RuntimeError("uninterrupted and resumed layer-mask sequences differ")
            exact_resume_parity = "BITWISE_EXACT"
        if args.mode == "resume_validation" and completed_steps == args.max_steps:
            if resume_validation_contract is None:
                raise RuntimeError("resume-validation contract disappeared")
            local_digest = _exact_training_state_digest(model, optimizer, scheduler)
            gathered_digests = [None] * world
            dist.all_gather_object(gathered_digests, local_digest)
            reference_report = None
            if rank == 0:
                reference_report = json.loads(
                    Path(resume_validation_contract["preflight_report"]).read_text(
                        encoding="utf-8"
                    )
                )
            reference_report = _broadcast_object(reference_report)
            exact_resume_reference_digests = reference_report.get(
                "uninterrupted_state_sha256_by_rank"
            )
            exact_resume_replayed_digests = gathered_digests
            if exact_resume_replayed_digests != exact_resume_reference_digests:
                raise RuntimeError(
                    "external-process resumed state differs from uninterrupted state: "
                    f"reference={exact_resume_reference_digests}, "
                    f"resumed={exact_resume_replayed_digests}"
                )
            exact_resume_parity = "BITWISE_EXACT"
        if stop_requested or health_pause_requested or milestone_pause_requested or staged_pilot_stop:
            break
        if profiler is not None:
            profiler.step()

    if profiler is not None:
        profiler.__exit__(None, None, None)
        profiler.export_chrome_trace(str(args.run_dir / f"torch_profile_rank{rank:02d}.json"))

    if telemetry is not None:
        _stop_gpu_telemetry(*telemetry)

    gate_statistics = None
    final_decoder_norms_by_rank = None
    if args.strategy == "model_owned":
        local_gate_statistics: dict[str, dict[str, float | int]] = {}
        for site in ("pre", "mid"):
            utilization = model.gates[site].utilization()
            local_gate_statistics[site] = {
                "accepted_anchor_count": int(utilization["accepted_anchor_count"]),
                "used_feature_count": int(utilization["used_feature_count"]),
                "dead_feature_count": int(utilization["dead_feature_count"]),
                "threshold": float(utilization["threshold"].float().item()),
            }
        gate_statistics = [None] * world
        dist.all_gather_object(gate_statistics, local_gate_statistics)
        final_decoder_norms_by_rank = [None] * world
        dist.all_gather_object(
            final_decoder_norms_by_rank, model.activation_decoder_norm_report()
        )

    final_source_state_sha256 = _module_state_digest(loaded.forward_model)
    local_source_state = {
        "rank": rank,
        "model": local_key,
        "initial_sha256": initial_source_state_sha256,
        "final_sha256": final_source_state_sha256,
        "status": (
            "PASS"
            if final_source_state_sha256 == initial_source_state_sha256
            else "FAIL"
        ),
    }
    source_state_immutability = [None] * world
    dist.all_gather_object(source_state_immutability, local_source_state)
    if any(item["status"] != "PASS" for item in source_state_immutability):
        raise RuntimeError(
            f"frozen source-model state changed during training: {source_state_immutability}"
        )

    if rank == 0:
        raw_rows = [json.loads(line) for line in metrics_path.read_text().splitlines()]
        # Resume validation deliberately records the uninterrupted step and then its
        # resumed replay. Preserve both raw rows on disk, but report the final occurrence
        # for each optimizer step so exposure/throughput summaries are not double counted.
        rows, exact_data_replay = _canonical_metric_rows(
            raw_rows,
            exact_replay_step=(args.max_steps if exact_resume_parity_enabled else None),
        )
        if args.mode == "resume_validation":
            if resume_validation_contract is None:
                raise RuntimeError("resume-validation contract disappeared")
            reference_report = json.loads(
                Path(resume_validation_contract["preflight_report"]).read_text(
                    encoding="utf-8"
                )
            )
            reference_data = reference_report.get("exact_data_replay")
            compared_fields = (
                "ordered_anchor_ids_sha256",
                "accepted_exposures",
                "unique_anchors",
                "repeated_exposures",
            )
            final_row = rows[-1]
            mismatch = {
                field: {
                    "uninterrupted": (
                        None if not isinstance(reference_data, dict) else reference_data.get(field)
                    ),
                    "resumed": final_row.get(field),
                }
                for field in compared_fields
                if not isinstance(reference_data, dict)
                or reference_data.get(field) != final_row.get(field)
            }
            if mismatch:
                raise RuntimeError(f"external-process data replay mismatch: {mismatch}")
            exact_data_replay = {
                "step": args.max_steps,
                **{field: final_row[field] for field in compared_fields},
            }
        measured = [row for row in rows if not row["warmup"]]
        step_times = sorted(row["seconds"] for row in measured)

        def percentile(fraction: float) -> float:
            index = min(len(step_times) - 1, math.ceil(fraction * len(step_times)) - 1)
            return step_times[index]

        checkpoint_bytes = (
            sum(path.stat().st_size for path in checkpoint_path.rglob("*") if path.is_file())
            if checkpoint_path is not None
            else 0
        )
        report = {
            "schema_version": 1,
            "status": (
                "PAUSED_HEALTH_AND_MILESTONE_REVIEW"
                if health_pause_requested and milestone_pause_requested
                else "PAUSED_HEALTH_REVIEW"
                if health_pause_requested
                else "PAUSED_MILESTONE_REVIEW"
                if milestone_pause_requested
                else "PASS"
            ),
            "mode": args.mode,
            "strategy": args.strategy,
            "git_sha": git_sha,
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "config_fingerprint": config.fingerprint(),
            "execution_contract_fingerprint": (
                config.execution_contract_fingerprint()
                if config.experiment_family == MAIN500M_EXPERIMENT_FAMILY
                else None
            ),
            "config_file_sha256": config_sha,
            "dataset_manifest_sha256": dataset_manifest["manifest_sha256"],
            "alignment_manifest_sha256": alignment_manifest["manifest_sha256"],
            "world_size": world,
            "logical_target_count": logical_target_count,
            "model_revisions": {model.key: model.revision for model in config.models},
            "source_correctness": source_smokes,
            "runtime": runtime_payload,
            "runtime_fingerprint": runtime_fingerprint,
            "optimizer_steps": completed_steps,
            "accepted_exposures": completed_steps * 8192,
            "warmup_steps": args.warmup_steps,
            "measured_steps": len(measured),
            "step_seconds_p50": percentile(0.50),
            "step_seconds_p95": percentile(0.95),
            "accepted_anchors_per_second": 8192 / (sum(step_times) / len(step_times)),
            "elapsed_seconds": time.perf_counter() - started,
            "checkpoint_path": None if checkpoint_path is None else str(checkpoint_path),
            "checkpoint_bytes": checkpoint_bytes,
            "checkpoint_seconds_save_reload": checkpoint_seconds,
            "checkpoint_seconds_save": checkpoint_save_seconds,
            "checkpoint_seconds_reload": checkpoint_reload_seconds,
            "checkpoint_parameter_and_adam_restore_probe": checkpoint_restore_probe,
            "uninterrupted_vs_resumed_next_update": exact_resume_parity,
            "uninterrupted_state_sha256_by_rank": exact_resume_reference_digests,
            "resumed_state_sha256_by_rank": exact_resume_replayed_digests,
            "exact_data_replay": exact_data_replay,
            "source_state_immutability_by_rank": source_state_immutability,
            "resume_validation_contract_sha256": (
                None
                if args.resume_validation_contract is None
                else _sha256(args.resume_validation_contract)
            ),
            "external_resume_checkpoint": (
                None if args.resume_checkpoint is None else str(args.resume_checkpoint)
            ),
            "checkpoint_manifest": checkpoint_manifest,
            "dcp_save_reload_resume_update": (
                "PASS"
                if resumed
                and completed_steps == args.max_steps
                and (
                    not exact_resume_parity_enabled
                    or exact_resume_parity == "BITWISE_EXACT"
                )
                else "NOT_RUN"
            ),
            "peak_gpu_memory_by_rank": rows[-1]["gpu_memory"],
            "stage_seconds_mean": {
                name: sum(row["stage_seconds"].get(name, 0.0) for row in measured) / len(measured)
                for name in sorted({name for row in measured for name in row["stage_seconds"]})
            },
            "gpu_telemetry": _summarize_gpu_telemetry(telemetry_path),
            "gate_statistics_by_rank": gate_statistics,
            "initial_common_state_by_rank": initial_common_states,
            "initial_activation_decoder_norms_by_rank": initial_decoder_norms_by_rank,
            "final_reconstruction_scales_by_rank": rows[-1]["reconstruction_scales_by_rank"],
            "final_activation_decoder_norms_by_rank": final_decoder_norms_by_rank,
            "pending_review": pending_review,
            "consumed_continuation_authorizations": (
                consumed_continuation_authorizations
            ),
        }
        if experiment_c is not None:
            if experiment_c.auxk_canary_sha256 is not None:
                report["experiment_c_auxk_canary_sha256"] = experiment_c.auxk_canary_sha256
            report["experiment_c_final_accounting"] = {
                key: rows[-1][key] for key in ("accepted_exposures", "unique_anchors", "repeated_exposures")
            }
        if delta_training is not None:
            report["delta_aspd"] = delta_training.identity
            report["initial_storage"] = initial_storage
            if experiment_e and args.mode == "main":
                report["experiment_e_pilot_heldout_sha256"] = experiment_c.pilot_heldout_sha256
        if matched_sources:
            report["experiment_c1"] = {
                "arm": experiment_c.arm,
                "ordered_four_model_pools_sha256": experiment_c.alignment["ordered_pools_sha256"],
                "shared_encoder_initial_sha256": matched_shared_initial_sha256,
                "output_projection_bank": "pre",
                "initial_storage": initial_storage,
            }
        if capture_ablation:
            report["experiment_c2"] = {
                "arm": experiment_c.matched.capture_arm,
                "pre_capture": "input_layernorm",
                "mid_capture": {
                    key: experiment_c.matched.layout_by_model[key].residual_mid_suffix
                    for key in experiment_c.order
                },
                "reference_job": experiment_c.matched.reference_manifest["slurm_job_id"],
                "initialization_and_runtime_match": "PASS",
                "paired_reference_steps": min(completed_steps, len(experiment_c.matched.reference_rows)),
            }
        if layer_masking is not None:
            report["stochastic_layer_masking"] = masking_metadata
            report["storage_admission"] = json.loads(args.layer_masking_storage_report.read_text())
            if args.mode == "preflight":
                report["layer_masking_support_agreement"] = "PASS"
                report["layer_masking_preflight_anchor_digests"] = [
                    row["ordered_anchor_ids_sha256"] for row in rows
                ]
                report["layer_masking_by_rank"] = [
                    row["layer_masking_by_rank"] for row in rows
                ]
        if health_pause_requested or milestone_pause_requested:
            report["scientific_review"] = milestone_scientific_summary(rows[-1])
            report["recovery_checkpoint"] = {
                "path": None if checkpoint_path is None else str(checkpoint_path),
                "manifest_sha256": (
                    None
                    if checkpoint_path is None
                    else _sha256(checkpoint_path / "manifest.json")
                ),
                "status": (
                    None if checkpoint_manifest is None else checkpoint_manifest.get("status")
                ),
            }
        if controlled is not None:
            report["controlled_retrain"] = {
                "arm": controlled.arm,
                "contract_file_sha256": controlled_sha,
                "contract_fingerprint": controlled.fingerprint(),
                "source_checkpoint": controlled.source_checkpoint,
                "source_checkpoint_manifest_sha256": controlled.source_checkpoint_manifest_sha256,
                "source_checkpoint_step": controlled.source_checkpoint_step,
                "source_accepted_exposures": controlled.source_accepted_exposures,
                "new_accepted_exposures": completed_steps * 8192,
                "total_exposures_including_source": (
                    controlled.source_accepted_exposures + completed_steps * 8192
                ),
                "rank_one_matrix_factors": "FROZEN",
                "optimizer_state": controlled.optimizer_state,
            }
        report_path = (
            args.run_dir / f"continuation_review_step_{completed_steps:09d}.json"
            if health_pause_requested or milestone_pause_requested
            else args.run_dir / f"signal_checkpoint_step_{completed_steps:09d}.json"
            if stop_requested
            else args.run_dir / "benchmark_report.json"
        )
        write_json_immutable(report_path, report)
        if stop_requested and signal_completion_artifact:
            completion_path = Path(signal_completion_artifact)
            if completion_path.parent != args.run_dir:
                raise ValueError(
                    "signal completion artifact must be inside the run directory"
                )
            if checkpoint_path is None or checkpoint_manifest is None:
                raise RuntimeError("signal stop completed without a checkpoint")
            manifest_path = checkpoint_path / "manifest.json"
            if checkpoint_manifest.get("status") != "COMPLETE" or not manifest_path.is_file():
                raise RuntimeError("signal stop checkpoint is not COMPLETE")
            write_json_immutable(
                completion_path,
                {
                    "schema_version": 1,
                    "status": "SIGNAL_CHECKPOINT_COMPLETE",
                    "optimizer_step": completed_steps,
                    "accepted_exposures": completed_steps * 8192,
                    "checkpoint_path": str(checkpoint_path),
                    "checkpoint_manifest_sha256": _sha256(manifest_path),
                    "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                    "slurm_restart_count": int(
                        os.environ.get("SLURM_RESTART_COUNT", "0")
                    ),
                },
            )
        if (
            args.mode == "preflight"
            and not health_pause_requested
            and not milestone_pause_requested
        ):
            expected_preflight = (
                args.run_dir / "preflight_report.json"
                if layer_masking is not None or experiment_e
                else Path(config.runtime.preflight_evidence)
            )
            if args.run_dir != expected_preflight.parent:
                raise ValueError(
                    "final preflight run directory must equal the configured evidence directory"
                )
            write_json_immutable(expected_preflight, report)
        print(json.dumps(report, sort_keys=True), flush=True)
        prefetcher.close()
        stream.close()
        ledger.close()
    dist.barrier()
    dist.destroy_process_group()
    if health_pause_requested:
        raise SystemExit(86)
    if milestone_pause_requested:
        raise SystemExit(87)
    if stop_requested and not signal_completion_artifact:
        raise SystemExit(99)


if __name__ == "__main__":
    main()
