"""Atomic per-owner DCP checkpoints for the heterogeneous three-rank 2B trainer."""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
from collections.abc import Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch import nn
from torch.distributed.checkpoint.filesystem import FileSystem
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_model_state_dict,
    get_state_dict,
    set_model_state_dict,
    set_state_dict,
)

from aspd.multimodel.v3.distributed_checkpoint import (
    _BoundedFileSystemWriter,
    _sha256,
    _write_json_fsync,
    capture_rng_state,
    restore_rng_state,
)


class _WriteBudget:
    def __init__(self, stream, filesystem):
        self.stream = stream
        self.filesystem = filesystem

    def __getattr__(self, name):
        return getattr(self.stream, name)

    def write(self, data):
        if self.filesystem.written + memoryview(data).nbytes > self.filesystem.limit:
            self.filesystem.exceeded = True
            raise OSError("Compressed checkpoint exceeded its admitted per-rank write budget")
        written = self.stream.write(data)
        self.filesystem.written += written
        return written


class _BudgetedCheckpointFileSystem(FileSystem):
    """Cap physical payload bytes for a single-threaded compressed DCP writer."""

    def __init__(self, limit):
        self.limit = limit
        self.written = 0
        self.exceeded = False

    @contextmanager
    def create_stream(self, path, mode):
        try:
            with super().create_stream(path, mode) as stream:
                yield _WriteBudget(stream, self) if "w" in mode or "x" in mode else stream
        except Exception as exc:
            if self.exceeded:
                raise OSError("Compressed checkpoint exceeded its admitted per-rank write budget") from exc
            raise


def _model_owned_writer(path, compressed_rank_bytes=None):
    extensions = None
    if compressed_rank_bytes is not None:
        from torch.distributed.checkpoint._extension import ZStandard

        extensions = [ZStandard()]
    writer = _BoundedFileSystemWriter(
        path, single_file_per_rank=False, sync_files=True, thread_count=1,
        per_thread_copy_ahead=10_000_000, overwrite=False, _extensions=extensions,
    )
    if compressed_rank_bytes is not None:
        writer.fs = _BudgetedCheckpointFileSystem(compressed_rank_bytes)
    return writer


class ModelOwnedCheckpoint:
    """One independent DCP shard per model owner plus an atomic global marker."""

    SCHEMA_VERSION = 1

    def __init__(
        self,
        root: str | Path,
        *,
        keep_complete: int = 2,
        protected_steps: tuple[int, ...] = (),
        verified_rolling: bool = False,
        compressed_payload_bytes: int | None = None,
        model_only: bool = False,
    ):
        if keep_complete < (1 if verified_rolling else 2):
            raise ValueError("model-owned training retains at least two checkpoints")
        self.root = Path(root)
        self.keep_complete = keep_complete
        self.verified_rolling = verified_rolling
        if compressed_payload_bytes is not None and (not verified_rolling or compressed_payload_bytes <= 0):
            raise ValueError("Compressed DCP requires verified rolling checkpointing and a positive write budget")
        self.compressed_payload_bytes = compressed_payload_bytes
        self.model_only = model_only
        self.protected_checkpoints = frozenset(f"step-{step:09d}" for step in protected_steps)

    @staticmethod
    def _rank_world() -> tuple[int, int]:
        if not dist.is_initialized():
            raise RuntimeError("model-owned checkpointing requires distributed")
        return dist.get_rank(), dist.get_world_size()

    def _paths(self, step: int) -> tuple[Path, Path]:
        name = f"step-{step:09d}"
        return self.root / f".{name}.incomplete", self.root / name

    @staticmethod
    def _snapshot_sqlite(source: Path, destination: Path) -> None:
        """Create a transactionally consistent, fsynced SQLite recovery snapshot."""

        if not source.is_file():
            raise FileNotFoundError(f"checkpoint recovery database is missing: {source}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        source_connection = sqlite3.connect(f"file:{source}?mode=ro", uri=True)
        destination_connection = sqlite3.connect(destination)
        try:
            source_connection.backup(destination_connection)
            result = destination_connection.execute("PRAGMA quick_check").fetchone()
            if result != ("ok",):
                raise ValueError(f"checkpoint recovery database failed quick_check: {destination}")
            destination_connection.commit()
        finally:
            destination_connection.close()
            source_connection.close()
        file_descriptor = os.open(destination, os.O_RDONLY)
        try:
            os.fsync(file_descriptor)
        finally:
            os.close(file_descriptor)

    @staticmethod
    def _copy_sqlite_exact(source: Path, destination: Path) -> None:
        """Copy an immutable SQLite snapshot byte-for-byte and verify readability."""

        shutil.copyfile(source, destination)
        connection = sqlite3.connect(f"file:{destination}?mode=ro", uri=True)
        try:
            result = connection.execute("PRAGMA quick_check").fetchone()
            if result != ("ok",):
                raise ValueError(f"restored SQLite database failed quick_check: {destination}")
        finally:
            connection.close()
        file_descriptor = os.open(destination, os.O_RDONLY)
        try:
            os.fsync(file_descriptor)
        finally:
            os.close(file_descriptor)

    @staticmethod
    def _validate_recovery_names(values: Mapping[str, str | Path]) -> None:
        for name in values:
            path = Path(name)
            if path.name != name or name not in {
                "exposure_ledger.sqlite",
                "stream_dedup.sqlite",
                "stream_dedup_related.sqlite",
            }:
                raise ValueError(f"unsupported checkpoint recovery database name: {name}")

    def save(
        self,
        *,
        step: int,
        model: nn.Module,
        optimizer: Any,
        scheduler: Any,
        runtime_state: Mapping[str, Any],
        config_fingerprint: str,
        config_file_sha256: str,
        dataset_manifest_sha256: str,
        model_key: str,
        experiment_metadata: Mapping[str, Any] | None = None,
        recovery_databases: Mapping[str, str | Path] | None = None,
    ) -> dict[str, Any]:
        rank, world = self._rank_world()
        incomplete, complete = self._paths(step)
        if rank == 0:
            self.root.mkdir(parents=True, exist_ok=True)
            if incomplete.exists() or complete.exists():
                raise FileExistsError(f"refusing to overwrite checkpoint step {step}")
            incomplete.mkdir()
        dist.barrier()
        rank_root = incomplete / f"rank-{rank:05d}"
        rank_root.mkdir()
        (rank_root / "dcp").mkdir()
        options = StateDictOptions(full_state_dict=False, cpu_offload=False)
        if self.model_only:
            state = {"model": get_model_state_dict(model, options=options)}
        else:
            model_state, optimizer_state = get_state_dict(model, optimizer, options=options)
            state = {"model": model_state, "optimizer": optimizer_state}
        writer = _model_owned_writer(
            rank_root / "dcp", None if self.compressed_payload_bytes is None
            else self.compressed_payload_bytes // world,
        )
        dcp.save(
            state,
            storage_writer=writer,
            no_dist=True,
        )
        if self.verified_rolling:
            payloads = {
                file.name: _sha256(file)
                for file in sorted((rank_root / "dcp").glob("*.distcp"))
                if file.is_file() and file.stat().st_size > 0
            }
            if not payloads:
                raise ValueError("verified rolling checkpoint has no DCP payloads")
            _write_json_fsync(rank_root / "payload_sha256.json", payloads)
        sidecar = {
            "schema_version": self.SCHEMA_VERSION,
            "rank": rank,
            "world_size": world,
            "model_key": model_key,
            "step": step,
            "config_fingerprint": config_fingerprint,
            "config_file_sha256": config_file_sha256,
            "dataset_manifest_sha256": dataset_manifest_sha256,
            "experiment_metadata": dict(experiment_metadata or {}),
            "rng": capture_rng_state(),
            "scheduler_state": scheduler.state_dict(),
            "runtime_state": dict(runtime_state),
        }
        _write_json_fsync(rank_root / "sidecar.json", sidecar)
        dist.barrier()
        if rank == 0:
            recovery_databases = dict(recovery_databases or {})
            self._validate_recovery_names(recovery_databases)
            recovery_root = incomplete / "recovery"
            for name, source in recovery_databases.items():
                self._snapshot_sqlite(Path(source), recovery_root / name)
            rank_roots = [incomplete / f"rank-{value:05d}" for value in range(world)]
            missing = [
                str(path)
                for path in rank_roots
                if not (path / "dcp" / ".metadata").is_file()
                or not (path / "sidecar.json").is_file()
            ]
            if missing:
                raise RuntimeError(f"model-owned checkpoint ranks incomplete: {missing}")
            files = [path for path in incomplete.rglob("*") if path.is_file()]
            manifest = {
                "schema_version": self.SCHEMA_VERSION,
                "status": "COMPLETE",
                **({"checkpoint_kind": "MODEL_ONLY"} if self.model_only else {}),
                "step": step,
                "world_size": world,
                "config_fingerprint": config_fingerprint,
                "config_file_sha256": config_file_sha256,
                "dataset_manifest_sha256": dataset_manifest_sha256,
                "experiment_metadata": dict(experiment_metadata or {}),
                "rank_sidecar_sha256": {
                    path.name: _sha256(path / "sidecar.json") for path in rank_roots
                },
                "rank_dcp_metadata_sha256": {
                    path.name: _sha256(path / "dcp" / ".metadata") for path in rank_roots
                },
                "recovery_database_sha256": {
                    name: _sha256(recovery_root / name) for name in sorted(recovery_databases)
                },
                "recovery_database_bytes": {
                    name: (recovery_root / name).stat().st_size
                    for name in sorted(recovery_databases)
                },
                "file_count_before_manifest": len(files),
                "bytes_before_manifest": sum(path.stat().st_size for path in files),
            }
            if self.verified_rolling:
                manifest["rank_payload_manifest_sha256"] = {
                    path.name: _sha256(path / "payload_sha256.json") for path in rank_roots
                }
            _write_json_fsync(incomplete / "manifest.json", manifest)
            _write_json_fsync(
                incomplete / "COMPLETE",
                {"manifest_sha256": _sha256(incomplete / "manifest.json")},
            )
            os.replace(incomplete, complete)
            if os.name != 'nt':  # Directory fsync is POSIX-only.
                directory_fd = os.open(self.root, os.O_RDONLY)
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
        dist.barrier()
        return json.loads((complete / "manifest.json").read_text(encoding="utf-8"))

    def _validate(
        self,
        path: Path,
        *,
        config_fingerprint: str,
        config_file_sha256: str,
        dataset_manifest_sha256: str,
        expected_world_size: int | None = None,
    ) -> dict[str, Any]:
        if expected_world_size is None:
            _rank, world = self._rank_world()
        else:
            world = int(expected_world_size)
            if world <= 0:
                raise ValueError("expected checkpoint world size must be positive")
        manifest_path = path / "manifest.json"
        marker_path = path / "COMPLETE"
        if not manifest_path.is_file() or not marker_path.is_file():
            raise ValueError("model-owned checkpoint lacks its atomic COMPLETE marker")
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
        if marker.get("manifest_sha256") != _sha256(manifest_path):
            raise ValueError("model-owned checkpoint manifest checksum mismatch")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected = {
            "status": "COMPLETE",
            "world_size": world,
            "config_fingerprint": config_fingerprint,
            "config_file_sha256": config_file_sha256,
            "dataset_manifest_sha256": dataset_manifest_sha256,
        }
        mismatch = {
            key: {"expected": value, "observed": manifest.get(key)}
            for key, value in expected.items()
            if manifest.get(key) != value
        }
        if mismatch:
            raise ValueError(f"model-owned checkpoint provenance mismatch: {mismatch}")
        for rank_name, digest in manifest["rank_sidecar_sha256"].items():
            sidecar = path / rank_name / "sidecar.json"
            if not sidecar.is_file() or _sha256(sidecar) != digest:
                raise ValueError(f"checkpoint sidecar is missing or corrupt: {rank_name}")
        for rank_name, digest in manifest["rank_dcp_metadata_sha256"].items():
            metadata = path / rank_name / "dcp" / ".metadata"
            if not metadata.is_file() or _sha256(metadata) != digest:
                raise ValueError(f"checkpoint DCP metadata is missing or corrupt: {rank_name}")
        recovery = manifest.get("recovery_database_sha256", {})
        if not isinstance(recovery, dict):
            raise ValueError("checkpoint recovery-database manifest is invalid")
        for name, digest in recovery.items():
            self._validate_recovery_names({name: name})
            database = path / "recovery" / name
            if not database.is_file() or _sha256(database) != digest:
                raise ValueError(f"checkpoint recovery database is missing or corrupt: {name}")
        return manifest

    def verify_and_rotate(self, replacement, *, predecessor=None, allowed_job_root=None):
        """Keep the last recovery checkpoint until the replacement has verified disk payloads."""
        if not self.verified_rolling:
            raise RuntimeError("verified rotation requires an explicit opt-in")
        replacement = Path(replacement)
        rank, world = self._rank_world()
        if replacement.parent.resolve() != self.root.resolve():
            raise ValueError("replacement is outside the current checkpoint directory")
        if (latest := self.complete_checkpoints()) and latest[-1] != replacement:
            raise ValueError("verified rolling replacement must be the newest complete checkpoint")
        manifest = json.loads((replacement / "manifest.json").read_bytes())
        rank_name = f"rank-{rank:05d}"
        rank_path = replacement / rank_name
        hashes_path = rank_path / "payload_sha256.json"
        if _sha256(hashes_path) != manifest["rank_payload_manifest_sha256"][rank_name]:
            raise ValueError("checkpoint payload inventory checksum mismatch")
        expected = json.loads(hashes_path.read_bytes())
        if not expected or expected != {
            file.name: _sha256(file) for file in sorted((rank_path / "dcp").glob("*.distcp"))
        }:
            raise ValueError("checkpoint DCP payload is missing or corrupt")
        if rank == 0:
            self._validate(
                replacement,
                expected_world_size=world,
                config_fingerprint=manifest["config_fingerprint"],
                config_file_sha256=manifest["config_file_sha256"],
                dataset_manifest_sha256=manifest["dataset_manifest_sha256"],
            )
            if set(manifest["recovery_database_sha256"]) != {
                "exposure_ledger.sqlite",
                "stream_dedup.sqlite",
                "stream_dedup_related.sqlite",
            }:
                raise ValueError("verified rolling checkpoint lacks a recovery database")
        dist.barrier()
        removed = self.prune_after_verified_replacement()
        if rank == 0 and predecessor is not None:
            source, digest = predecessor
            source = Path(source)
            if source.exists():
                source = source.resolve(strict=True)
                root = Path(allowed_job_root).resolve(strict=True)
                if (
                    source.parent.name != "checkpoints"
                    or not source.name.startswith("step-")
                    or not source.parent.parent.name.startswith("job_")
                    or source.parent.parent.parent != root
                    or source == replacement.resolve()
                    or _sha256(source / "manifest.json") != digest
                    or json.loads((source / "COMPLETE").read_bytes())["manifest_sha256"] != digest
                    or int(source.name.removeprefix("step-")) >= manifest["step"]
                ):
                    raise ValueError("invalid immutable predecessor cleanup boundary")
                shutil.rmtree(source)
                removed.append(source)
        dist.barrier()
        return removed

    def restore_recovery_databases(
        self,
        *,
        path: str | Path,
        destination_root: str | Path,
        config_fingerprint: str,
        config_file_sha256: str,
        dataset_manifest_sha256: str,
        expected_world_size: int,
        include_related_domain: bool = False,
    ) -> dict[str, Any]:
        """Atomically materialize exact ledger/stream state for an external resume.

        Existing destinations are never overwritten.  This keeps the source checkpoint
        immutable and prevents an accidental mixture of two recovery histories.
        """

        checkpoint = Path(path)
        manifest = self._validate(
            checkpoint,
            config_fingerprint=config_fingerprint,
            config_file_sha256=config_file_sha256,
            dataset_manifest_sha256=dataset_manifest_sha256,
            expected_world_size=expected_world_size,
        )
        if manifest.get("checkpoint_kind") == "MODEL_ONLY":
            raise ValueError("Evaluation-only checkpoint cannot resume training")
        recovery = manifest.get("recovery_database_sha256", {})
        required = {"exposure_ledger.sqlite", "stream_dedup.sqlite"}
        if include_related_domain:
            required.add("stream_dedup_related.sqlite")
        if set(recovery) != required:
            raise ValueError(
                "external exact resume requires the complete immutable recovery database set"
            )
        destination_root = Path(destination_root)
        destination_root.mkdir(parents=True, exist_ok=True)
        for name in sorted(required):
            destination = destination_root / name
            if destination.exists():
                raise FileExistsError(
                    f"refusing to overwrite existing resume database: {destination}"
                )
            temporary = destination_root / f".{name}.restore-incomplete"
            if temporary.exists():
                raise FileExistsError(f"stale incomplete resume database: {temporary}")
            self._copy_sqlite_exact(checkpoint / "recovery" / name, temporary)
            if _sha256(temporary) != recovery[name]:
                temporary.unlink()
                raise ValueError(f"restored recovery database checksum mismatch: {name}")
            os.replace(temporary, destination)
        if os.name != 'nt':  # Directory fsync is POSIX-only.
            directory_fd = os.open(destination_root, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        return manifest

    def load(
        self,
        *,
        path: str | Path,
        model: nn.Module,
        optimizer: Any,
        scheduler: Any,
        config_fingerprint: str,
        config_file_sha256: str,
        dataset_manifest_sha256: str,
        expected_model_key: str,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        checkpoint = Path(path)
        rank, _world = self._rank_world()
        manifest = self._validate(
            checkpoint,
            config_fingerprint=config_fingerprint,
            config_file_sha256=config_file_sha256,
            dataset_manifest_sha256=dataset_manifest_sha256,
        )
        if manifest.get("checkpoint_kind") == "MODEL_ONLY":
            raise ValueError("Evaluation-only checkpoint cannot resume training")
        rank_root = checkpoint / f"rank-{rank:05d}"
        sidecar = json.loads((rank_root / "sidecar.json").read_text(encoding="utf-8"))
        if sidecar.get("model_key") != expected_model_key:
            raise ValueError("checkpoint rank/model ownership changed")
        options = StateDictOptions(full_state_dict=False, cpu_offload=False)
        model_state, optimizer_state = get_state_dict(model, optimizer, options=options)
        state = {"model": model_state, "optimizer": optimizer_state}
        dcp.load(state, checkpoint_id=rank_root / "dcp", no_dist=True)
        set_state_dict(
            model,
            optimizer,
            model_state_dict=state["model"],
            optim_state_dict=state["optimizer"],
            options=options,
        )
        scheduler.load_state_dict(sidecar["scheduler_state"])
        restore_rng_state(sidecar["rng"])
        dist.barrier()
        return sidecar["runtime_state"], manifest

    def load_model_only(
        self,
        *,
        path: str | Path,
        model: nn.Module,
        config_fingerprint: str,
        config_file_sha256: str,
        dataset_manifest_sha256: str,
        expected_model_key: str,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Restore frozen ASPD parameters without allocating Adam or scheduler state.

        This is the read-only diagnostic path.  It intentionally does not restore RNG,
        optimizer, scheduler, or stream state and therefore cannot be used to resume
        training.
        """

        checkpoint = Path(path)
        rank, _world = self._rank_world()
        manifest = self._validate(
            checkpoint,
            config_fingerprint=config_fingerprint,
            config_file_sha256=config_file_sha256,
            dataset_manifest_sha256=dataset_manifest_sha256,
        )
        rank_root = checkpoint / f"rank-{rank:05d}"
        sidecar = json.loads((rank_root / "sidecar.json").read_text(encoding="utf-8"))
        if sidecar.get("model_key") != expected_model_key:
            raise ValueError("checkpoint rank/model ownership changed")
        if int(sidecar.get("step", -1)) != int(manifest["step"]):
            raise ValueError("checkpoint sidecar/global step mismatch")
        options = StateDictOptions(full_state_dict=False, cpu_offload=False)
        state = {"model": get_model_state_dict(model, options=options)}
        dcp.load(state, checkpoint_id=rank_root / "dcp", no_dist=True)
        set_model_state_dict(model, state["model"], options=options)
        dist.barrier()
        return dict(sidecar["runtime_state"]), manifest

    def load_model_only_owner(
        self,
        *,
        path: str | Path,
        model: nn.Module,
        config_fingerprint: str,
        config_file_sha256: str,
        dataset_manifest_sha256: str,
        checkpoint_rank: int,
        expected_checkpoint_world_size: int,
        expected_model_key: str,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Load one historical owner shard under a different evaluation world size.

        This read-only path supports colocating multiple model owners for diagnostic
        inference. It preserves the checkpoint's original three-rank provenance and
        never loads optimizer, scheduler, RNG, or stream state.
        """

        checkpoint = Path(path)
        if not 0 <= checkpoint_rank < expected_checkpoint_world_size:
            raise ValueError("checkpoint owner rank is out of range")
        manifest = self._validate(
            checkpoint,
            config_fingerprint=config_fingerprint,
            config_file_sha256=config_file_sha256,
            dataset_manifest_sha256=dataset_manifest_sha256,
            expected_world_size=expected_checkpoint_world_size,
        )
        rank_root = checkpoint / f"rank-{checkpoint_rank:05d}"
        sidecar = json.loads((rank_root / "sidecar.json").read_text(encoding="utf-8"))
        if int(sidecar.get("rank", -1)) != checkpoint_rank:
            raise ValueError("checkpoint sidecar owner rank changed")
        if sidecar.get("model_key") != expected_model_key:
            raise ValueError("checkpoint rank/model ownership changed")
        if int(sidecar.get("step", -1)) != int(manifest["step"]):
            raise ValueError("checkpoint sidecar/global step mismatch")
        options = StateDictOptions(full_state_dict=False, cpu_offload=False)
        state = {"model": get_model_state_dict(model, options=options)}
        dcp.load(state, checkpoint_id=rank_root / "dcp", no_dist=True)
        set_model_state_dict(model, state["model"], options=options)
        return dict(sidecar["runtime_state"]), manifest

    def complete_checkpoints(self) -> list[Path]:
        if not self.root.is_dir():
            return []
        return sorted(
            path
            for path in self.root.glob("step-*")
            if path.is_dir() and (path / "COMPLETE").is_file()
        )

    def prune_before_atomic_replacement(self) -> list[Path]:
        """Bound peak storage while preserving one exact recovery checkpoint.

        A replacement checkpoint is first written to an incomplete directory and
        becomes visible only after its atomic rename.  Keeping ``keep_complete``
        old checkpoints during that write temporarily requires space for one extra
        full checkpoint.  Remove only the oldest complete checkpoints so that the
        latest complete recovery point remains available throughout the write.
        """

        rank, _world = self._rank_world()
        removed: list[Path] = []
        if rank == 0:
            complete = self.complete_checkpoints()
            retain_before_write = max(1, self.keep_complete - 1)
            for path in complete[:-retain_before_write]:
                if path.name not in self.protected_checkpoints:
                    shutil.rmtree(path)
                    removed.append(path)
        dist.barrier()
        return removed

    def prune_after_verified_replacement(self) -> list[Path]:
        rank, _world = self._rank_world()
        removed: list[Path] = []
        if rank == 0:
            for path in self.complete_checkpoints()[: -self.keep_complete]:
                if path.name not in self.protected_checkpoints:
                    shutil.rmtree(path)
                    removed.append(path)
        dist.barrier()
        return removed
