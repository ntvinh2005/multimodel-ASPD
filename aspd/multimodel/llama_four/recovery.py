"""Digest-bound stage recovery with atomic verified replacement."""

import json
import subprocess
from pathlib import Path

import torch
import torch.distributed as dist

from aspd.multimodel.v3.llama_four import ORDER
from aspd.multimodel.v3.model_owned_checkpoint import ModelOwnedCheckpoint

from .settings import digest
from .storage import ProjectStorage


class Recovery:
    def __init__(self, root, identity, *, stage, snapshot=False, storage=None, model_order=ORDER):
        self.root = Path(root) / ("snapshots" if snapshot else f"stage-{stage.lower()}")
        self.identity = identity
        self.storage = storage
        self.model_order = model_order
        self.manager = ModelOwnedCheckpoint(
            self.root, keep_complete=1, verified_rolling=True, model_only=snapshot
        )

    def verify(self, path):
        rank = dist.get_rank()
        error = None
        try:
            manifest = self.manager._validate(path, **self.identity)
            self.verify_rank(path, manifest, rank)
        except (ValueError, OSError, KeyError) as exc:
            error = str(exc)
        errors = [None] * dist.get_world_size()
        dist.all_gather_object(errors, error)
        if any(errors):
            raise ValueError(f"Recovery verification failed for {path}: {errors}")
        return manifest

    @staticmethod
    def verify_rank(path, manifest, rank):
        name = f"rank-{rank:05d}"
        root = path / name
        sidecar = json.loads((root / "sidecar.json").read_text())
        metadata = manifest["experiment_metadata"]
        if "run_id" in metadata:
            state = sidecar["runtime_state"]
            if any(state.get(key) != metadata[key] for key in metadata):
                raise ValueError("Checkpoint manifest and rank lineage differ")
        inventory = root / "payload_sha256.json"
        if digest(inventory) != manifest["rank_payload_manifest_sha256"][name]:
            raise ValueError("Payload inventory mismatch")
        expected = json.loads(inventory.read_text())
        actual = {file.name: digest(file) for file in (root / "dcp").glob("*.distcp")}
        if not expected or expected != actual:
            raise ValueError("Checkpoint tensor payload mismatch")
        return sidecar

    def inspect(self, path, *, expected_receipt=None):
        """Verify every payload from one CPU process without loading checkpoint tensors."""
        path = Path(path)
        manifest = self.manager._validate(
            path, expected_world_size=len(self.model_order), **self.identity
        )
        names = {f"rank-{rank:05d}" for rank in range(len(self.model_order))}
        for field in (
            "rank_sidecar_sha256",
            "rank_dcp_metadata_sha256",
            "rank_payload_manifest_sha256",
        ):
            if set(manifest[field]) != names:
                raise ValueError(f"Incomplete checkpoint manifest field: {field}")
        sidecars = [self.verify_rank(path, manifest, rank) for rank in range(len(self.model_order))]
        receipt = self.receipt(path)
        if expected_receipt is not None and any(receipt[k] != expected_receipt[k] for k in receipt):
            raise ValueError("Checkpoint does not match the execution receipt")
        for model, sidecar in zip(self.model_order, sidecars, strict=True):
            if sidecar["model_key"] != model:
                raise ValueError("Wrong model owner in checkpoint")
        return receipt, sidecars

    def latest(self):
        candidates = self.manager.complete_checkpoints()
        for path in reversed(candidates):
            try:
                self.verify(path)
            except ValueError as error:
                if dist.get_rank() == 0:
                    print(error, flush=True)
                continue
            return path
        if candidates:
            raise ValueError("All recovery checkpoints are corrupt or incompatible")
        return None

    def check_storage(self, owner, state, snapshot):
        payload = sum(t.numel() * t.element_size() for t in owner.state_dict().values())
        if not snapshot:
            payload += 2 * sum(
                p.numel() * p.element_size() for p in owner.parameters() if p.requires_grad
            )
        staging = torch.tensor(payload + 2**20, dtype=torch.int64, device=owner.device)
        dist.all_reduce(staging)
        error = [None]
        if dist.get_rank() == 0:
            try:
                base = self.root.parent
                storage = self.storage
                if storage is None:
                    if not owner.spec.synthetic:
                        raise ValueError(
                            "Real checkpoints require explicit project storage accounting"
                        )
                    base.mkdir(parents=True, exist_ok=True)
                    storage = ProjectStorage(
                        (base,),
                        base,
                        ceiling=owner.spec.project_ceiling_bytes,
                        reserve=owner.spec.reserve_bytes,
                        synthetic=True,
                    )
                storage.check(int(staging))
            except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
                error[0] = f"Checkpoint storage check at update {state['update']}: {exc}"
        dist.broadcast_object_list(error, src=0)
        if error[0]:
            raise OSError(error[0])

    def save(self, owner, optimizer, scheduler, state):
        snapshot = self.manager.model_only
        self.check_storage(owner, state, snapshot)
        # Never overwrite an earlier complete or incomplete path, including on a same-step repair.
        serial = [state["update"]]
        if dist.get_rank() == 0:
            names = (
                int(path.name.removeprefix(".").removeprefix("step-").removesuffix(".incomplete"))
                for path in self.root.glob("*step-*")
                if path.name.removeprefix(".")
                .removeprefix("step-")
                .removesuffix(".incomplete")
                .isdigit()
            )
            serial[0] = max(serial[0], max(names, default=-1) + 1)
        dist.broadcast_object_list(serial, src=0)
        step = serial[0]
        manifest = self.manager.save(
            step=step,
            model=owner,
            optimizer=optimizer,
            scheduler=scheduler,
            runtime_state=state,
            model_key=owner.layout.key,
            experiment_metadata={
                key: state[key]
                for key in (
                    "stage",
                    "update",
                    "stage_update",
                    "run_id",
                    "attempt_id",
                    "snapshot_of",
                )
                if key in state
            },
            **self.identity,
        )
        checkpoint = self.root / f"step-{step:09d}"
        self.verify(checkpoint)
        if not snapshot:
            self.manager.prune_after_verified_replacement()
        return checkpoint, manifest

    @staticmethod
    def receipt(path):
        if path is None:
            return None
        metadata_path = path / "manifest.json"
        manifest = json.loads(metadata_path.read_text())
        return {
            **manifest["experiment_metadata"],
            "serial": manifest["step"],
            "manifest_sha256": digest(metadata_path),
            "path": str(path.resolve()),
        }

    def load(self, path, owner, optimizer, scheduler):
        self.verify(path)
        state, _ = self.manager.load(
            path=path,
            model=owner,
            optimizer=optimizer,
            scheduler=scheduler,
            expected_model_key=owner.layout.key,
            **self.identity,
        )
        return state

    def load_for_evaluation(self, path, owner):
        self.verify(path)
        state, _ = self.manager.load_model_only(
            path=path,
            model=owner,
            expected_model_key=owner.layout.key,
            **self.identity,
        )
        return state
