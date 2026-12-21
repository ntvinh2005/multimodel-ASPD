"""Stage runner with immutable config, verified checkpoint resume and metric logs."""

import json
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.distributed as dist

from aspd.multimodel.v3.llama_four import ORDER

from .data import Corpus
from .native import load_native, snapshot_paths, source_layouts, verify_adapter, verify_snapshot
from .recovery import Recovery
from .resources import resource_estimate
from .settings import atomic_json, digest, fingerprint
from .storage import ProjectStorage, startup_growth
from .trainer import Owner


def device_for_run(config):
    if config.synthetic:
        torch.set_num_threads(1)
        return torch.device("cpu"), "gloo"
    import os

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    local_rank = int(os.environ["LOCAL_RANK"])
    if not torch.cuda.is_available() or torch.cuda.device_count() != 4:
        raise RuntimeError("Real-model training needs one host with four visible CUDA devices")
    torch.cuda.set_device(local_rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return torch.device("cuda", local_rank), "nccl"


def optimizer_and_scheduler(owner, stage):
    optimizer = owner.optimizer(stage)
    # PyTorch DCP otherwise primes empty Adam state with an artificial optimizer step.
    for group in optimizer.param_groups:
        for parameter in group["params"]:
            optimizer.state[parameter] = {
                "step": torch.zeros((), dtype=torch.float32, device="cpu"),
                "exp_avg": torch.zeros_like(parameter),
                "exp_avg_sq": torch.zeros_like(parameter),
            }
    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)


def captures(owner, corpus, split, count):
    reader = corpus.reader(split)
    for _ in range(count):
        model_row, _ = reader.pool(owner.spec.pool)
        yield owner.capture(model_row)


def collective_guard(operation):
    error = None
    try:
        result = operation()
    except (ValueError, OSError, RuntimeError, KeyError, subprocess.CalledProcessError) as exc:
        result, error = None, str(exc)
    errors = [None] * len(ORDER)
    dist.all_gather_object(errors, error)
    if any(errors):
        raise RuntimeError(f"Run admission failed: {errors}")
    return result


def admit(config, args, rank):
    sources, layouts = source_layouts(config)
    if config.synthetic:
        return layouts, {}
    paths = snapshot_paths(sources, args.model_root, args.hf_cache)

    def verify():
        key = ORDER[rank]
        if rank == 0:
            verify_snapshot(sources["base"], paths["base"])
        else:
            verify_snapshot(sources[key], paths[key])
            verify_adapter(paths[key])

    collective_guard(verify)
    return layouts, paths


def emit(root, rank, record):
    path = root / f"metrics-{rank}.jsonl"
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, allow_nan=False, sort_keys=True) + "\n")


def heldout(owner, corpus, calibration, stage, root, step):
    results = []
    reader = corpus.reader("validation")
    with torch.no_grad():
        for _ in range(owner.spec.validation_pools):
            models, ordered_ids = reader.pool(owner.spec.pool)
            capture = owner.capture(models)
            metrics = (
                owner.dense_pool(capture)
                if stage == "A"
                else owner.sparse_pool(capture, calibration)
            )
            results.append({"ordered_anchor_sha256": ordered_ids, **metrics})
    emit(
        root, owner.rank, {"event": "validation", "stage": stage, "update": step, "pools": results}
    )
    return results


def run(config, args):
    root = Path(args.output).resolve()
    device, backend = device_for_run(config)
    dist.init_process_group(backend)
    try:
        if dist.get_world_size() != len(ORDER):
            raise ValueError("Exactly four model owners required")
        rank = dist.get_rank()
        layouts, paths = admit(config, args, rank)
        corpus = collective_guard(lambda: Corpus(args.corpus, config, verify=rank == 0))
        source_id = digest(config.source_manifest)
        science = asdict(config)
        del science[
            "source_manifest"
        ]  # Portable path spelling must not affect scientific identity.
        identity = {
            "config_fingerprint": fingerprint({"settings": science, "model_manifest": source_id}),
            "config_file_sha256": digest(args.config),
            "dataset_manifest_sha256": corpus.identity,
        }
        if rank == 0:
            root.mkdir(parents=True, exist_ok=True)
        dist.barrier()
        stage_a = Recovery(root, identity, stage="A")
        stage_b = Recovery(root, identity, stage="B")
        a_path, b_path = stage_a.latest(), stage_b.latest()
        storage = None

        def admit_storage():
            if rank != 0:
                return None
            policy = ProjectStorage(
                args.storage_root or [root],
                root,
                ceiling=config.project_ceiling_bytes,
                reserve=config.reserve_bytes,
                lustre_project_id=args.lustre_project_id,
                synthetic=config.synthetic,
            )
            estimate = resource_estimate(config)["bytes"]
            growth = startup_growth(
                estimate, a_path, b_path, dense_only=args.stage_a_only, snapshot=args.snapshot
            )
            receipt = policy.check(growth)
            emit(root, rank, {"event": "storage_admission", **receipt})
            return policy

        if args.command == "train":
            storage = collective_guard(admit_storage)
            stage_a.storage = stage_b.storage = storage

        def record_run():
            if rank != 0:
                return
            existing = root / "run.json"
            if existing.exists() and json.loads(existing.read_text())["identity"] != identity:
                raise ValueError("Run directory belongs to a different immutable config or dataset")
            atomic_json(
                existing,
                {
                    "identity": identity,
                    "settings": science,
                    "layers": config.layers,
                    "model_manifest_sha256": source_id,
                    "model_order": ORDER,
                },
            )

        collective_guard(record_run)
        native, reference = collective_guard(
            lambda: load_native(config, layouts[ORDER[rank]], paths, device)
        )
        owner = Owner(config, layouts[ORDER[rank]], native, reference, device, enable_sparse=False)
        if args.command == "evaluate":
            path = Path(args.checkpoint) if args.checkpoint else b_path
            if path is None:
                raise ValueError("Held-out evaluation requires a verified Stage B checkpoint")
            owner.enable_sparse()
            owner.bus.requires_grad_(False).eval()
            state = stage_b.load_for_evaluation(path, owner)
            if state["stage"] != "B":
                raise ValueError("Sparse evaluation cannot use a Stage A checkpoint")
            corpus.capacity("validation", config.validation_pools * config.pool)
            heldout(owner, corpus, state["calibration"], "B", root, state["update"])
            corpus.close()
            return
        if args.command != "evaluate":
            corpus.capacity("train", (config.warmup_updates + config.sparse_updates) * config.batch)
        corpus.capacity("calibration", config.calibration_pools * config.pool)
        corpus.capacity("validation", config.validation_pools * config.pool)
        calibration = None
        if b_path is not None and args.command != "calibrate":
            stage = "B"
            optimizer, scheduler = optimizer_and_scheduler(owner, stage)
            state = stage_b.load(b_path, owner, optimizer, scheduler)
            calibration = state["calibration"]
        else:
            stage = "A"
            optimizer, scheduler = optimizer_and_scheduler(owner, stage)
            if a_path is not None:
                state = stage_a.load(a_path, owner, optimizer, scheduler)
            else:
                if args.command == "calibrate":
                    raise ValueError("Calibrate needs the completed Stage A checkpoint")
                owner.fit(captures(owner, corpus, "calibration", config.calibration_pools))
                state = {"stage": stage, "update": 0, "stage_update": 0, "cursor": None}
        reader = corpus.reader("train", state["cursor"])
        updates_left = args.max_updates
        while True:
            goal = config.warmup_updates if stage == "A" else config.sparse_updates
            if state["stage_update"] == goal:
                if stage == "B":
                    break
                if args.command != "calibrate" and (updates_left == 0 or args.stage_a_only):
                    break
                heldout(owner, corpus, None, "A", root, state["update"])
                del optimizer, scheduler
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                owner.enable_sparse()
                owner.bus.requires_grad_(False).eval()
                contract = {
                    "run": identity,
                    "stage_a_manifest_sha256": digest(a_path / "manifest.json"),
                    "calibration_pools": config.calibration_pools,
                }
                receipt = root / "calibration.json"
                if receipt.exists():
                    content = json.loads(receipt.read_text())
                    if content["contract"] != contract or content["sha256"] != fingerprint(
                        content["calibration"]
                    ):
                        raise ValueError(
                            "Calibrated coefficient is not bound to this Stage A checkpoint"
                        )
                    calibration = content["calibration"]
                else:
                    calibration = owner.calibrate(
                        captures(owner, corpus, "calibration", config.calibration_pools),
                        captures(owner, corpus, "calibration", config.calibration_pools),
                    )
                    if rank == 0:
                        atomic_json(
                            receipt,
                            {
                                "contract": contract,
                                "calibration": calibration,
                                "sha256": fingerprint(calibration),
                            },
                        )
                    dist.barrier()
                if args.command == "calibrate":
                    break
                stage = "B"
                optimizer, scheduler = optimizer_and_scheduler(owner, stage)
                state = {**state, "stage": "B", "stage_update": 0, "calibration": calibration}
                stage_b.save(owner, optimizer, scheduler, state)
            if args.command == "calibrate":
                raise ValueError("Stage A checkpoint has not reached its configured update ceiling")
            if updates_left == 0 or (stage == "B" and args.stage_a_only):
                break
            begin = time.monotonic()
            optimizer.zero_grad(set_to_none=True)
            update = state["update"] + 1
            state = {**state, "update": update, "stage_update": state["stage_update"] + 1}
            detail = state["stage_update"] % 64 == 1 or state["stage_update"] == goal
            pools = []
            for pool_index in range(config.pools_per_update):
                model_rows, ordered_ids = reader.pool(config.pool)
                capture = owner.capture(model_rows)
                scale = 1 / config.pools_per_update
                output = (
                    owner.dense_pool(capture, scale)
                    if stage == "A"
                    else owner.sparse_pool(
                        capture,
                        calibration,
                        scale,
                        details=detail,
                        gradient_probe=detail and pool_index == 0,
                    )
                )
                pools.append({"ordered_anchor_sha256": ordered_ids, **output})
            norm = owner.finish_update(optimizer, stage)
            scheduler.step()
            if updates_left is not None:
                updates_left -= 1
            state["cursor"] = reader.state()
            if state["cursor"]["exposures"] != update * config.batch:
                raise ValueError("Unique accepted-anchor counter does not match completed updates")
            duration = time.monotonic() - begin
            emit(
                root,
                rank,
                {
                    "event": "update",
                    "stage": stage,
                    "update": update,
                    "stage_update": state["stage_update"],
                    "exposures": reader.exposures,
                    "owner_gradient_norm": norm,
                    "anchors_per_second": config.batch / duration,
                    "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device)
                    if device.type == "cuda"
                    else None,
                    "pools": pools,
                },
            )
            if stage == "B" and (
                state["stage_update"] % config.validation_every == 0
                or state["stage_update"] == goal
            ):
                heldout(owner, corpus, calibration, stage, root, update)
            if (
                update % config.checkpoint_every == 0
                or state["stage_update"] == goal
                or updates_left == 0
                or (stage == "B" and state["stage_update"] == 1)
            ):
                recovery = stage_a if stage == "A" else stage_b
                path, manifest = recovery.save(owner, optimizer, scheduler, state)
                emit(
                    root,
                    rank,
                    {
                        "event": "verified_checkpoint",
                        "path": path.name,
                        "stage": stage,
                        "update": update,
                        "bytes": manifest["bytes_before_manifest"],
                    },
                )
                if stage == "A":
                    a_path = path
                elif state["stage_update"] == goal and args.snapshot:
                    Recovery(root, identity, stage=stage, snapshot=True, storage=storage).save(
                        owner, optimizer, scheduler, state
                    )
        corpus.close()
    finally:
        dist.destroy_process_group()
