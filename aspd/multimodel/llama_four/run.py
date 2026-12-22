"""Stage runner with immutable config, verified checkpoint resume and metric logs."""

import fcntl
import json
import resource
import subprocess
import time
from contextlib import contextmanager
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path
from uuid import uuid4

import torch
import torch.distributed as dist

from aspd.multimodel.v3.llama_four import ORDER

from .data import Corpus
from .journal import EventJournal, create_attempt, provenance, recover_tail
from .native import load_native, snapshot_paths, source_layouts, verify_adapter, verify_snapshot
from .recovery import Recovery
from .resources import resource_estimate
from .review import PRODUCTION, review_contract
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
    if config.protocol in (PRODUCTION, "experiment_f_full_capacity_qualification") and any(
        "B200" not in torch.cuda.get_device_name(i) for i in range(4)
    ):
        raise RuntimeError("Experiment F requires four NVIDIA B200 GPUs on one host")
    torch.cuda.set_device(local_rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return torch.device("cuda", local_rank), "nccl"


def phase_timer(device, enabled, journal=None, *, stage=None, update=None):
    @contextmanager
    def measure(name):
        if not enabled:
            yield
            return
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        started = time.monotonic()
        yield
        torch.cuda.synchronize(device)
        journal.emit(
            {
                "event": "measured_phase",
                "phase": name,
                "stage": stage,
                "update": update,
                "seconds": time.monotonic() - started,
                "cuda_allocated_peak_bytes": torch.cuda.max_memory_allocated(device),
                "cuda_reserved_peak_bytes": torch.cuda.max_memory_reserved(device),
                "process_max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            }
        )

    return measure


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


def acquire_run_lock(root, rank):
    if rank != 0:
        return None
    root.mkdir(parents=True, exist_ok=True)
    stream = (root / ".writer.lock").open("a")
    try:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        stream.close()
        raise RuntimeError("Run directory already has an active writer") from None
    return stream


def read_run_manifest(root, identity, science, config, source_id, sources):
    existing = root / "run.json"
    if existing.exists():
        manifest = json.loads(existing.read_text())
        if manifest["identity"] != identity or not manifest.get("run_id"):
            raise ValueError("Run directory belongs to different inputs or a legacy journal")
        return manifest
    manifest = {
        "run_id": uuid4().hex,
        "identity": identity,
        "settings": science,
        "layers": config.layers,
        "model_manifest_sha256": source_id,
        "models": {
            key: {field: sources[key][field] for field in ("repo", "revision")} for key in ORDER
        },
        "model_order": ORDER,
        "provenance": provenance(),
    }
    atomic_json(existing, manifest)
    return manifest


def validate_restored_state(state, expected_stage, config, run_id):
    limit = config.warmup_updates if expected_stage == "A" else config.sparse_updates
    initial = 0 if expected_stage == "A" else config.warmup_updates
    if (
        state["stage"] != expected_stage
        or state["run_id"] != run_id
        or not 0 <= state["stage_update"] <= limit
        or state["update"] != initial + state["stage_update"]
        or state["cursor"]["exposures"] != state["update"] * config.batch
    ):
        raise ValueError("Checkpoint stage, update counters or data cursor do not match the run")


def heldout(owner, corpus, calibration, stage, journal, step, *, replay_limit=0):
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
            if replay_limit:
                from .replay import measure

                metrics["native_replay"] = measure(owner, models, capture, replay_limit)
            results.append(
                {"ordered_anchor_sha256": ordered_ids, "anchor_count": owner.spec.pool, **metrics}
            )
    journal.emit({"event": "validation", "stage": stage, "update": step, "pools": results})
    return results


def run(config, args):
    root = Path(args.output).resolve()
    device, backend = device_for_run(config)
    dist.init_process_group(backend, timeout=timedelta(minutes=15))
    lock = None
    try:
        if dist.get_world_size() != len(ORDER):
            raise ValueError("Exactly four model owners required")
        rank = dist.get_rank()
        lock = collective_guard(lambda: acquire_run_lock(root, rank))
        layouts, paths = admit(config, args, rank)
        sources, _ = source_layouts(config)
        corpus = collective_guard(lambda: Corpus(args.corpus, config, verify=rank == 0))
        if config.protocol == PRODUCTION and args.command in ("train", "calibrate"):
            authorization = collective_guard(
                lambda: (
                    review_contract(args.review_contract, config, args.config, corpus.identity)
                    if rank == 0
                    else None
                )
            )
        else:
            authorization = None
        source_id = digest(config.source_manifest)
        science = asdict(config)
        del science[
            "source_manifest"
        ]  # Portable path spelling must not affect scientific identity.
        if not science["milestones"]:
            del science["milestones"]
        if science["protocol"] is None:
            del science["protocol"]
        identity = {
            "config_fingerprint": fingerprint({"settings": science, "model_manifest": source_id}),
            "config_file_sha256": digest(args.config),
            "dataset_manifest_sha256": corpus.identity,
        }
        values = [
            collective_guard(
                lambda: (
                    read_run_manifest(root, identity, science, config, source_id, sources)
                    if rank == 0
                    else None
                )
            )
        ]
        dist.broadcast_object_list(values, src=0)
        run_id = values[0]["run_id"]
        stage_a = Recovery(root, identity, stage="A")
        stage_b = Recovery(root, identity, stage="B")
        if args.command == "evaluate":
            explicit = Path(args.checkpoint) if args.checkpoint else None
            if explicit is not None:
                stage_b.verify(explicit)
            a_path, b_path = None, explicit or stage_b.latest()
            if b_path is None:
                raise ValueError("Held-out evaluation requires a verified Stage B checkpoint")
        else:
            a_path = stage_a.latest()
            b_path = None if args.command == "calibrate" else stage_b.latest()
        if config.protocol == PRODUCTION and args.command == "train" and not args.stage_a_only:
            if a_path is None or not (root / "calibration.json").is_file():
                raise ValueError(
                    "Experiment F requires completed Stage A and separate reviewed Delta calibration"
                )
        source = collective_guard(lambda: Recovery.receipt(b_path or a_path))
        if source is not None and source.get("run_id") != run_id:
            raise ValueError("Checkpoint belongs to a different event journal")
        collective_guard(lambda: recover_tail(root, rank))

        def start_journal():
            attempt = [
                collective_guard(
                    lambda: (
                        create_attempt(root, run_id, args.command, source) if rank == 0 else None
                    )
                )
            ]
            dist.broadcast_object_list(attempt, src=0)
            return EventJournal(root, rank, attempt[0]), attempt[0]["attempt_id"]

        storage = storage_receipt = None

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
            return policy, policy.check(growth)

        if args.command == "train":
            admitted = collective_guard(admit_storage)
            if admitted is not None:
                storage, storage_receipt = admitted
            stage_a.storage = stage_b.storage = storage

        native, reference = collective_guard(
            lambda: load_native(config, layouts[ORDER[rank]], paths, device)
        )
        owner = Owner(config, layouts[ORDER[rank]], native, reference, device, enable_sparse=False)
        if args.command == "evaluate":
            owner.enable_sparse()
            owner.freeze_bus()
            state = stage_b.load_for_evaluation(b_path, owner)
            validate_restored_state(state, "B", config, run_id)
            corpus.capacity("validation", config.validation_pools * config.pool)
            journal, _ = start_journal()
            heldout(
                owner,
                corpus,
                state["calibration"],
                "B",
                journal,
                state["update"],
                replay_limit=args.replay_anchors_per_pool,
            )
            corpus.close()
            return
        if args.command == "train":
            steps = config.warmup_updates + (0 if args.stage_a_only else config.sparse_updates)
            corpus.capacity("train", steps * config.batch)
        corpus.capacity("calibration", config.calibration_pools * config.pool)
        corpus.capacity("validation", config.validation_pools * config.pool)
        calibration = None
        profile = getattr(args, "profile_phases", False) and device.type == "cuda"
        journal, attempt_id = start_journal()
        load_timer = phase_timer(device, profile, journal)
        if b_path is not None and args.command != "calibrate":
            stage = "B"
            optimizer, scheduler = optimizer_and_scheduler(owner, stage)
            with load_timer("stage_b_verify_and_load"):
                state = stage_b.load(b_path, owner, optimizer, scheduler)
            validate_restored_state(state, stage, config, run_id)
            calibration = state["calibration"]
        else:
            stage = "A"
            optimizer, scheduler = optimizer_and_scheduler(owner, stage)
            if a_path is not None:
                with load_timer("stage_a_verify_and_load"):
                    state = stage_a.load(a_path, owner, optimizer, scheduler)
                validate_restored_state(state, stage, config, run_id)
            else:
                if args.command == "calibrate":
                    raise ValueError("Calibrate needs the completed Stage A checkpoint")
                owner.fit(captures(owner, corpus, "calibration", config.calibration_pools))
                state = {"stage": stage, "update": 0, "stage_update": 0, "cursor": None}
        if authorization is not None:
            journal.emit({"event": "researcher_review", "review_contract_sha256": authorization})
        if storage_receipt is not None:
            journal.emit({"event": "storage_admission", **storage_receipt})
        state.update(run_id=run_id, attempt_id=attempt_id)
        reader = corpus.reader("train", state["cursor"])
        updates_left = args.max_updates
        sparse_stop = getattr(args, "stop_at_sparse_update", None) or config.sparse_updates
        deadline = getattr(args, "deadline_epoch", None)
        reserve = getattr(args, "checkpoint_reserve_seconds", 1800)
        if stage == "B" and state["stage_update"] > sparse_stop:
            raise ValueError("Requested Stage B ceiling precedes the current verified checkpoint")
        interrupted = False
        while True:
            goal = config.warmup_updates if stage == "A" else config.sparse_updates
            if stage == "B" and state["stage_update"] == sparse_stop:
                break
            if deadline is not None:
                remaining = torch.tensor(deadline - time.time(), dtype=torch.float64, device=device)
                dist.all_reduce(remaining, op=dist.ReduceOp.MIN)
                if float(remaining) <= reserve:
                    recovery, previous = (stage_a, a_path) if stage == "A" else (stage_b, b_path)
                    if state["update"] > 0 and (
                        previous is None or recovery.receipt(previous)["update"] != state["update"]
                    ):
                        path, _ = recovery.save(owner, optimizer, scheduler, state)
                        journal.emit(
                            {"event": "verified_checkpoint", **recovery.receipt(path)}, sync=True
                        )
                    journal.emit(
                        {"event": "walltime_stop", "stage": stage, "update": state["update"]},
                        sync=True,
                    )
                    interrupted = True
                    break
            if state["stage_update"] == goal:
                if stage == "B":
                    break
                if args.command != "calibrate" and (
                    (updates_left == 0 and args.max_updates != 0) or args.stage_a_only
                ):
                    break
                del optimizer, scheduler
                owner.freeze_bus()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                owner.enable_sparse()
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
                    with phase_timer(device, profile, journal, stage=stage, update=state["update"])(
                        "delta_calibration"
                    ):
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
                transition = phase_timer(
                    device, profile, journal, stage=stage, update=state["update"]
                )
                with transition("stage_b_adam_initialization"):
                    optimizer, scheduler = optimizer_and_scheduler(owner, stage)
                state = {**state, "stage": "B", "stage_update": 0, "calibration": calibration}
                with transition("stage_b_zero_checkpoint"):
                    b_path, _ = stage_b.save(owner, optimizer, scheduler, state)
                journal.emit({"event": "verified_checkpoint", **stage_b.receipt(b_path)}, sync=True)
                continue  # Stage B has a different ceiling and cadence from Stage A.
            if args.command == "calibrate":
                raise ValueError("Stage A checkpoint has not reached its configured update ceiling")
            if updates_left == 0 or (stage == "B" and args.stage_a_only):
                break
            begin = time.monotonic()
            optimizer.zero_grad(set_to_none=True)
            update = state["update"] + 1
            state = {**state, "update": update, "stage_update": state["stage_update"] + 1}
            milestone = stage == "B" and state["stage_update"] in config.milestones
            bounded_stop = (
                stage == "B" and state["stage_update"] == sparse_stop and sparse_stop != goal
            )
            detail = state["stage_update"] % 64 == 1 or state["stage_update"] == goal
            measure = phase_timer(device, profile and detail, journal, stage=stage, update=update)
            pools = []
            for pool_index in range(config.pools_per_update):
                model_rows, ordered_ids = reader.pool(config.pool)
                with measure("native_capture"):
                    capture = owner.capture(model_rows)
                scale = 1 / config.pools_per_update
                phase = (
                    "reconstruction_and_factor_probe"
                    if stage == "B" and detail and pool_index == 0
                    else "reconstruction"
                )
                with measure(phase):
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
                pools.append(
                    {"ordered_anchor_sha256": ordered_ids, "anchor_count": config.pool, **output}
                )
            with measure("shared_gradient_sync_and_adam_update"):
                norm = owner.finish_update(optimizer, stage)
            scheduler.step()
            if updates_left is not None:
                updates_left -= 1
            state["cursor"] = reader.state()
            if state["cursor"]["exposures"] != update * config.batch:
                raise ValueError("Unique accepted-anchor counter does not match completed updates")
            duration = time.monotonic() - begin
            journal.emit(
                {
                    "event": "update",
                    "stage": stage,
                    "update": update,
                    "stage_update": state["stage_update"],
                    "exposures": reader.exposures,
                    "owner_gradient_norm": norm,
                    "anchors_per_second": config.batch / duration,
                    "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(device)
                    if device.type == "cuda"
                    else None,
                    "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device)
                    if device.type == "cuda"
                    else None,
                    "pools": pools,
                },
            )
            if (
                state["stage_update"] == goal
                or milestone
                or bounded_stop
                or (stage == "B" and state["stage_update"] % config.validation_every == 0)
            ):
                heldout(owner, corpus, calibration, stage, journal, update)
            if (
                update % config.checkpoint_every == 0
                or state["stage_update"] == goal
                or updates_left == 0
                or milestone
                or bounded_stop
                or (stage == "B" and state["stage_update"] == 1)
            ):
                recovery = stage_a if stage == "A" else stage_b
                with phase_timer(device, profile, journal, stage=stage, update=update)(
                    "checkpoint_write_and_verify"
                ):
                    path, manifest = recovery.save(owner, optimizer, scheduler, state)
                journal.emit(
                    {
                        "event": "verified_checkpoint",
                        **recovery.receipt(path),
                        "bytes": manifest["bytes_before_manifest"],
                    },
                    sync=True,
                )
                if stage == "A":
                    a_path = path
                else:
                    b_path = path
        if (
            args.command == "train"
            and args.snapshot
            and not args.stage_a_only
            and stage == "B"
            and not interrupted
            and state["stage_update"] == sparse_stop
        ):
            snapshots = Recovery(root, identity, stage=stage, snapshot=True, storage=storage)
            original = stage_b.receipt(b_path)["manifest_sha256"]
            latest = snapshots.latest()
            if latest is None or snapshots.receipt(latest).get("snapshot_of") != original:
                snapshots.save(owner, optimizer, scheduler, {**state, "snapshot_of": original})
        corpus.close()
        if interrupted:
            raise SystemExit(75)
    finally:
        if lock is not None:
            lock.close()
        dist.destroy_process_group()
