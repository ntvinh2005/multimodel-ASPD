"""Stage runner with immutable config, verified checkpoint resume and metric logs."""

import json
import math
import os
import time
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from uuid import uuid4

import torch
import torch.distributed as dist

from aspd.multimodel.v3.llama_four import ORDER

from .data import Corpus
from .identity import effective_weights, execution_source
from .journal import EventJournal, create_attempt, provenance, recover_tail
from .native import load_native, snapshot_paths, source_layouts, verify_adapter, verify_snapshot
from .recovery import Recovery
from .resources import resource_estimate
from .review import approved_weights, review_contract
from .settings import CPU, FULL, MAIN_PROTOCOLS, REDUCED, atomic_json, digest, fingerprint
from .storage import ProjectStorage, startup_growth
from .trainer import Owner


def device_for_run(config):
    if config.synthetic:
        torch.set_num_threads(1)
        return torch.device("cpu"), "gloo"
    if os.name == "nt":
        raise RuntimeError("Windows portability is limited to synthetic CPU verification")

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    local_rank = int(os.environ["LOCAL_RANK"])
    if not torch.cuda.is_available() or torch.cuda.device_count() != 4:
        raise RuntimeError("Real-model training needs one host with four visible CUDA devices")
    if config.protocol in (*MAIN_PROTOCOLS, FULL, REDUCED) and any(
        "B200" not in torch.cuda.get_device_name(i) for i in range(4)
    ):
        raise RuntimeError("Experiment F requires four NVIDIA B200 GPUs on one host")
    torch.cuda.set_device(local_rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return torch.device("cuda", local_rank), "nccl"


class Profiler:
    def __init__(self, device, enabled, journal):
        self.device, self.enabled, self.journal = device, enabled, journal
        self.high = dict.fromkeys(("allocated_bytes", "reserved_bytes", "host_rss_kib"), 0)
        self.active = []

    def peaks(self):
        if os.name == "nt":
            import psutil

            rss = psutil.Process().memory_info().peak_wset // 1024
        else:
            import resource

            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        result = {
            "allocated_bytes": torch.cuda.max_memory_allocated(self.device),
            "reserved_bytes": torch.cuda.max_memory_reserved(self.device),
            "host_rss_kib": rss,
        }
        for record in [self.high, *self.active]:
            for k, v in result.items():
                record[k] = max(record[k], v)
        return result

    @contextmanager
    def phase(self, name):
        if not self.enabled:
            yield
            return
        torch.cuda.synchronize(self.device)
        self.peaks()  # Preserve peaks from every gap before resetting.
        torch.cuda.reset_peak_memory_stats(self.device)
        started = time.monotonic()
        self.active.append(dict.fromkeys(self.high, 0))
        try:
            yield
        finally:
            torch.cuda.synchronize(self.device)
            self.peaks()
            phase_high = self.active.pop()
        self.journal.emit(
            {
                "event": "measured_phase",
                "phase": name,
                "seconds": time.monotonic() - started,
                **phase_high,
            }
        )

    def finish(self):
        if self.enabled:
            torch.cuda.synchronize(self.device)
            self.peaks()
            self.journal.emit({"event": "profiling_high_water", **self.high}, sync=True)


class Walltime:
    def __init__(self, args, device):
        self.deadline = getattr(args, "deadline_epoch", None)
        if self.deadline is None:
            supplied = os.environ.get("ASPD_JOB_DEADLINE_EPOCH") or os.environ.get(
                "SLURM_JOB_END_TIME"
            )
            self.deadline = float(supplied) if supplied else None
        if self.deadline is not None and not math.isfinite(self.deadline):
            raise ValueError("The allocation deadline must be a finite UTC epoch")
        self.write = getattr(args, "checkpoint_reserve_seconds", 1800)
        self.update = getattr(args, "update_budget_seconds", 120)
        self.validation = getattr(args, "validation_budget_seconds", 900)
        self.snapshot = getattr(args, "snapshot_budget_seconds", 1800)
        self.reload = getattr(args, "reload_budget_seconds", 1800)
        self.device = device

    def permits(self, seconds):
        if self.deadline is None:
            return True
        remaining = torch.tensor(
            self.deadline - time.time(), dtype=torch.float64, device=self.device
        )
        dist.all_reduce(remaining, op=dist.ReduceOp.MIN)
        return float(remaining) > seconds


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
    except Exception as exc:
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
        if os.name == "nt":
            import msvcrt

            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        stream.close()
        raise RuntimeError("Run directory already has an active writer") from None
    return stream


def read_run_manifest(root, identity, science, config, source_id, sources, code):
    existing = root / "run.json"
    if existing.exists():
        manifest = json.loads(existing.read_text())
        if (
            manifest["identity"] != identity
            or not manifest.get("run_id")
            or manifest.get("execution_sha256") != code
        ):
            raise ValueError("Run directory belongs to different inputs or a legacy journal")
        return manifest
    manifest = {
        "run_id": uuid4().hex,
        "identity": identity,
        "settings": science,
        "execution_sha256": code,
        "layers": config.layers,
        "model_manifest_sha256": source_id,
        "models": {
            key: {field: sources[key][field] for field in ("repo", "revision")} for key in ORDER
        },
        "model_order": ORDER,
        "objective_variant": config.variant,
        "provenance": provenance(),
    }
    atomic_json(existing, manifest)
    return manifest


def validate_restored_state(state, expected_stage, config, run_id):
    limit = config.warmup_updates if expected_stage == "A" else config.sparse_updates
    initial = 0 if expected_stage == "A" else config.warmup_updates
    if (
        state["stage"] != expected_stage
        or (
            config.unified
            and (state.get("objective_variant") != config.variant or "calibration" in state)
        )
        or (not config.unified and state.get("objective_variant", config.variant) != config.variant)
        or state["run_id"] != run_id
        or not 0 <= state["stage_update"] <= limit
        or state["update"] != initial + state["stage_update"]
        or state["cursor"]["exposures"] != state["update"] * config.batch
    ):
        raise ValueError("Checkpoint stage, update counters or data cursor do not match the run")


def heldout(owner, corpus, calibration, stage, journal, step, *, replay_limit=0, behavior=None):
    results = []
    reader = corpus.reader("validation")
    with torch.no_grad():
        for pool_index in range(owner.spec.validation_pools):
            models, ordered_ids = reader.pool(owner.spec.pool)
            capture = owner.capture(models)
            metrics = (
                owner.dense_pool(capture)
                if stage == "A"
                else owner.sparse_pool(
                    capture,
                    calibration,
                    gradient_probe=not owner.spec.unified,
                    evaluate_delta=owner.spec.unified,
                )
            )
            if behavior is not None and pool_index == 0:
                from .replay import measure_contrasts

                metrics["behavior_replay"] = measure_contrasts(owner, *behavior)
            if replay_limit:
                from .replay import measure

                metrics["native_replay"] = measure(owner, models, capture, replay_limit)
            results.append(
                {"ordered_anchor_sha256": ordered_ids, "anchor_count": owner.spec.pool, **metrics}
            )
    journal.emit({"event": "validation", "stage": stage, "update": step, "pools": results})
    return results


def bind_effective_source(root, values, command):
    path = root / "effective-weights.json"
    if path.exists():
        if json.loads(path.read_text()) != values:
            raise ValueError("Effective merged BF16 weights differ from the run's frozen sources")
    elif command != "train":
        raise ValueError("Missing effective native source binding for existing run")
    else:
        atomic_json(path, values)


def verify_effective_weight(owner, actual, expected):
    if actual != expected[owner]:
        raise ValueError(f"Effective BF16 weights differ from approved native evidence: {owner}")


def calibration_identity(identity, path, config):
    return {
        "run": identity,
        "stage_a_manifest_sha256": digest(path / "manifest.json"),
        "calibration_pools": config.calibration_pools,
    }


def require_main_calibration(calibration, config):
    if config.protocol in MAIN_PROTOCOLS:
        coefficient = calibration.get("coefficient")
        if (
            type(coefficient) not in (int, float)
            or not math.isfinite(coefficient)
            or coefficient <= 0
        ):
            raise ValueError(
                "Main training requires a finite, positive Delta calibration coefficient"
            )


def verify_calibration(root, identity, path, config, expected=None):
    content = json.loads((root / "calibration.json").read_text())
    if (
        content["contract"] != calibration_identity(identity, path, config)
        or content["sha256"] != fingerprint(content["calibration"])
        or (expected is not None and expected != content["calibration"])
    ):
        raise ValueError("Stale Delta calibration for the verified Stage A predecessor")
    require_main_calibration(content["calibration"], config)
    return content["calibration"]


def require_terminal_dense(root, identity, a_path, config, *, calibrate):
    predecessor = Recovery.receipt(a_path)
    if predecessor is None or (
        predecessor.get("stage"),
        predecessor.get("update"),
        predecessor.get("stage_update"),
    ) != ("A", config.warmup_updates, config.warmup_updates):
        raise ValueError("This phase requires the verified terminal Stage A checkpoint")
    if not config.unified and not calibrate:
        if not (root / "calibration.json").is_file():
            raise ValueError("Sparse training requires a separate Delta calibration receipt")
        verify_calibration(root, identity, a_path, config)


def needs_validation(config, stage, step, sparse_stop):
    if stage == "A":
        return step == config.warmup_updates
    return step == sparse_stop or step in config.milestones or step % config.validation_every == 0


def complete_milestone(
    root,
    config,
    owner,
    optimizer,
    scheduler,
    state,
    recovery_path,
    snapshots,
    retain,
    profiler,
    rank,
):
    from .metrics import aggregate

    source = Recovery.receipt(recovery_path)
    if source is None or source["update"] != state["update"]:
        raise ValueError("Milestone requires same-update complete recovery")
    step = state["stage_update"]
    target = root / "milestones" / f"sparse-{step:05d}.json"
    if target.exists():
        previous = json.loads(target.read_text())
        if previous["recovery"]["manifest_sha256"] != source["manifest_sha256"]:
            raise ValueError("Milestone receipt belongs to a discarded trajectory")
        if not retain or previous.get("snapshot") is not None:
            return
    snapshot = None
    if retain:
        latest = snapshots.latest()
        if (
            latest is None
            or snapshots.receipt(latest).get("snapshot_of") != source["manifest_sha256"]
        ):
            with profiler.phase("snapshot_export"):
                latest, _ = snapshots.save(
                    owner,
                    optimizer,
                    scheduler,
                    {
                        **state,
                        "attempt_id": source["attempt_id"],
                        "snapshot_of": source["manifest_sha256"],
                    },
                )
        snapshot = snapshots.receipt(latest)

    def persist():
        if rank:
            return
        measured = [
            row
            for row in aggregate(root)["validation"]
            if row["stage"] == "B"
            and row["update"] == source["update"]
            and row["attempt_id"] == source["attempt_id"]
        ]
        if len(measured) != 1:
            raise ValueError("No unique fixed held-out measurement for the milestone recovery")
        atomic_json(
            target,
            {
                "dense_updates": config.warmup_updates,
                "sparse_updates": step,
                "total_updates": state["update"],
                "sparse_exposures": step * config.batch,
                "total_exposures": state["update"] * config.batch,
                "recovery": source,
                "snapshot": snapshot,
                "evaluation_sha256": fingerprint(measured[0]),
                "evaluation": measured[0],
            },
        )

    dist.barrier()
    collective_guard(persist)


def run(config, args):
    if config.unified and args.command == "calibrate":
        raise ValueError(
            "Parameter Delta calibration is available only for the historical partitioned baseline"
        )
    config.validate()
    config.require(CPU, *MAIN_PROTOCOLS, FULL, REDUCED)
    if (
        config.protocol in MAIN_PROTOCOLS
        and args.command in ("train", "calibrate")
        and not args.review_contract
    ):
        raise ValueError(
            "Experiment F requires the independently reviewed or user-authorized execution contract"
        )
    if not config.synthetic and args.command == "evaluate" and not args.checkpoint:
        raise ValueError("Experiment F evaluation requires an explicit checkpoint or snapshot")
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
        if config.protocol in MAIN_PROTOCOLS and args.command in ("train", "calibrate"):
            authorization = collective_guard(
                lambda: (
                    review_contract(
                        args.review_contract,
                        config,
                        args.config,
                        corpus.identity,
                        roots=args.storage_root,
                        project=args.lustre_project_id,
                    )
                    if rank == 0
                    else None
                )
            )
        else:
            authorization = None
        source_id = digest(config.source_manifest)
        science = config.resolved()
        code = None if config.synthetic else collective_guard(execution_source)
        identity = {
            "config_fingerprint": fingerprint({"settings": science, "model_manifest": source_id}),
            "config_file_sha256": digest(args.config),
            "dataset_manifest_sha256": corpus.identity,
        }
        values = [
            collective_guard(
                lambda: (
                    read_run_manifest(root, identity, science, config, source_id, sources, code)
                    if rank == 0
                    else None
                )
            )
        ]
        dist.broadcast_object_list(values, src=0)
        run_id = values[0]["run_id"]
        wall = Walltime(args, device)
        if not wall.permits(wall.reload):
            raise SystemExit(75)
        stage_a = Recovery(root, identity, stage="A")
        stage_b = Recovery(root, identity, stage="B")
        if args.command == "evaluate":
            explicit = Path(args.checkpoint) if args.checkpoint else None
            if explicit is not None:
                explicit = explicit.resolve()
                if explicit.parent not in (root / "stage-b", root / "snapshots"):
                    raise ValueError("Evaluation checkpoint is outside the requested run")
                stage_b.verify(explicit)
            a_path, b_path = None, explicit or stage_b.latest()
            if b_path is None:
                raise ValueError("Held-out evaluation requires a verified Stage B checkpoint")
        else:
            a_path = stage_a.latest()
            if config.protocol in MAIN_PROTOCOLS and (
                args.command == "calibrate" or not args.stage_a_only
            ):
                collective_guard(
                    lambda: require_terminal_dense(
                        root, identity, a_path, config, calibrate=args.command == "calibrate"
                    )
                )
            b_path = None if args.command == "calibrate" else stage_b.latest()
            if config.protocol in MAIN_PROTOCOLS and args.stage_a_only and b_path is not None:
                raise ValueError("Stage A-only execution cannot continue a Stage B checkpoint")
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
            verified_snapshots = []
            snapshot_recovery = Recovery(root, identity, stage="B", snapshot=True)
            for existing in snapshot_recovery.manager.complete_checkpoints():
                # Rank zero checks the marker/manifest and sidecars. Allocated blocks are
                # only subtracted for completed snapshots in this run's identity.
                manifest = snapshot_recovery.manager._validate(
                    existing, expected_world_size=len(ORDER), **identity
                )
                if manifest["experiment_metadata"]["run_id"] != run_id:
                    raise ValueError("Snapshot belongs to a different run")
                verified_snapshots.append(existing)
            growth = startup_growth(
                estimate,
                a_path,
                b_path,
                dense_only=args.stage_a_only,
                snapshot=args.snapshot,
                retained_snapshots=len(config.retained_snapshots),
                verified_snapshots=verified_snapshots,
            )
            return policy, policy.check(growth)

        if args.command == "train":
            admitted = collective_guard(admit_storage)
            if admitted is not None:
                storage, storage_receipt = admitted
            stage_a.storage = stage_b.storage = storage

        journal, attempt_id = start_journal()
        profile = device.type == "cuda" and config.protocol in (FULL, REDUCED)
        profiler = Profiler(device, profile, journal)
        if not wall.permits(wall.reload):
            raise SystemExit(75)
        with profiler.phase("native_model_loading"):
            native, reference = collective_guard(
                lambda: load_native(
                    config, layouts[ORDER[rank]], paths, device, keep_reference=not config.unified
                )
            )
        if not config.synthetic:
            weights = collective_guard(lambda: effective_weights(native))
            owner_digests = [None] * len(ORDER)
            dist.all_gather_object(owner_digests, weights)
            actual_source = {
                "run_id": run_id,
                "models": dict(zip(ORDER, owner_digests, strict=True)),
            }
            collective_guard(
                lambda: (
                    bind_effective_source(root, actual_source, args.command) if rank == 0 else None
                )
            )
            if config.protocol in MAIN_PROTOCOLS:
                decision_path = Path(args.review_contract) if args.review_contract else None
                if args.command != "evaluate":
                    expected_weights = approved_weights(
                        json.loads(decision_path.read_text()), decision_path.parent, config
                    )
                    collective_guard(
                        lambda: verify_effective_weight(ORDER[rank], weights, expected_weights)
                    )
                    dist.barrier()
            if profile:
                properties = torch.cuda.get_device_properties(device)
                journal.emit(
                    {
                        "event": "profiling_device",
                        "rank": rank,
                        "device_name": properties.name,
                        "capacity_bytes": properties.total_memory,
                        "device_uuid": str(properties.uuid),
                        "merged_weight_sha256": weights,
                    }
                )
        owner = Owner(config, layouts[ORDER[rank]], native, reference, device, enable_sparse=False)
        if args.command == "evaluate":
            if not wall.permits(wall.reload + wall.validation):
                raise SystemExit(75)
            owner.enable_sparse()
            owner.freeze_bus()
            state = stage_b.load_for_evaluation(b_path, owner)
            validate_restored_state(state, "B", config, run_id)
            corpus.capacity("validation", config.validation_pools * config.pool)
            behavior = None
            if getattr(args, "behavior_contrasts", None):
                from .native import tokenizers
                from .verification import read_localization

                probes = read_localization(args.behavior_contrasts)
                if len({r["id"] for r in probes}) != len(probes) or {r["kind"] for r in probes} != {
                    "behavior",
                    "control",
                }:
                    raise ValueError(
                        "Checkpoint behavior replay requires unique probes and controls"
                    )
                behavior = (tokenizers(paths), probes)
            heldout(
                owner,
                corpus,
                state.get("calibration"),
                "B",
                journal,
                state["update"],
                replay_limit=args.replay_anchors_per_pool,
                behavior=behavior,
            )
            corpus.close()
            return
        if args.command == "train":
            steps = config.warmup_updates + (0 if args.stage_a_only else config.sparse_updates)
            corpus.capacity("train", steps * config.batch)
        corpus.capacity("calibration", config.calibration_pools * config.pool)
        corpus.capacity("validation", config.validation_pools * config.pool)
        calibration = None
        load_timer = profiler.phase
        if b_path is not None and args.command != "calibrate":
            stage = "B"
            optimizer, scheduler = optimizer_and_scheduler(owner, stage)
            with load_timer("stage_b_verify_and_load"):
                state = stage_b.load(b_path, owner, optimizer, scheduler)
            validate_restored_state(state, stage, config, run_id)
            calibration = state.get("calibration")
            if not config.unified and config.protocol in MAIN_PROTOCOLS:
                verify_calibration(root, identity, a_path, config, calibration)
            if profile:
                journal.emit({"event": "profiling_reload", "checkpoint": source})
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
            journal.emit(
                {
                    "event": "researcher_review",
                    "review_contract_sha256": authorization,
                    "protocol": config.protocol,
                }
            )
        if storage_receipt is not None:
            journal.emit({"event": "storage_admission", **storage_receipt})
        state.update(run_id=run_id, attempt_id=attempt_id, objective_variant=config.variant)
        reader = corpus.reader("train", state["cursor"])
        updates_left = args.max_updates
        sparse_stop = getattr(args, "stop_at_sparse_update", None) or config.sparse_updates
        if stage == "B" and state["stage_update"] > sparse_stop:
            raise ValueError("Requested Stage B ceiling precedes the current verified checkpoint")
        interrupted = False
        snapshots = Recovery(root, identity, stage="B", snapshot=True, storage=storage)

        def save_recovery(recovery):
            with profiler.phase("checkpoint_write_and_verify"):
                path, manifest = recovery.save(owner, optimizer, scheduler, state)
            journal.emit(
                {
                    "event": "verified_checkpoint",
                    **recovery.receipt(path),
                    "bytes": manifest["bytes_before_manifest"],
                },
                sync=True,
            )
            return path

        while True:
            if stage == "B" and state["stage_update"] > 0:
                step = state["stage_update"]
                should_snapshot = step in config.retained_snapshots or (
                    args.snapshot and step == sparse_stop
                )
                if should_snapshot or step in config.milestones:
                    if not wall.permits(wall.snapshot if should_snapshot else 0):
                        interrupted = True
                        break
                    complete_milestone(
                        root,
                        config,
                        owner,
                        optimizer,
                        scheduler,
                        state,
                        b_path,
                        snapshots,
                        should_snapshot,
                        profiler,
                        rank,
                    )
            goal = config.warmup_updates if stage == "A" else config.sparse_updates
            if stage == "B" and state["stage_update"] == sparse_stop:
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
                if not config.unified:
                    contract = calibration_identity(identity, a_path, config)
                    receipt = root / "calibration.json"
                    if receipt.exists():
                        calibration = verify_calibration(root, identity, a_path, config)
                    else:
                        if not wall.permits(wall.validation + wall.write):
                            interrupted = True
                            break
                        with profiler.phase("delta_calibration"):
                            calibration = owner.calibrate(
                                captures(owner, corpus, "calibration", config.calibration_pools),
                                captures(owner, corpus, "calibration", config.calibration_pools),
                            )
                        collective_guard(
                            lambda calibration=calibration: require_main_calibration(
                                calibration, config
                            )
                        )
                        collective_guard(
                            lambda receipt=receipt, contract=contract, calibration=calibration: (
                                atomic_json(
                                    receipt,
                                    {
                                        "contract": contract,
                                        "calibration": calibration,
                                        "sha256": fingerprint(calibration),
                                    },
                                )
                                if rank == 0
                                else None
                            )
                        )
                if args.command == "calibrate":
                    break
                if not wall.permits(wall.write):
                    interrupted = True
                    break
                stage = "B"
                with profiler.phase("stage_b_adam_initialization"):
                    optimizer, scheduler = optimizer_and_scheduler(owner, stage)
                state = {**state, "stage": "B", "stage_update": 0}
                if not config.unified:
                    state["calibration"] = calibration
                with profiler.phase("stage_b_zero_checkpoint"):
                    b_path, _ = stage_b.save(owner, optimizer, scheduler, state)
                journal.emit({"event": "verified_checkpoint", **stage_b.receipt(b_path)}, sync=True)
                continue  # Stage B has a different ceiling and cadence from Stage A.
            if args.command == "calibrate":
                raise ValueError("Stage A checkpoint has not reached its configured update ceiling")
            if updates_left == 0 or (stage == "B" and args.stage_a_only):
                break
            will_validate = needs_validation(config, stage, state["stage_update"] + 1, sparse_stop)
            required = wall.update + wall.write + (wall.validation if will_validate else 0)
            if not wall.permits(required):
                current = a_path if stage == "A" else b_path
                saved = Recovery.receipt(current)
                # Reaching the top of the loop means all required work for the last
                # completed update ran. Never commit a skipped terminal validation.
                if (
                    state["stage_update"]
                    and (saved is None or saved["update"] < state["update"])
                    and wall.permits(wall.write)
                ):
                    if stage == "A":
                        a_path = save_recovery(stage_a)
                        saved = Recovery.receipt(a_path)
                    else:
                        b_path = save_recovery(stage_b)
                        saved = Recovery.receipt(b_path)
                journal.emit(
                    {
                        "event": "walltime_stop",
                        "stage": stage,
                        "update": state["update"],
                        "recovery_update": saved["update"] if saved is not None else None,
                    },
                    sync=True,
                )
                interrupted = True
                break
            begin = time.monotonic()
            optimizer.zero_grad(set_to_none=True)
            update = state["update"] + 1
            state = {**state, "update": update, "stage_update": state["stage_update"] + 1}
            milestone = stage == "B" and state["stage_update"] in config.milestones
            bounded_stop = (
                stage == "B" and state["stage_update"] == sparse_stop and sparse_stop != goal
            )
            detail = state["stage_update"] % 64 == 1 or state["stage_update"] == goal or milestone
            measure = profiler.phase
            pools = []
            for pool_index in range(config.pools_per_update):
                model_rows, ordered_ids = reader.pool(config.pool)
                with measure("native_capture"):
                    capture = owner.capture(model_rows)
                scale = 1 / config.pools_per_update
                phase = (
                    "internal_delta_gradient_probe"
                    if stage == "B" and not config.unified and detail and pool_index == 0
                    else "sparse_reconstruction"
                    if stage == "B"
                    else "dense_uab_backward"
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
                            gradient_probe=not config.unified and detail and pool_index == 0,
                            measure=measure,
                        )
                    )
                pools.append(
                    {"ordered_anchor_sha256": ordered_ids, "anchor_count": config.pool, **output}
                )
            norm = owner.finish_update(optimizer, stage, measure=measure)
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
            if will_validate:
                if not wall.permits(wall.validation + wall.write):
                    # No commit was written for this update. The next attempt replays it.
                    interrupted = True
                    break
                with measure("validation"):
                    heldout(owner, corpus, calibration, stage, journal, update)
            if (
                update % config.checkpoint_every == 0
                or state["stage_update"] == goal
                or updates_left == 0
                or milestone
                or bounded_stop
                or (stage == "B" and state["stage_update"] == 1)
            ):
                if not wall.permits(wall.write):
                    interrupted = True
                    break
                if stage == "A":
                    a_path = save_recovery(stage_a)
                else:
                    b_path = save_recovery(stage_b)
        if (
            profile
            and config.protocol == FULL
            and not interrupted
            and stage == "B"
            and state["stage_update"] == config.sparse_updates
        ):
            if not wall.permits(wall.validation):
                raise SystemExit(75)
            from .auxk_probe import probe

            owner.zero_grad(set_to_none=True)
            with profiler.phase("active_auxk_backward"):
                cases = collective_guard(
                    lambda: probe(
                        owner.decoders["pre"][0], config.pool, config.aux_k, unified=config.unified
                    )
                )
            journal.emit({"event": "qualification_auxk", "cases": cases}, sync=True)
        profiler.finish()
        corpus.close()
        if interrupted:
            raise SystemExit(75)
    finally:
        if lock is not None:
            lock.close()
        dist.destroy_process_group()
