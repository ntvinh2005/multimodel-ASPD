"""Account for project allocations independently of filesystem free space."""

import shutil
import stat
import subprocess
from pathlib import Path


def allocated_bytes(roots):
    """Count allocated blocks once per inode across all declared project roots."""
    seen, total = set(), 0
    clusters = {}
    pending = list(roots)
    while pending:
        path = pending.pop()
        info = path.lstat()
        identity = (info.st_dev, info.st_ino)
        if identity in seen:
            continue
        seen.add(identity)
        if hasattr(info, "st_blocks"):
            total += info.st_blocks * 512
        else:
            # CPU fixtures only. exFAT can allocate far more than 4 KiB per file.
            import ctypes

            volume = path.resolve().anchor
            if volume not in clusters:
                a, b, c, d = (ctypes.c_uint32() for _ in range(4))
                if not ctypes.windll.kernel32.GetDiskFreeSpaceW(
                    volume, *map(ctypes.byref, (a, b, c, d))
                ):
                    raise ctypes.WinError()
                clusters[volume] = a.value * b.value
            unit = clusters[volume]
            total += max(1, (info.st_size + unit - 1) // unit) * unit
        if stat.S_ISDIR(info.st_mode):
            pending.extend(path.iterdir())
    return total


def lustre_headroom(path, project_id):
    """Read the enforcement quota for the actual output project on Lustre."""
    reported = subprocess.check_output(["lfs", "project", "-d", str(path)], text=True).split()
    if not reported or int(reported[0]) != project_id:
        raise ValueError("Output directory is not assigned to the configured Lustre project")
    lines = subprocess.check_output(["lfs", "quota", "-p", str(project_id), str(path)], text=True)
    fields = lines.strip().splitlines()[-1].split()
    if len(fields) < 4:
        raise ValueError("Cannot read the Lustre project quota")
    used, soft, hard = (int(number.rstrip("*")) for number in fields[1:4])
    limits = [limit for limit in (soft, hard) if limit > 0]
    if not limits:
        raise ValueError("Lustre project has no finite reported quota")
    return max(0, min(limits) - used) * 1024


class ProjectStorage:
    def __init__(self, roots, output, *, ceiling, reserve, lustre_project_id=None, synthetic=False):
        self.output = Path(output).resolve()
        self.roots = tuple(Path(root).resolve(strict=True) for root in roots)
        if not self.roots or any(not root.is_dir() for root in self.roots):
            raise ValueError("Provide all project artifact, cache and staging storage roots")
        if not any(self.output.is_relative_to(root) for root in self.roots):
            raise ValueError("Output directory is outside the declared project storage roots")
        self.ceiling, self.reserve = ceiling, reserve
        self.project_id = lustre_project_id
        self.synthetic = synthetic
        self.probe_path = next(
            path for path in (self.output, *self.output.parents) if path.is_dir()
        )

    def check(self, new_bytes):
        used = allocated_bytes(self.roots)
        free = shutil.disk_usage(self.probe_path).free
        quota = None
        if not self.synthetic:
            filesystem = subprocess.check_output(
                ["stat", "-f", "-c", "%T", str(self.probe_path)], text=True
            ).strip()
            if self.project_id is not None:
                quota = lustre_headroom(self.probe_path, self.project_id)
            elif filesystem == "lustre":
                raise ValueError(
                    "Lustre requires --lustre-project-id to verify actual project quota"
                )
        requested = new_bytes + self.reserve
        if (
            used + requested > self.ceiling
            or free < requested
            or (quota is not None and quota < requested)
        ):
            raise OSError(
                f"Storage admission denied: project_used={used}, ceiling={self.ceiling}, "
                f"filesystem_free={free}, project_quota_free={quota}, "
                f"additional_peak={new_bytes}, reserve={self.reserve}"
            )
        return {
            "project_allocated_bytes": used,
            "project_ceiling_bytes": self.ceiling,
            "filesystem_free_bytes": free,
            "lustre_project_headroom_bytes": quota,
            "additional_peak_bytes": new_bytes,
            "reserve_bytes": self.reserve,
        }


def checkpoint_slots(estimate):
    # Match Recovery.check_storage's 1 MiB per owner allowance for serialized metadata.
    metadata = 4 * 2**20
    return tuple(
        estimate[key] + metadata
        for key in ("stage_a_payload", "stage_b_payload", "model_only_payload")
    )


def fresh_run_peak(a_slot, b_slot, snapshot_bytes):
    # A final snapshot starts after the replacement checkpoint was verified and pruned.
    return max(2 * a_slot, a_slot + 2 * b_slot, a_slot + b_slot + snapshot_bytes)


def combined_preflight_plan(estimate, *, reserve, snapshot=False):
    a_slot, b_slot, snapshot_slot = checkpoint_slots(estimate)
    snapshot_bytes = snapshot_slot if snapshot else 0
    peak = fresh_run_peak(a_slot, b_slot, snapshot_bytes)
    retained = a_slot + b_slot + snapshot_bytes
    return {
        "stage_a_slot_bytes": a_slot,
        "stage_b_slot_bytes": b_slot,
        "optional_snapshot_bytes": snapshot_bytes,
        "reserve_bytes": reserve,
        "single_run_peak_including_reserve_bytes": peak + reserve,
        "retained_continuous_run_bytes": retained,
        "combined_additional_peak_bytes": retained + peak,
        "combined_peak_including_reserve_bytes": retained + peak + reserve,
    }


def startup_growth(
    estimate, stage_a, stage_b, *, dense_only, snapshot, retained_snapshots=0, verified_snapshots=()
):
    """Reserve atomic replacement plus retained snapshots, net of verified on-disk slots."""
    a_slot, b_slot, snapshot_slot = checkpoint_slots(estimate)
    a_existing = min(a_slot, allocated_bytes((stage_a,))) if stage_a else 0
    if dense_only:
        return max(0, 2 * a_slot - a_existing)
    b_existing = min(b_slot, allocated_bytes((stage_b,))) if stage_b else 0
    n_snapshots = max(retained_snapshots, int(snapshot), len(verified_snapshots))
    already_retained = sum(
        min(allocated_bytes((path,)), snapshot_slot) for path in verified_snapshots
    )
    return max(
        0, retention_peak(estimate, n_snapshots) - a_existing - b_existing - already_retained
    )


def retention_peak(estimate, snapshots):
    """Peak including old verified recovery, staging and N retained model-only exports."""
    a, b, snapshot = checkpoint_slots(estimate)
    return max(2 * a, a + 2 * b + max(0, snapshots - 1) * snapshot, a + b + snapshots * snapshot)
