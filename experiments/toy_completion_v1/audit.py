"""Inventory and reproduce metadata from existing toy checkpoints without training."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import torch
import transformers

ARCHIVE_COMMIT = "c1ca51ed5a3bc3377ebcaabd15405e27762ca6d3"
PRIMARY = ("nat_joint_K32_s0", "nat_h3b_outsite_C1024_K32_s0")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def git_sha() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(2)
    if a.out.exists():
        raise SystemExit(f"refusing to overwrite {a.out}")
    a.out.mkdir(parents=True)
    root = a.archive_root.resolve()
    manifest = json.loads((root / "ARCHIVE_MANIFEST.json").read_text())
    expected = {e["path"]: e for e in manifest["entries"] if e["kind"] == "file"}
    all_checkpoints = []
    for rel, entry in expected.items():
        if not rel.endswith((".pt", ".pth", ".safetensors")):
            continue
        f = root / rel
        row = dict(path=str(f), available=f.is_file(), expected_bytes=entry["bytes"])
        row["size_matches"] = f.is_file() and f.stat().st_size == entry["bytes"]
        all_checkpoints.append(row)
    if not all(x["size_matches"] for x in all_checkpoints):
        write_json(a.out / "checkpoint_availability.json", all_checkpoints)
        raise SystemExit("missing or wrong-size historical checkpoint")
    write_json(a.out / "checkpoint_availability.json", all_checkpoints)
    print(f"availability: {len(all_checkpoints)} checkpoint files PASS", flush=True)

    sealed = []
    for f in sorted((root / "runs/nat_v1").glob("model_*.pt")):
        rel = f.relative_to(root).as_posix()
        h = sha256(f)
        if h != expected[rel]["sha256"]:
            raise RuntimeError(f"source checksum mismatch: {f}")
        tensors = torch.load(f, map_location="cpu", weights_only=True)
        if not all(torch.isfinite(t).all().item() for t in tensors.values()):
            raise RuntimeError(f"nonfinite source tensor: {f}")
        sealed.append(dict(path=str(f), sha256=h, bytes=f.stat().st_size,
                           tensors=len(tensors), finite=True))
    if len(sealed) != 10:
        raise RuntimeError("nat_v1 must contain exactly ten source models")

    states = []
    model_rows = []
    for f in sorted((root / "runs/nat_v1").glob("*/state.pt")):
        rel = f.relative_to(root).as_posix()
        h = sha256(f)
        if h != expected[rel]["sha256"]:
            raise RuntimeError(f"ASPD checksum mismatch: {f}")
        s = torch.load(f, map_location="cpu", weights_only=True)
        args = s["args"]
        row = dict(name=f.parent.name, path=str(f), sha256=h, bytes=f.stat().st_size,
                   design=s["design"], configuration=args, initial_models=s["S0"],
                   late_models=s["late"], historical_git_commit=None,
                   archive_git_commit=ARCHIVE_COMMIT,
                   configuration_sha256=hashlib.sha256(json.dumps(args, sort_keys=True).encode()).hexdigest())
        if f.parent.name in PRIMARY:
            tensors = [v for k in ("enc", "dec", "comps") for v in s[k].values()]
            row["all_finite"] = all(torch.isfinite(t).all().item() for t in tensors)
            if not row["all_finite"]:
                raise RuntimeError(f"nonfinite primary checkpoint: {f}")
        summary_path = f.parent / "summary_confirmation.json"
        if summary_path.exists():
            q = json.loads(summary_path.read_text())
            row["historical_rules"] = q["rules"]
            row["historical_Q1"] = q.get("Q1")
            for n, m in q["models"].items():
                model_rows.append(dict(run=f.parent.name, model=int(n), group=m["group"],
                                       clean_accuracy=m["acc_clean"],
                                       replaced_accuracy=m["acc_all_matrices_replaced"],
                                       retention=m["acc_all_matrices_replaced"] / m["acc_clean"],
                                       query_internal_fvu_median=m["int_fvu_query_median"]))
        states.append(row)
        print(f"sealed: {f.parent.name}", flush=True)
        del s

    inputs = {}
    for rel in ("runs/nat_v1/population.json", "runs/nat_v1/stage0_report.json",
                "runs/nat_v1/nat_joint_K32_s0/head_message.json",
                "runs/nat_v1/checks/compare_nat_h3_56394491.json",
                "code/data.py", "code/model.py", "code/pipeline.py", "code/evaluate.py",
                "code/head_message.py", "code/taskdef.py"):
        inputs[rel] = dict(path=str(root / rel), sha256=sha256(root / rel))
    report = dict(schema_version=1, captured_at_utc=datetime.now(UTC).isoformat(),
                  analysis_git_commit=git_sha(), archive_git_commit=ARCHIVE_COMMIT,
                  archive_root=str(root), source_models=sealed, aspd_checkpoints=states,
                  checkpoint_availability=dict(total=len(all_checkpoints), missing=0, size_mismatch=0),
                  inputs=inputs, environment=dict(python=platform.python_version(), torch=torch.__version__,
                                                 transformers=transformers.__version__,
                                                 cuda_available=torch.cuda.is_available()),
                  status="CHECKPOINTS_VERIFIED_NO_RETRAINING", historical_git_provenance="NOT_RECORDED_FOR_UNCOMMITTED_RUNS")
    write_json(a.out / "audit.json", report)
    with (a.out / "historical_per_model.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(model_rows[0]))
        writer.writeheader()
        writer.writerows(model_rows)
    print(f"PASS: ten source and {len(states)} ASPD checkpoints checksum-verified", flush=True)


if __name__ == "__main__":
    main()
