"""Run the archived ASPD pipeline for one new dictionary seed on frozen source models."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import torch

from experiments.toy_completion_v1.audit import git_sha, sha256, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int, choices=(1, 2))
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    cfg_path = Path(__file__).with_name("REPLICATION_CONFIG.json")
    cfg = json.loads(cfg_path.read_text())
    pop = args.archive / "runs/nat_v1"
    code = args.archive / "code"
    audit = json.loads((Path(__file__).parents[1] / "toy_completion_v1/results/phase0/audit.json").read_text())
    observed = {name: sha256(pop / name) for name in cfg["source_models"]}
    assert observed == cfg["source_models"]
    assert sha256(pop / "nat_h3b_outsite_C1024_K32_s0/state.pt") == cfg["reference_state_sha256"]
    assert sha256(code / "pipeline.py") == audit["inputs"]["code/pipeline.py"]["sha256"]
    if args.out.exists():
        raise SystemExit("Use a fresh output directory")
    command = [sys.executable, str(code / "pipeline.py"), "--pop", str(pop),
               "--out", str(args.out / "training"), "--seed", str(args.seed), *cfg["train_argv"]]
    if args.check_only:
        help_text = subprocess.check_output([sys.executable, str(code / "pipeline.py"), "--help"], text=True)
        assert all(name in help_text for name in ("--seed", "--out", "--pop", *cfg["train_argv"][::2]))
        print(json.dumps(command))
        return
    if not os.environ.get("SLURM_JOB_ID") or not os.environ.get("TOY_SLURM_APPROVAL"):
        raise SystemExit("Explicit researcher authorization and a Slurm job are required")
    if torch.cuda.device_count() != 1:
        raise SystemExit("Exactly one allocated GPU must be visible")
    args.out.mkdir(parents=True, exist_ok=False)
    receipt = dict(commit=git_sha(), config_sha256=sha256(cfg_path), source_models=observed,
                   seed=args.seed, job_id=os.environ["SLURM_JOB_ID"], argv=command, torch=torch.__version__)
    write_json(args.out / "training_manifest.json", receipt)
    subprocess.run(command, check=True)
    state = args.out / "training/state.pt"
    digest = sha256(state)
    write_json(args.out / "checkpoint.json", dict(**receipt, checkpoint=str(state), sha256=digest))
    subprocess.run([sys.executable, "-m", "experiments.toy_completion_v1.diagnostics",
                    "--archive-root", str(args.archive), "--code-root", str(code), "--checkpoint", str(state),
                    "--expected-sha256", digest, "--run", f"replicate_D_s{args.seed}", "--device", "cuda",
                    "--out", str(args.out / "retention"), "--split", "confirmation", "--seed", "2026122801",
                    "--detailed-models", ""], check=True)


if __name__ == "__main__":
    main()
