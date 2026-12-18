"""Submit the authorized Gemma 4 main run after sealed evidence passes admission."""

from __future__ import annotations

import argparse
import fcntl
import getpass
import json
import math
import os
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace

from aspd.multimodel.v3.experiment_c import sha256
from aspd.multimodel.v3.experiment_e_gemma4 import OUTPUT
from aspd.multimodel.v3.experiment_e_training import ExperimentEBridge

CONFIG = Path("configs/multimodel/aspd_v3/experiment_e_gemma4_em.yaml")
JOB_NAME = "aspd-g4em-main-500m"


def link(path: Path) -> dict:
    return {"path": str(path.resolve(strict=True)), "sha256": sha256(path)}


def seal(path: Path, payload: dict) -> None:
    with path.open("x") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def prepare(args, output):
    assets = args.assets
    corpus = assets / f"corpus-500m-{args.corpus_job}"
    pilot_report = OUTPUT / f"job_{args.pilot_job}_pilot" / "benchmark_report.json"
    measured = json.loads(pilot_report.read_bytes())
    if measured.get("slurm_job_id") != args.pilot_job:
        raise ValueError("Pilot report Slurm identity does not match")
    pilot = Path(measured["checkpoint_path"])
    original_evidence = args.pilot_admission / "evidence.json"
    contract = json.loads((args.pilot_admission / "contract.json").read_bytes())
    if (
        contract.get("stage") != "pilot" or contract.get("git_sha") != measured.get("git_sha")
        or contract.get("evidence_sha256") != sha256(original_evidence)
    ):
        raise ValueError("Experiment E main dispatch needs the sealed admission for this pilot")
    evidence = json.loads(original_evidence.read_bytes())
    evidence.update(
        pilot_dataset=evidence["dataset"],
        pilot_alignment=evidence["alignment"],
        dataset=link(corpus / "dataset.json"),
        alignment=link(corpus / "alignment.json"),
        predecessor=link(pilot_report),
        pilot_heldout=link(assets / f"pilot-heldout-{args.heldout_job}.json"),
    )
    evidence_path, contract_path = output / "evidence.json", output / "contract.json"
    seal(evidence_path, evidence)
    contract.update(
        stage="main", git_sha=args.commit, optimizer_steps=61036,
        evidence_sha256=sha256(evidence_path),
    )
    seal(contract_path, contract)
    admission = ExperimentEBridge(CONFIG, SimpleNamespace(
        experiment_e_assets=assets, experiment_e_evidence=evidence_path,
        experiment_e_contract=contract_path, strategy="model_owned",
        skip_checkpoint=False, run_dir=OUTPUT / "job_0_main",
        mode="main", max_steps=61036, resume_checkpoint=pilot,
    ), args.commit)
    # Read and hash both actual stream payloads, not just the JSON evidence envelope.
    for stream in (admission.general_ref, admission.coding_ref):
        if not stream.path.is_file() or sha256(stream.path) != stream.sha256:
            raise PermissionError(f"Experiment E production stream hash mismatch: {stream.path}")
    storage = admission.verify_initial_storage()
    seal(output / "storage.json", storage)
    if not storage["ready"]:
        raise PermissionError("Experiment E 500M storage admission failed")
    step_seconds = float(measured["step_seconds_p95"])
    if not math.isfinite(step_seconds) or step_seconds <= 0:
        raise ValueError("Pilot did not measure a valid training throughput")
    checkpoint_seconds = float(measured["checkpoint_seconds_save"])
    if not math.isfinite(checkpoint_seconds) or checkpoint_seconds <= 0:
        raise ValueError("Pilot did not measure a valid checkpoint duration")
    remaining_steps = admission.steps - measured["optimizer_steps"]
    checkpoint_count = math.ceil(remaining_steps / admission.spec.runtime["checkpoint_every_steps"])
    seconds = remaining_steps * step_seconds + checkpoint_count * checkpoint_seconds
    # Allow extra I/O and step-time growth while staying within the verified B200 limit.
    hours = math.ceil(seconds / 3600 * 1.3 + 2)
    if not 0 < hours <= 336:
        raise ValueError("Measured throughput does not fit the 14-day B200 partition limit")
    return [
        "sbatch", "--parsable", f"--job-name={JOB_NAME}", f"--time={hours}:00:00",
        "slurm/multimodel/gemma4_em_train.sbatch", args.commit, str(assets),
        "main", str(evidence_path), str(contract_path), str(pilot),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--pilot-admission", type=Path, required=True)
    parser.add_argument("--commit", required=True)
    for job in ("dispatch", "corpus", "pilot", "heldout"):
        parser.add_argument(f"--{job}-job", required=True)
    args = parser.parse_args()
    if any(not value.isdecimal() for value in (
        args.dispatch_job, args.corpus_job, args.pilot_job, args.heldout_job,
    )):
        raise ValueError("Expected numeric Slurm job IDs")
    current = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if current != args.commit or subprocess.check_output(["git", "status", "--porcelain"]):
        raise ValueError("Experiment E main dispatch requires the pinned clean worktree")
    args.assets = args.assets.resolve(strict=True)
    with (args.assets / "main-dispatch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if list(args.assets.glob("main-admission-*/submission.json")):
            raise ValueError("Experiment E 500M already has a submission receipt")
        queued = subprocess.check_output(
            ["squeue", "--noheader", "--user", getpass.getuser(),
             "--name", JOB_NAME, "--format", "%i"],
            text=True,
        )
        if queued.strip():
            raise ValueError(f"Experiment E 500M already appears in Slurm: {queued.strip()}")
        output = args.assets / f"main-admission-{args.dispatch_job}"
        output.mkdir()
        command = prepare(args, output)
        seal(output / "command.json", {"argv": command})
        reply = subprocess.check_output(command, text=True).strip()
        if not re.fullmatch(r"\d+(;[A-Za-z0-9_-]+)?", reply):
            raise RuntimeError(f"Unexpected Slurm submission response: {reply}")
        receipt = {
            "status": "MAIN_TRAINING_SUBMITTED", "slurm_job_id": reply.split(";")[0],
            "slurm_response": reply, "git_sha": args.commit, "config": str(CONFIG),
            "optimizer_steps": 61036, "accepted_exposure_target": 500_006_912,
        }
        seal(output / "submission.json", receipt)
        print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
