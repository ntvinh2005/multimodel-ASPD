"""Finalize paired screening statistics from the restricted batch receipts."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from aspd.multimodel.cli.gemma4_em_phase_a import read, sha256, write
from aspd.multimodel.cli.llama_em_screen import summarize
from aspd.multimodel.cli.prepare_llama_four_em import screen_decision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--job", required=True, type=int)
    parser.add_argument("--execution-commit", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    cfg = read(args.config)
    state = subprocess.check_output(
        ["sacct", "-j", str(args.job), "-X", "-P", "-n", "-o",
         "JobID,JobName,State,ExitCode,Submit,Start,End,ElapsedRaw,AllocTRES"], text=True,
    ).strip().splitlines()
    matching = [line.split("|") for line in state if line.split("|")[0] == str(args.job)]
    if len(matching) != 1 or matching[0][1] != "llama-em-screen" or matching[0][2] in {"RUNNING", "PENDING"}:
        raise ValueError("The exact screening job has no reliable terminal accounting record")
    final = args.run / "behavior-report.json"
    manifest_file = args.run / "manifest.json"
    if manifest_file.is_file():
        manifest = read(manifest_file)
        if manifest["git"] != args.execution_commit or manifest["protocol"] != cfg:
            raise ValueError("Published screen provenance differs from the reviewed configuration")
    gpu_report = read(final) if final.is_file() else {}
    calibration = gpu_report.get("calibration") or (
        read(args.run/"calibration.json") if (args.run/"calibration.json").is_file() else {"passed": False}
    )
    rows = []
    for folder in sorted((args.run/"batches").glob("*")):
        scored = folder/"judged.json"
        if scored.is_file():
            rows.extend(read(scored))
        elif (folder/"generation.json").is_file():
            rows.extend(read(folder/"generation.json"))
    report = summarize(rows, cfg, calibration, elapsed=int(matching[0][7]))
    report["decision"] = screen_decision(report, cfg)
    report["slurm"] = matching[0]
    report["gpu_report_sha256"] = sha256(final) if final.is_file() else None
    report["config_sha256"] = sha256(args.config)
    report["execution_commit"] = args.execution_commit
    report["native_preflight"] = read(args.run/"preflight.json") if (args.run/"preflight.json").is_file() else None
    if args.output.exists():
        raise FileExistsError(args.output)
    write(args.output, report)


if __name__ == "__main__":
    main()
