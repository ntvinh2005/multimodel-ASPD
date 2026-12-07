"""Measure project storage and pin Experiment B's Slurm admission evidence."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from aspd.multimodel.discovery.open_ended_cache import write_json
from aspd.multimodel.v3.layer_masking import LayerMaskingRun


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--base-config", type=Path, required=True)
    parser.add_argument("--arm", choices=("B0", "B1"), required=True)
    parser.add_argument("--phase", choices=("preflight", "main"), required=True)
    parser.add_argument("--lean-production", action="store_true")
    parser.add_argument("--historical-baseline", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run = LayerMaskingRun.load(
        args.config, args.base_config, args.arm, historical_baseline=args.historical_baseline
    )
    admission = {
        **run.measure_storage(args.phase, lean_production=args.lean_production),
        "contract_sha256": run.config_sha256,
        "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "run_dir": str(run.run_dir(args.phase)),
    }
    write_json(args.output, admission)
    print(json.dumps(admission, indent=2))
    if admission["status"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
