"""Build and check the private Workbench release for a completed constraint job."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time


SRC = Path(__file__).resolve().parent
PACKAGE = SRC.parent
RUNTIME = PACKAGE.parent
PRIVATE = PACKAGE / "private"
VIEWER = RUNTIME / "finance-native-ondemand.g6WPbKTb"
PACKET = PRIVATE / "CONSTRAINT_PACKET_V3.json"
BASELINE = VIEWER / "finance-em-experiment2-eight-families.html"
LIVE = VIEWER / "finance-em-operator-delta.html"


def execute(*args, env=None):
    subprocess.run(args, env=env, check=True)


def build_release(receipt, release, consolidation=None, factual=None, factual_results=None,
                  behavioral_controls=None, behavioral_results=None,
                  targeted_trace_packet=None,targeted_trace_results=None,authentic_packet=None,authentic_results=None,
                  authentic_followup=None,authentic_followup_results=None,native_topdown=None,native_topdown_results=None,
                  native_layers=None,native_layers_results=None,native_layer_history=(),
                  native_confirmation=None,native_confirmation_results=None):
    if bool(consolidation)!=bool(factual):
        raise ValueError("A consolidated release requires both new receipts")
    extensions = ["--constraint-consolidated",consolidation,"--factual-confirmation",factual] if consolidation else []
    qa = ["--consolidated"] if consolidation else []
    if factual_results:
        extensions.extend(("--factual-results",factual_results))
        qa.append("--factual-results")
    if behavioral_controls:
        extensions.extend(("--behavioral-controls",behavioral_controls))
        qa.append("--behavioral-controls")
    if behavioral_results:
        extensions.extend(("--behavioral-results",behavioral_results))
        qa.append("--behavioral-results")
    if targeted_trace_packet:
        extensions.extend(("--targeted-trace-packet",targeted_trace_packet))
        qa.append("--targeted-traces")
    if targeted_trace_results:
        extensions.extend(("--targeted-trace-results",targeted_trace_results))
        qa.append("--targeted-trace-results")
    if authentic_packet:
        extensions.extend(("--authentic-packet",authentic_packet))
        qa.append("--authentic-advice")
    if authentic_results:
        extensions.extend(("--authentic-results",authentic_results))
        qa.append("--authentic-results")
    if authentic_followup:
        extensions.extend(("--authentic-followup", authentic_followup))
        qa.append("--authentic-followup")
    if authentic_followup_results:
        extensions.extend(("--authentic-followup-results", authentic_followup_results))
        if json.loads(authentic_followup_results.read_text())["status"]=="TERMINAL_AUTHENTIC_FOLLOWUP":
            qa.append("--authentic-followup-results")
    if native_topdown:
        extensions.extend(("--native-topdown", native_topdown))
        qa.append("--native-topdown")
    if native_topdown_results:
        extensions.extend(("--native-topdown-results", native_topdown_results))
        if json.loads(native_topdown_results.read_text())["status"]=="NATIVE_PHASE_COMPLETE":
            qa.append("--native-topdown-results")
    if native_layers:
        extensions.extend(("--native-layers", native_layers))
        qa.append("--native-layers")
    if native_layers_results:
        extensions.extend(("--native-layers-results", native_layers_results))
        measured = json.loads(native_layers_results.read_text())
        if measured["stage"] == "regions" and measured["status"] == "NATIVE_LOCALIZATION_COMPLETE":
            qa.extend(("--complete-native-regions", measured["job"]))
        if measured["stage"] == "layers" and measured["status"] == "NATIVE_LOCALIZATION_COMPLETE":
            qa.extend(("--complete-native-layers", measured["job"]))
        if measured["stage"] == "matrix_refine" and measured["status"] == "NATIVE_LOCALIZATION_COMPLETE":
            qa.extend(("--complete-native-matrices", measured["job"],"--matrix-arm-count",
                       str(len(measured["scope_spec"])*2)))
    for predecessor in native_layer_history:
        extensions.extend(("--native-layer-history",predecessor))
    if native_confirmation_results:
        extensions.extend(("--native-confirmation",native_confirmation,
                           "--native-confirmation-results",native_confirmation_results))
        qa.extend(("--native-confirmation-job", json.loads(native_confirmation_results.read_text())["job"]))
    with tempfile.TemporaryDirectory(prefix=".constraint-workbench-", dir=RUNTIME) as tmp:
        stage = Path(tmp)
        for pattern in ("*.ts", "*.tsx", "*.json", "*.css", "*.png", "FINAL_REPORT.md", "index.html", "inline.py"):
            for source in VIEWER.glob(pattern):
                if source.name not in ("experiment2_finance.json", "ExperimentTwo.tsx") and not source.name.startswith("viewer-"):
                    shutil.copyfile(source, stage / source.name)
        (stage / "node_modules").symlink_to(VIEWER / "node_modules", target_is_directory=True)
        artifact = stage / release.name
        execute(
            "bash", SRC / "build_continuation_workbench.sh", artifact,
            "--replay", PRIVATE / "finance-followup-57245473",
            "--assembled", PRIVATE / "advisory-replay-v2",
            "--upstream", PRIVATE / "RISK_CONFIRMED_57253363.json",
            "--advisory", PRIVATE / "ADVISORY_OBSERVATIONS_57253363.json",
            "--trace-plan", PRIVATE / "ADVISORY_TRACE_PACKET_V2.json",
            "--trace-receipt", PRIVATE / "ADVISORY_TRACE_MEASURED_57264697.json",
            "--constraint-audit", PRIVATE / "CONSTRAINT_AUDIT_57264697.json",
            "--constraint-packet", PACKET, "--constraint-results", receipt, *extensions,
            env={**os.environ, "ASPD_FINANCE_VIEWER_DIR": tmp},
        )
        execute(
            "python3", SRC / "verify_continuation_workbench.py", artifact,
            "--graph", "--replay", "--upstream", "--advisory", "--confirmations", "48",
            "--advisory-plan", "--invoice-graph", "--invoice-variants", "--constraint-plan",
            "--constraint-results", *qa,
        )
        os.link(artifact, release)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=int)
    parser.add_argument("--wait-seconds", type=int, default=0, metavar="SECONDS")
    args = parser.parse_args()
    if not 0 <= args.wait_seconds <= 36 * 3600:
        parser.error("--wait-seconds must be between 0 and 129600")
    os.umask(0o077)
    run = PRIVATE / f"family-constraint-{args.job}"
    measured = PRIVATE / f"CONSTRAINT_MEASURED_{args.job}.json"
    summary = PRIVATE / f"CONSTRAINT_SUMMARY_{args.job}.json"
    release = VIEWER / f"finance-em-experiment2-eight-families-{args.job}.html"
    deadline = time.monotonic() + args.wait_seconds
    print(f"Watching job {args.job} for its terminal receipt", flush=True)
    while not (run / "complete.json").is_file():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise SystemExit(f"No terminal receipt from {args.job} within the observation period")
        time.sleep(min(60, remaining))
    execute("bash", SRC / "run.sh", SRC / "constraint_readback.py", PACKET, run, measured)
    with measured.open() as stream:
        receipt = json.load(stream)
    if str(receipt["job"]) != str(args.job) or receipt["status"] != "TERMINAL":
        raise SystemExit("The verified receipt has a different job identity or is not terminal")
    execute("bash", SRC / "run.sh", SRC / "constraint_summary.py", PACKET, measured, summary)
    build_release(measured, release)
    print(f"Chrome-verified release {release}", flush=True)
    if LIVE.read_bytes() == BASELINE.read_bytes():
        with tempfile.TemporaryDirectory(prefix=".publish-constraint-", dir=VIEWER) as tmp:
            candidate = Path(tmp) / LIVE.name
            shutil.copyfile(release, candidate)
            candidate.replace(LIVE)
        print(f"Updated private live Workbench at {LIVE}", flush=True)
    else:
        print("A different release is live. The Chrome-verified result was saved separately.", flush=True)


if __name__ == "__main__":
    main()
