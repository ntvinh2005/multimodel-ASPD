"""Audit and compare B1 with the archived step-13k paper Intruder run."""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from pathlib import Path

import numpy as np

from aspd.multimodel.v3.diagnostic import sha256_file
from aspd.multimodel.v3.paper_intruder import PaperIntruderContract

BASELINE_EXTRACTION_SHA = "3138c02a9f945f02f6a49fb62cf8bfa43333d7137c20fa55ff0229ac81f2bccd"
BASELINE_JUDGE_SHA = "e1b217761a46ce423a32bf95c0f539700cddf99040f5b2797883f72542e2926b"


def _read(path: Path) -> dict:
    return json.loads(path.read_text())


def _sealed(directory: Path, expected_sha: str | None = None) -> dict:
    path = directory / "experiment_manifest.json"
    sha = sha256_file(path)
    marker = _read(directory / "COMPLETE")
    if marker["manifest_sha256"] != sha or marker["status"] != "COMPLETE":
        raise ValueError(f"invalid seal: {directory}")
    if expected_sha is not None and sha != expected_sha:
        raise ValueError(f"historical manifest differs from pinned evidence: {directory}")
    return _read(path)


def _document_stream(directory: Path, pass_index: int) -> tuple[int, str]:
    path = directory / f"test_stream_pass{pass_index}_dedup.sqlite"
    digest = hashlib.sha256()
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as conn:
        count = 0
        for row in conn.execute(
            "SELECT ordinal, document_id, content_sha256 FROM documents ORDER BY ordinal"
        ):
            digest.update((json.dumps(row, separators=(",", ":")) + "\n").encode())
            count += 1
    if not count:
        raise ValueError(f"empty held-out document archive: {path}")
    return count, digest.hexdigest()


def _judge_result(root: Path, manifest: dict) -> tuple[dict, dict]:
    summary = root / "intruder_summary.json"
    audit = root / "position_audit.json"
    if (
        sha256_file(summary) != manifest["intruder_summary_sha256"]
        or sha256_file(audit) != manifest["position_audit_sha256"]
    ):
        raise ValueError(f"judge results differ from sealed manifest: {root}")
    contents, position = _read(summary), _read(audit)
    config = manifest["paper_intruder"]
    scores = contents["scores"]
    if (
        len(scores) != config["n_subsample"]
        or set(scores) != set(contents["sampled_keys"])
        or contents["missing_keys"]
        or position["n_trials"] != config["n_subsample"] * config["n_trials"]
        or any(not 0 <= score <= 1 for score in scores.values())
    ):
        raise ValueError(f"incomplete Intruder scoring: {root}")
    return contents, position


def _comparison(b0: dict, b1: dict) -> dict:
    rng = np.random.default_rng(0)
    arms, samples = {}, {}
    for name, source in (("historical_step_13000", b0), ("B1_step_12208", b1)):
        arms[name], samples[name] = {}, {}
        for site in ("pre", "mid", "pooled"):
            vals = np.asarray(
                [score for key, score in source["scores"].items() if site == "pooled" or
                 key.startswith(f"{site}/")],
                dtype=np.float64,
            )
            draw = rng.choice(vals, size=(5000, len(vals))).mean(axis=1)
            arms[name][site] = {
                "gates": len(vals),
                "score": float(vals.mean()),
                "descriptive_gate_bootstrap_interval": np.quantile(draw, [0.025, 0.975]).tolist(),
            }
            samples[name][site] = draw
        arms[name]["equal_bank_macro"] = {
            "score": (arms[name]["pre"]["score"] + arms[name]["mid"]["score"]) / 2,
            "descriptive_gate_bootstrap_interval": np.quantile(
                (samples[name]["pre"] + samples[name]["mid"]) / 2, [0.025, 0.975],
            ).tolist(),
        }
    historical, treatment = arms.values()
    return {
        "estimator": "Legacy paper Intruder, descriptive historical comparison",
        "baseline_training_exposures": 106_496_000,
        "B1_training_exposures": 100_007_936,
        "bootstrap": "5000 gate resamples, seed 0; excludes judge and training-run uncertainty",
        "arms": arms,
        "B1_minus_historical": {
            key: treatment[key]["score"] - historical[key]["score"] for key in historical
        },
        "sample_gate_id_overlap": len(set(b0["scores"]) & set(b1["scores"])),
        "scientific_status": "EXPLORATORY_HISTORICAL_JUDGE_POSITION_BIAS",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference-protocol", "protocol", "reference-extraction", "reference-judge"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("extraction", "judge", "output"):
        parser.add_argument(f"--{name}", type=Path)
    args = parser.parse_args()
    ref = PaperIntruderContract.load(args.reference_protocol)
    protocol = PaperIntruderContract.load(args.protocol)
    identity = {"checkpoint_step", "accepted_training_exposures", "checkpoint_manifest_sha256"}
    if ref.model_dump(exclude=identity) != protocol.model_dump(exclude=identity):
        raise ValueError("B1 and historical scoring protocols differ")
    h = _sealed(args.reference_extraction, BASELINE_EXTRACTION_SHA)
    j = _sealed(args.reference_judge, BASELINE_JUDGE_SHA)
    # The original schema predates the optional Stage-1 fields in the common loader.
    stage1_fields = {"components_per_site", "task_seed", "bootstrap_seed", "bootstrap_replicates"}
    legacy = ref.model_dump(mode="json", exclude=stage1_fields)
    encoded = json.dumps(legacy, sort_keys=True, separators=(",", ":")).encode()
    legacy_fingerprint = hashlib.sha256(encoded).hexdigest()
    if (
        h["protocol_sha256"] != sha256_file(args.reference_protocol)
        or h["protocol_fingerprint"] != legacy_fingerprint
        or j["protocol_fingerprint"] != legacy_fingerprint
    ):
        raise ValueError("historical manifests do not match the reference protocol")
    h_summary, h_audit = _judge_result(args.reference_judge, j)
    if args.extraction is None:
        if args.judge or args.output:
            parser.error("--judge and --output require --extraction")
        print("Archived extraction and judge seals verified, identical evaluation protocols.")
        return
    new = _sealed(args.extraction)
    if new["protocol_fingerprint"] != protocol.fingerprint():
        raise ValueError("B1 extraction does not match the frozen protocol")
    for key in (
        "dataset_manifest_sha256", "alignment_manifest_sha256", "source_model_provenance",
        "accepted_evaluation_anchors", "display_model_key", "gate", "selected_split",
    ):
        if h[key] != new[key]:
            raise ValueError(f"held-out extraction differs on {key}")
    doc_count, doc_sha = _document_stream(args.reference_extraction, 1)
    if any(
        _document_stream(path, pass_index) != (doc_count, doc_sha)
        for path in (args.reference_extraction, args.extraction) for pass_index in (1, 2)
    ):
        raise ValueError("ordered held-out document stream differs")
    print(f"Both extraction passes match {doc_count} ordered held-out documents, SHA-256 {doc_sha}")
    if args.judge is None:
        if args.output:
            parser.error("--output requires --judge")
        return
    if args.output is None:
        parser.error("--judge requires --output")
    judge = _sealed(args.judge)
    if (
        judge["protocol_fingerprint"] != protocol.fingerprint()
        or j["judge"] != judge["judge"] or j["paper_intruder"] != judge["paper_intruder"]
    ):
        raise ValueError("B1 judging does not match the archived evaluation protocol")
    summary, audit = _judge_result(args.judge, judge)
    result = {
        **_comparison(h_summary, summary),
        "ordered_documents": doc_count,
        "ordered_document_sha256": doc_sha,
        "position_audits": {"historical_step_13000": h_audit, "B1_step_12208": audit},
    }
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
