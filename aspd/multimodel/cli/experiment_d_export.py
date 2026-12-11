"""Publish measured Experiment D native QA and preparation evidence."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from aspd.multimodel.cli.experiment_d_qualify import interval
from aspd.multimodel.v3.experiment_c import sha256

NAMES = {"medqa": "MedQA", "medmcqa": "MedMCQA", "pubmedqa": "PubMedQA", "arc": "ARC-Easy"}


def read(path):
    return json.loads(path.read_bytes())


def answer_mass_report(rows):
    """Decompose unrestricted log p(correct) into slate mass and restricted log p."""
    rng = np.random.default_rng(0)
    result = {}
    for name, items in rows.items():
        scores = np.asarray([[x["logprob"][key] for key in ("gemma", "meditron")] for x in items])
        mass = np.logaddexp.reduce(scores, axis=-1)
        correct = scores[np.arange(len(items)), :, [x["answer"] for x in items]]
        restricted = correct - mass
        values = {"slate_mass_nats": mass, "restricted_correct_logprob_nats": restricted}
        result[name] = {
            label: {
                "gemma": float(value[:, 0].mean()), "meditron": float(value[:, 1].mean()),
                "paired_difference": float((value[:, 1] - value[:, 0]).mean()),
                "item_bootstrap_95": interval(value[:, 1] - value[:, 0], rng),
            }
            for label, value in values.items()
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("native", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--corpus", type=Path)
    args = parser.parse_args()
    qualification = read(args.native / "qualification.json")
    for name, field in (("behavior", "behavior"), ("parameter_differences", "parameter_differences")):
        if sha256(args.native / f"{name}.json") != qualification[field]["sha256"]:
            raise ValueError(f"{name} digest differs from native qualification")
    if sha256(args.native / "sources.json") != qualification["source_manifest_sha256"]:
        raise ValueError("source digest differs from native qualification")
    behavior = read(args.native / "behavior.json")
    workbench = read(args.output / "workbench.json")
    workbench.update(benchmark={
        "status": behavior["status"],
        "rows": [{"name": label, "items": behavior["datasets"][key]["items"],
                  "gemma": behavior["datasets"][key]["model"]["gemma"]["accuracy"],
                  "meditron": behavior["datasets"][key]["model"]["meditron"]["accuracy"],
                  "disagreements": behavior["datasets"][key]["disagreements"]} for key, label in NAMES.items()],
    })
    if args.corpus is not None:
        corpus = read(args.corpus / "dataset.json")
        workbench["corpus"] = corpus["anchor_counts"] | {
            "status": "Awaiting ordered-anchor replay"
            if corpus["status"] == "PASS" and not (args.corpus / "alignment.json").exists()
            else corpus["status"],
        }
    for name in ("sources", "behavior", "benchmark_measurements", "parameter_differences", "qualification"):
        filename = f"{name}.json"
        shutil.copyfile(args.native / filename, args.output / filename)
    artifacts = {
        "answer_mass_posthoc.json": answer_mass_report(read(args.native / "benchmark_measurements.json")),
        "workbench.json": workbench,
    }
    for filename, payload in artifacts.items():
        (args.output / filename).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
