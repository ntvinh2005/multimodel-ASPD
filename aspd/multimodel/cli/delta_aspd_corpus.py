"""Certify the original Experiment D stream through the matched Delta-ASPD endpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from aspd.multimodel.cli.experiment_d_corpus import certify
from aspd.multimodel.v3.experiment_c import sha256
from aspd.multimodel.v3.experiment_c_admission import EvidenceRef
from aspd.multimodel.v3.experiment_d import ExperimentD, require

SOURCE_STEP = 1221
END_STEP = 2442


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "sources", "dataset", "pilot-dataset", "pilot-alignment", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--scratch-parent", type=Path, required=True)
    args = parser.parse_args()

    spec = ExperimentD(args.config)
    full = json.loads(args.dataset.read_bytes())
    pilot = json.loads(args.pilot_dataset.read_bytes())
    alignment = json.loads(args.pilot_alignment.read_bytes())
    sources = json.loads(args.sources.read_bytes())
    pilot_sha, full_sha = sha256(args.pilot_dataset), sha256(args.dataset)
    require(
        all(item.get("status") == "PASS" for item in (full, pilot, sources, alignment))
        and full["base_manifest"]["sha256"] == pilot_sha
        and alignment["dataset_sha256"] == pilot_sha
        and full["source_manifest"]["sha256"] == pilot["source_manifest"]["sha256"] == sha256(args.sources)
        and full["general_dataset_revision"] == pilot["general_dataset_revision"] == spec.data["dataset_revision"]
        and full["global_deduplication"] is True and full["benchmark_leakage_checked"] is True,
        "Dataset extension does not match the sealed Experiment D input",
    )
    replay = alignment["step_digests"]
    require(len(replay) == SOURCE_STEP and len(set(replay)) == SOURCE_STEP,
            "Missing original matched pilot prefix certificates")
    verified = set()
    for manifest in (full, pilot):
        for key in ("general_stream", "medical_stream"):
            ref = EvidenceRef.model_validate(manifest[key])
            identity = (ref.path, ref.sha256)
            if identity not in verified:
                require(ref.path.is_absolute() and sha256(ref.path) == ref.sha256,
                        f"Stream checksum failed for {ref.path}")
                verified.add(identity)
    require(not args.output.exists(), "Refusing to replace an alignment certificate")
    steps = certify(
        spec, sources, full, END_STEP, base_manifest=args.pilot_dataset,
        replay=replay, scratch_parent=args.scratch_parent,
    )
    total = END_STEP * 8192
    result = {
        "scope": "delta_aspd_20m_alignment",
        "status": "PASS",
        "source_step": SOURCE_STEP,
        "endpoint_step": END_STEP,
        "dataset_sha256": full_sha,
        "pilot_dataset_sha256": pilot_sha,
        "pilot_alignment_sha256": sha256(args.pilot_alignment),
        "sources_sha256": sha256(args.sources),
        "canonical_policy": spec.data["canonical_text_policy"],
        "native_tokenizer_revisions": sources["revisions"],
        "accepted_anchors": total,
        "accepted_domain_counts": {"general": total - total // 10, "medical": total // 10},
        "step_digests": steps,
    }
    with args.output.open("x") as handle:
        json.dump(result, handle, sort_keys=True, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
