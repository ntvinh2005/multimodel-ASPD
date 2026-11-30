"""Measure archival gate co-firing with a document-marginal baseline."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

GATES = {
    "pre": (1529,),
    "mid": (27, 1117, 4089, 4783, 7417, 7419),
}
PAIRS = (
    ("MID:1117", "MID:7417"),
    ("MID:7417", "PRE:1529"),
    ("MID:7419", "MID:7417"),
    ("MID:7417", "MID:27"),
    ("MID:4089", "MID:4783"),
)
CHECKPOINT = "735cd57374090db7c0145315d01d9f447799a77a37941d66e4bbeafa412b4969"


def checked(path, expected):
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != expected:
            raise ValueError(f"archive input hash mismatch: {path}")
    return path


def read_support(site, path, n, width):
    with np.load(path, allow_pickle=False) as archive:
        pointers = archive["indptr"]
        indices = archive["indices"]
        if tuple(archive["shape"]) != (n, width) or len(pointers) != n + 1:
            raise ValueError(f"unexpected {site} CSR shape")
        counts = np.diff(pointers)
        if (counts < 0).any() or int(counts.sum()) != len(indices):
            raise ValueError(f"invalid {site} CSR row pointers")
        anchor = np.repeat(np.arange(n), counts)
        return {
            f"{site.upper()}:{gate}": np.bincount(anchor[indices == gate], minlength=n) > 0
            for gate in GATES[site]
        }


def summarize(source, target, document, groups, sizes):
    both = source & target
    srcs = np.bincount(document[source], minlength=len(sizes))
    dsts = np.bincount(document[target], minlength=len(sizes))
    expected = np.zeros(len(sizes))
    np.divide(srcs * dsts, sizes, out=expected, where=sizes > 0)
    joint = int(both.sum())
    expected_joint = float(expected.sum())
    by_source_group = defaultdict(int)
    for index in document[both]:
        by_source_group[groups[int(index)]] += 1
    return {
        "source_firings": int(source.sum()),
        "target_firings": int(target.sum()),
        "joint_firings": joint,
        "joint_documents": len(np.unique(document[both])),
        "target_given_source": joint / int(source.sum()) if source.any() else None,
        "pooled_marginal_expected_joint": int(source.sum()) * int(target.sum()) / len(source),
        "document_marginal_expected_joint": expected_joint,
        "document_marginal_enrichment": joint / expected_joint if expected_joint else None,
        "joint_by_source_group": dict(sorted(by_source_group.items())),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    manifest_file = args.archive / "experiment_manifest.json"
    manifest = json.loads(manifest_file.read_text())
    if manifest["checkpoint_manifest_sha256"] != CHECKPOINT or not (
        manifest["natural_gate_only"] and manifest["forced_activations"] == 0
    ):
        raise ValueError("archive does not match the expected frozen natural support contract")
    n = manifest["accepted_evaluation_anchors"]
    with np.load(
        checked(args.archive / "anchors.npz", manifest["anchors_sha256"]), allow_pickle=False
    ) as archive:
        document = archive["document_indices"]
    docs = json.loads(
        checked(args.archive / "documents.json", manifest["documents_sha256"]).read_text()
    )
    if len(document) != n or document.min() < 0 or document.max() >= len(docs):
        raise ValueError("anchor-to-document mapping is invalid")
    groups = [row["source_group"] for row in docs]
    sizes = np.bincount(document, minlength=len(docs))
    support = {}
    hashes = {}
    for site, site_report in manifest["site_reports"].items():
        hashes[site] = site_report["natural_firings_sha256"]
        path = checked(args.archive / f"{site}_natural_firings.npz", hashes[site])
        support.update(read_support(site, path, n, manifest["dictionary_size_per_site"]))
    result = {
        "scope": "Natural gate support from a separate source-document test extraction.",
        "baseline": "Independent position permutations conditional on each document's gate counts.",
        "anchors": n,
        "documents": int(np.count_nonzero(sizes)),
        "slurm_job_id": manifest["slurm_job_id"],
        "split": manifest["selected_split"],
        "dataset_manifest_sha256": manifest["dataset_manifest_sha256"],
        "checkpoint_manifest_sha256": CHECKPOINT,
        "anchor_hash": manifest["anchors_sha256"],
        "site_hashes": hashes,
        "pairs": {
            f"{source}/{target}": summarize(
                support[source], support[target], document, groups, sizes
            )
            for source, target in PAIRS
        },
    }
    with args.output.open("x") as file:
        json.dump(result, file, indent=2)
        file.write("\n")


if __name__ == "__main__":
    main()
