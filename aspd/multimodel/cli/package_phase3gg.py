"""Validate and package the published Phase III-GG runs."""

import argparse
import gzip
import hashlib
import json
import shutil
from pathlib import Path

RUNS = (
    "registration",
    "gg_discovery",
    "gg_discovery-shape",
    "gg_confirmation-shape",
    "gg_n2",
    "n2-gemma",
    "n2-granite",
    "n2-decision",
    "n2-native-gemma",
    "n2-native-granite",
    "matched-color-gemma",
    "matched-color-smol",
    "matched-color-granite",
    "native-pilot-v2-gemma",
    "native-pilot-v2-granite",
    "native-discovery-gemma",
    "native-discovery-granite",
    "native-confirmation-gemma",
    "native-confirmation-granite",
    "frontier-gemma-bf16",
    "frontier-granite-bf16",
    "frontier-lock",
    "frontier-confirm-gemma",
    "frontier-confirm-granite",
    "comparative-smol",
    "joint-discovery",
    "ot-discovery",
    "value-pilot-v2-gemma",
    "value-pilot-v2-granite",
    "value-discovery-gemma",
    "value-discovery-granite",
    "source-reuse-gemma",
    "query-discovery-gemma",
    "query-discovery-granite",
)
SEALED = ("gg_transfer", "gg_confirmation")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(root, release, *, metadata_only=False):
    manifest = root / "manifest.json"
    seal = root / "COMPLETE"
    if seal.read_text().strip() != sha(manifest):
        raise ValueError(f"manifest seal mismatch: {root.name}")
    dst = release / root.name
    dst.mkdir(exist_ok=True)
    shutil.copyfile(manifest, dst / manifest.name)
    shutil.copyfile(seal, dst / seal.name)
    if metadata_only:
        return
    for name, digest in json.loads(manifest.read_text())["artifacts"].items():
        asset = root / name
        if sha(asset) != digest:
            raise ValueError(f"artifact seal mismatch: {asset}")
        if asset.suffix == ".jsonl":
            target = dst / f"{asset.name}.gz"
            with asset.open("rb") as reader, target.open("wb") as out:
                with gzip.GzipFile(filename="", mode="wb", fileobj=out, mtime=0) as writer:
                    shutil.copyfileobj(reader, writer)
        else:
            shutil.copyfile(asset, dst / name)


def write_witnesses(runs, release):
    def records(path):
        return [json.loads(line) for line in path.open()]

    result = {}
    for model in ("gemma", "granite"):
        source = runs / f"frontier-confirm-{model}" / "edges.jsonl"
        native = records(runs / f"native-confirmation-{model}" / "replays.jsonl")
        edges = records(source)
        first = next(r for r in edges if r["kind"] == "early_to_late")
        recipient = first["recipient"]
        prepared = records(runs / "gg_confirmation-shape" / "cohort.jsonl")
        prompt = next(r for r in prepared if r["id"] == recipient)
        exact = prompt["native"][model]
        result[model] = {
            "recipient": recipient,
            "text": prompt["prompt"],
            "answer": prompt["answer"],
            "query": exact["receiver"],
            "native_spans": exact["spans"],
            "aligned_anchors": prompt["shared_source_text_anchors"],
            "native_frontier": [
                r for r in edges if r["recipient"] == recipient and r["kind"] != "source_key"
            ],
            "native_receiver_replays": [r for r in native if r["recipient"] == recipient],
            "scope": "Same-context witnesses of individually applied interventions",
            "units": {
                "route": "alternate-minus-selected attention mass change",
                "head_l2": "Euclidean norm on native pre-O head message",
                "mlp_l2": "Euclidean norm on native MLP output",
                "margin": "next-token natural log-probability difference",
            },
        }
    (release / "same-context-witnesses.json").write_text(json.dumps(result, indent=2) + "\n")


def write_graph(runs, release):
    edges = []
    for model in ("gemma", "granite"):
        for row in json.loads((runs / f"frontier-confirm-{model}" / "summary.json").read_text()):
            if row["kind"] == "source_key":
                continue
            layer, head = row["parent"]
            target_layer, target_head = row["reader"]
            edges.append(
                {
                    "model": model,
                    "source": f"L{layer}H{head}:message_at_continuation",
                    "destination": f"L{target_layer}H{target_head}:Q_at_continuation",
                    "source_origin": "continuation entity span"
                    if row["kind"] == "entity_to_early"
                    else "early head at continuation",
                    "evidence": ["E3", "E4"],
                    "weights": row["measures"],
                    "units": "route quantities use alternate-minus-selected attention mass",
                    "boundary": "between-operations native stack live",
                }
            )
    matching = json.loads((runs / "ot-discovery" / "matching.json").read_text())
    out = {
        "native_edges": edges,
        "qualified_aspd_supernodes": [],
        "candidate_aspd_groups": matching["complete_linkage_groups"],
        "evidence_note": "ASPD groups are OT-only discovery nominations",
    }
    (release / "graph.json").write_text(json.dumps(out, indent=2) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", required=True, type=Path)
    ap.add_argument("--release", required=True, type=Path)
    args = ap.parse_args()
    args.release.mkdir(exist_ok=True)
    for run in RUNS:
        source = args.runs / run
        if (source / "COMPLETE").is_file():
            verify(source, args.release)
    for run in SEALED:
        verify(args.runs / run, args.release, metadata_only=True)
    shutil.copyfile(
        args.runs / "native-confirmation-rule.json",
        args.release / "native-confirmation-rule.json",
    )
    write_witnesses(args.runs, args.release)
    write_graph(args.runs, args.release)
    checksums = [
        f"{sha(path)}  {path.relative_to(args.release)}"
        for path in sorted(args.release.rglob("*"))
        if path.is_file() and path.name != "SHA256SUMS"
    ]
    (args.release / "SHA256SUMS").write_text("\n".join(checksums) + "\n")


if __name__ == "__main__":
    main()
