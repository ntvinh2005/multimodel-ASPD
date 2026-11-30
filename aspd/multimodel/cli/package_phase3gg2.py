"""Verify all run seals and export component-level GG2 witnesses."""

import argparse
import gzip
import json
import shutil
from pathlib import Path

from aspd.multimodel.cli.evaluate_temporal_format import jsonl, sealed
from aspd.multimodel.posthoc.artifacts import sha256_file, write_json


def export_graph(root, release):
    result = {}
    final = root / "adjudication-all" / "summary.json"
    if not final.is_file():
        final = root / "adjudication-primary" / "summary.json"
    decision = json.loads(final.read_text())
    for model, layer in (("gemma", 16), ("granite", 22)):
        v_records = list(jsonl(root / f"v-{model}-confirmation" / "records.jsonl"))
        source = list(jsonl(root / f"source-{model}-geometry" / "records.jsonl"))
        edges = []
        for key, data in decision[model].items():
            if key == "q":
                continue
            sample = next(
                r
                for r in v_records
                if r.get("o_id") == int(key) and r["selected"] and r["resolved"]
            )
            nodes = {
                "source": {
                    "layer": layer,
                    "matrix": "v",
                    "bank": "PRE",
                    "index": 1529,
                    "position": sample["source"],
                    "anchor": sample["source_anchor"],
                },
                "receiver": {
                    "layer": layer,
                    "matrix": "o",
                    "bank": "MID",
                    "index": int(key),
                    "position": sample["query"],
                    "anchor": sample["receiver_anchor"],
                },
            }
            edges.append(
                {
                    **nodes,
                    "evidence": "E2",
                    "confirmation": data["v_qualified"],
                    "record": sample["record"],
                    "boundary": "fixed native routing, combined across all heads",
                    "units": "signed receiver coefficient times write norm divided by archive sigma",
                    "stats": data["v_to_o"],
                }
            )
            for index, stats in data["qualified_downstream"].items():
                edges.append(
                    {
                        "source": nodes["receiver"],
                        "receiver": {
                            **nodes["receiver"],
                            "matrix": "mlp_down",
                            "index": int(index),
                        },
                        "evidence": ["E2", "E4"] if stats["qualified"] else ["E1"],
                        "confirmation": stats["qualified"],
                        "record": sample["record"],
                        "units": "signed normalized receiver coefficient",
                        "boundary": "one O-only physical write or its selective restoration; native gated MLP live",
                        "stats": stats,
                    }
                )
            witness = next(
                (
                    r
                    for r in source
                    if r["selected"] and any(x["feature"] == int(key) for x in r.get("o", []))
                ),
                None,
            )
            if witness:
                edges.append(
                    {
                        "source": {
                            "layer": witness["down_layer"],
                            "matrix": "mlp_down",
                            "bank": "MID",
                            "index": 7417,
                            "position": witness["source"],
                            "anchor": witness["source_anchor"],
                        },
                        "receiver": {
                            "layer": layer,
                            "matrix": "v",
                            "bank": "PRE",
                            "index": 1529,
                            "position": witness["source"],
                            "anchor": witness["source_anchor"],
                        },
                        "continuation_o": {
                            **nodes["receiver"],
                            "position": witness["query"],
                            "anchor": witness["receiver_anchor"],
                        },
                        "evidence": "E3",
                        "confirmation": False,
                        "record": witness["record"],
                        "boundary": "live intervening native blocks, fixed-route V-only terminal injection",
                        "units": "signed normalized receiver coefficient",
                        "record_measurements": witness,
                    }
                )
        routing = root / f"q-{model}-confirmation"
        if (routing / "COMPLETE").is_file():
            summary = json.loads((routing / "summary.json").read_text())
            shown = next(
                r
                for r in jsonl(routing / "records.jsonl")
                if r["arm"] == f"top{len(summary['q_order'])}"
            )
            edges.append(
                {
                    "role": "partial routing group",
                    "evidence": "E2 group",
                    "confirmation": decision[model]["q"]["qualified"],
                    "record": shown["record"],
                    "head": shown["head"],
                    "components": [
                        {
                            "layer": shown["layer"],
                            "matrix": "q",
                            "bank": "PRE",
                            "index": f,
                            "position": shown["query"],
                            "anchor": shown["anchor"],
                        }
                        for f in summary["q_order"]
                    ],
                    "witness_active": shown["features"],
                    "stats": decision[model]["q"],
                    "units": "alternate minus selected attention mass",
                }
            )
        parent = root / f"parent-{model}-discovery" / "records.jsonl"
        if parent.is_file():
            for row in list({r["source"]: r for r in jsonl(parent)}.values()):
                layer_o, ident = row["source"].split(".o/")
                edges.append(
                    {
                        "role": "entity message to routing group",
                        "evidence": ["E3", "E4"],
                        "confirmation": False,
                        "record": row["record"],
                        "source": {
                            "layer": int(layer_o[1:]),
                            "matrix": "o",
                            "bank": "MID",
                            "index": int(ident),
                            "position": row["query"],
                            "anchor": row["anchor"],
                        },
                        "receivers": [
                            {
                                "layer": int(row["receiver"].split(".")[0][1:]),
                                "matrix": "q",
                                "bank": "PRE",
                                "index": f,
                                "position": row["query"],
                                "anchor": row["anchor"],
                            }
                            for f in row["q_active"]
                        ],
                        "boundary": "physical O write, live native intermediate blocks and Q group restoration",
                        "record_measurements": row,
                    }
                )
        result[model] = edges
    match = json.loads((root / "semantic-ot" / "matching.json").read_text())
    write_json(
        release / "graph.json",
        {
            "models": result,
            "pairwise_candidates": match["candidate_groups"],
            "verified_functional_supernodes": [],
            "native_token_indexing": "zero-based including special tokens",
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--release", type=Path, required=True)
    args = p.parse_args()
    args.release.mkdir(exist_ok=True)
    for src in sorted(args.runs.iterdir()):
        if not (src / "COMPLETE").is_file():
            continue
        manifest, _ = sealed(src)
        dst = args.release / src.name
        dst.mkdir(exist_ok=True)
        for name in ("manifest.json", "COMPLETE", *manifest["artifacts"]):
            path = src / name
            if name.endswith(".jsonl"):
                with path.open("rb") as fin, (dst / f"{name}.gz").open("wb") as fout:
                    with gzip.GzipFile(fileobj=fout, filename="", mode="wb", mtime=0) as gz:
                        shutil.copyfileobj(fin, gz)
            else:
                shutil.copyfile(path, dst / name)
    export_graph(args.runs, args.release)
    paths = sorted(f for f in args.release.rglob("*") if f.is_file() and f.name != "SHA256SUMS")
    (args.release / "SHA256SUMS").write_text(
        "".join(f"{sha256_file(f)}  {f.relative_to(args.release)}\n" for f in paths)
    )


if __name__ == "__main__":
    main()
