"""Seal presentation graphs and exact GG3 witnesses from measured records."""

import argparse
import gzip
import json
import shutil
from pathlib import Path

from aspd.multimodel.cli.evaluate_temporal_format import jsonl, sealed
from aspd.multimodel.posthoc.artifacts import sha256_file, write_json

GG2_SHA = "34fee158be8b1d33cec1dddbfcf522c2f9d79b11"
GG2_ASSETS = Path("docs/multimodel/results/aspd_v31_phase_iii_gg2_assets")
LAYERS = {"gemma": (15, 16, 5801), "granite": (20, 22, 3821)}


def node(layer, matrix, bank, index, pos, anchor):
    return {
        "layer": layer,
        "matrix": matrix,
        "bank": bank,
        "index": index,
        "position": pos,
        "anchor": anchor,
    }


def measured(root, names):
    for name in names:
        if (root / name / "COMPLETE").is_file():
            sealed(root / name)
            return list(jsonl(root / name / "records.jsonl")), name
    return [], None


def prior_witnesses():
    def rows(path):
        with gzip.open(path, "rt") as f:
            return [json.loads(line) for line in f]

    prep = {r["id"]: r for r in rows(GG2_ASSETS / "confirmation" / "cohort.jsonl.gz")}
    confirmed = []
    for model, layer, o_id, down_id in (
        ("gemma", 16, 5811, 5811),
        ("gemma", 16, 1261, 1261),
        ("gemma", 16, 5801, None),
        ("granite", 22, 3821, None),
    ):
        measured = rows(GG2_ASSETS / f"v-{model}-confirmation" / "records.jsonl.gz")
        sample = next(
            r
            for r in measured
            if r.get("o_id") == o_id
            and r.get("resolved")
            and r["selected"]
            and (down_id is None or any(x["id"] == down_id for x in r["down"]))
        )
        indicator = next((d for d in sample["down"] if d["id"] == down_id), None)
        chain = [
            node(layer, "v", "PRE", 1529, sample["source"], sample["source_anchor"]),
            node(layer, "o", "MID", o_id, sample["query"], sample["receiver_anchor"]),
        ]
        if indicator is not None:
            chain.append(
                node(layer, "mlp_down", "MID", down_id, sample["query"], sample["receiver_anchor"])
            )
        confirmed.append(
            {
                "model": model,
                "path": "GG2 independently confirmed replay",
                "revision": GG2_SHA,
                "text": prep[sample["record"]]["prompt"],
                "node_chain": chain,
                "measurement": {k: v for k, v in sample.items() if k != "down"},
                "mlp_readout": indicator,
                "explanation": "conditional physical V-to-O edge in a fixed-routing intervention; if shown, a separate O-only and restoration arm measures the downstream projection",
                "limit": "This reproduces a particular local causal readout. No month semantics or native routing function follows from the fixed-route edge.",
            }
        )
    return confirmed


def make_graph(runs, release, discovery, confirmation):
    prior = json.loads((GG2_ASSETS / "graph.json").read_text())
    match = json.loads((GG2_ASSETS / "semantic-ot" / "matching.json").read_text())
    current = {}
    if (runs / "final-adjudication" / "COMPLETE").is_file():
        sealed(runs / "final-adjudication")
        current = json.loads((runs / "final-adjudication" / "summary.json").read_text())
    nom = (
        json.loads((runs / "nomination" / "summary.json").read_text())
        if (runs / "nomination" / "summary.json").exists()
        else {}
    )
    prompts = {
        r["id"]: r for cohort in (confirmation, discovery) for r in jsonl(cohort / "cohort.jsonl")
    }
    examples = prior_witnesses()
    output = {}
    for model, (parent, target, receiver) in LAYERS.items():
        graph = {"prior_gg2_evidence": prior["models"][model], "new": []}
        rows, path = measured(runs, [f"staged-{model}-confirmation", f"staged-{model}-discovery"])
        statistics = (
            current.get(f"{model}:staged")
            if path and path.endswith("confirmation")
            else nom.get(f"{model}:staged")
        )
        if rows and statistics:
            for k, value in statistics.items():
                if k == "upstream":
                    continue
                for r in rows:
                    measure = next(
                        (o for o in r.get("o", []) if o["id"] == int(k) and o["supported"]), None
                    )
                    if measure is None or r.get("peer_parent") is None:
                        continue
                    witness = {
                        "model": model,
                        "path": path,
                        "text": prompts[r["id"]]["prompt"],
                        "node_chain": [
                            node(parent, "mlp_down", "MID", 7417, r["source"], r["source_anchor"]),
                            node(target, "v", "PRE", 1529, r["source"], r["source_anchor"]),
                            node(target, "o", "MID", int(k), r["query"], r["receiver_anchor"]),
                        ],
                        "measurement": r,
                        "exact_source_receiver": measure,
                        "explanation": "one upstream Down write edited across live native blocks; then only the measured V change enters the fixed O receiver. With the upstream edit still applied, restoring the staged V message recreates the clean O input.",
                        "limit": "E3 source corridor may include other native computations; fixed-route transfer does not identify month identity.",
                    }
                    examples.append(witness)
                    graph["new"].append(
                        {
                            "id": f"staged-{k}",
                            "evidence": ["E3", "E2", "E4"],
                            "confirmed": value["qualified"] and path.endswith("confirmation"),
                            "statistics": value,
                            "witness": len(examples) - 1,
                        }
                    )
                    break
        rows, path = measured(
            runs, [f"downstream-{model}-confirmation", f"downstream-{model}-discovery"]
        )
        stats = (
            current.get(f"{model}:downstream")
            if path and path.endswith("confirmation")
            else nom.get(f"{model}:downstream")
        )
        if rows and stats:
            shown = {
                f"{r['matrix']}/{r['id']}": r
                for r in stats.values()
                if r["qualified"] or (path and path.endswith("confirmation"))
            }
            for k, v in shown.items():
                for r in rows:
                    data = next(
                        (
                            x
                            for x in r.get("readouts", [])
                            if f"{x['matrix']}/{x['id']}" == k
                            and abs(x["effect"]) > 10 * x["floor"]
                        ),
                        None,
                    )
                    if data is None:
                        continue
                    examples.append(
                        {
                            "model": model,
                            "path": path,
                            "text": prompts[r["id"]]["prompt"],
                            "node_chain": [
                                node(target, "v", "PRE", 1529, r["source"], r["source_anchor"]),
                                node(
                                    target, "o", "MID", receiver, r["query"], r["receiver_anchor"]
                                ),
                                node(
                                    target,
                                    data["matrix"],
                                    "MID",
                                    data["id"],
                                    r["query"],
                                    r["receiver_anchor"],
                                ),
                            ],
                            "exact_readout": data,
                            "condition": {a: b for a, b in r.items() if a != "readouts"},
                            "explanation": "one O contribution in the native residual/gated MLP was separately edited; O restoration keeps the V intervention in place.",
                            "limit": "this identifies a receiving projection and selective attenuation, not a semantic function or a direct Gate-to-Down link.",
                        }
                    )
                    graph["new"].append(
                        {
                            "id": k,
                            "evidence": ["E2", "E4"] if v["qualified"] else ["E1"],
                            "confirmed": v["qualified"] and path.endswith("confirmation"),
                            "statistics": v,
                            "witness": len(examples) - 1,
                        }
                    )
                    break
        rows, path = measured(
            runs, [f"functional-{model}-confirmation", f"functional-{model}-discovery"]
        )
        for r in rows:
            if r.get("contrast") == "month" and r.get("fraction") is not None:
                examples.append(
                    {
                        "model": model,
                        "path": path,
                        "text": prompts[r["id"]]["prompt"],
                        "node_chain": [
                            node(target, "v", "PRE", 1529, r["source"], r["source_anchor"]),
                            node(target, "o", "MID", receiver, r["query"], r["receiver_anchor"]),
                        ],
                        "measurement": r,
                        "explanation": "surgical donor month at its native source position, only one V write passed through recipient's fixed routing",
                        "limit": "a single example does not qualify a month identity carrier; use family-level control comparisons.",
                    }
                )
                break
        rows, path = measured(runs, [f"parent-{model}-confirmation"])
        if rows:
            p = rows[0]
            graph["new"].append(
                {
                    "id": "query-parent",
                    "evidence": ["E3", "E4"],
                    "confirmed": json.loads((runs / path / "summary.json").read_text())[
                        p["source"].split("/")[-1]
                    ]["qualified"],
                    "witness_record": p,
                    "raw": path,
                }
            )
        output[model] = graph
    write_json(
        release / "graph.json",
        {
            "models": output,
            "same_exact_anchor_required": True,
            "prior_revision": GG2_SHA,
            "candidate_groups_from_original_ot": match["candidate_groups"],
            "support_audit": match["confirmation_support"],
            "verified_functional_supernodes": [],
            "g8": current.get("g8_pair"),
        },
    )
    upstream, _ = measured(runs, ["staged-granite-confirmation"])
    downstream, _ = measured(runs, ["downstream-granite-confirmation"])
    matched = {
        (r["id"], r["source_anchor"], r["receiver_anchor"]): r
        for r in downstream
        if any(
            y["matrix"] == "mlp_down" and y["id"] == 6850 and abs(y["effect"]) > 10 * y["floor"]
            for y in r.get("readouts", [])
        )
    }
    for row in upstream:
        key = (row["id"], row["source_anchor"], row["receiver_anchor"])
        if key not in matched or not any(
            x["id"] == 3821 and x["supported"] for x in row.get("o", [])
        ):
            continue
        other = matched[key]
        selected_down = next(
            x for x in other["readouts"] if x["matrix"] == "mlp_down" and x["id"] == 6850
        )
        examples.append(
            {
                "model": "granite",
                "path": "two verified experiments at the same exact anchors",
                "text": prompts[row["id"]]["prompt"],
                "node_chain": [
                    node(20, "mlp_down", "MID", 7417, row["source"], row["source_anchor"]),
                    node(22, "v", "PRE", 1529, row["source"], row["source_anchor"]),
                    node(22, "o", "MID", 3821, row["query"], row["receiver_anchor"]),
                    node(22, "mlp_down", "MID", 6850, row["query"], row["receiver_anchor"]),
                ],
                "staged_down_to_o": row,
                "o_to_down": selected_down,
                "explanation": "The upstream staged Down-to-O test and separate O-to-Down test used this same prompt, source and continuation tokens.",
                "limit": "The terminal Down response to the original L20 Down removal was not measured as a single uninterrupted intervention.",
            }
        )
        break
    write_json(release / "witnesses.json", examples)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("runs", "release", "discovery", "confirmation"):
        p.add_argument(f"--{k}", type=Path, required=True)
    a = p.parse_args()
    a.release.mkdir(exist_ok=True)
    for src in sorted(a.runs.iterdir()):
        if not (src / "COMPLETE").is_file():
            continue
        metadata, _ = sealed(src)
        dst = a.release / src.name
        dst.mkdir(exist_ok=True)
        for name in ("COMPLETE", "manifest.json", *metadata["artifacts"]):
            if name.endswith(".jsonl"):
                with (src / name).open("rb") as fin, (dst / f"{name}.gz").open("wb") as fout:
                    with gzip.GzipFile(fileobj=fout, filename="", mode="wb", mtime=0) as zipped:
                        shutil.copyfileobj(fin, zipped)
            else:
                shutil.copyfile(src / name, dst / name)
    make_graph(a.runs, a.release, a.discovery, a.confirmation)
    paths = sorted(f for f in a.release.rglob("*") if f.is_file() and f.name != "SHA256SUMS")
    (a.release / "SHA256SUMS").write_text(
        "".join(f"{sha256_file(f)}  {f.relative_to(a.release)}\n" for f in paths)
    )


if __name__ == "__main__":
    main()
