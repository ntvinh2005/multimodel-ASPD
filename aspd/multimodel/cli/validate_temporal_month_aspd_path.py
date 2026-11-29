"""Test the scope of frozen ASPD V-to-O paths inside a native receiver MLP."""

from __future__ import annotations

import argparse
import hashlib
import resource
import time
from collections import defaultdict
from pathlib import Path

import torch

from aspd.multimodel.cli.evaluate_aspd_v3_negation import backend_options
from aspd.multimodel.cli.evaluate_temporal_format import jsonl, seal, sealed
from aspd.multimodel.cli.prepare_aspd_v3_induction import _write_jsonl
from aspd.multimodel.cli.prepare_aspd_v3_negation import read_contract
from aspd.multimodel.cli.summarize_temporal_month import (
    aspd_data,
    independent_summary,
    pair_rows,
    screen_values,
)
from aspd.multimodel.posthoc.artifacts import write_json
from aspd.multimodel.posthoc.ids import ComponentId
from aspd.multimodel.posthoc.v31_backend import V31CheckpointBackend
from aspd.multimodel.v3.temporal_aspd_receiver_paths import replay_output_component


def nominations(discovery, table):
    options = screen_values(list(pair_rows(discovery, table)))
    by_pair = defaultdict(set)
    for row in options:
        by_pair[row["source"], row["target"]].add(row["format"])
    # A two-format path is the strongest test of the proposed shared local operation.
    return sorted(pair for pair, formats in by_pair.items() if set(formats) == {"day_first", "iso"})


def cases(backend, evidence, native_coords, anchors, table):
    for row in evidence:
        model, layer = row["model"], row["layer"]
        source_model = backend.source_model(model)
        out = ComponentId.from_key(row["target"])
        factors = backend.factors(model)
        write = factors[out.matrix][0][out.feature]
        delta_out = row["delta_e"] * write
        amplitude = float(delta_out.norm())
        seed = int(
            hashlib.sha256(f"{row['source_anchor']}/{out.key}".encode()).hexdigest()[:12], 16
        )
        generator = torch.Generator(device=write.device).manual_seed(seed)
        noise = torch.randn(write.shape, device=write.device, generator=generator)
        directions = torch.stack(
            [
                torch.zeros_like(write),
                0.5 * delta_out,
                delta_out,
                noise * (amplitude / noise.norm()),
            ]
        )
        arm_labels = ("identity", "half", "edge_removed", "matched_norm")
        smooth = replay_output_component(
            source_model,
            native_coords[model][row["example"]]["native_tokens"],
            layer,
            row["target_position"]["token_index"],
            directions,
            device=backend.device,
        )
        if any(not torch.equal(v[0], v[1]) for v in smooth.values()):
            raise ValueError("isolated ASPD receiver clean arm failed")
        receiver = anchors[row["target_anchor"]]
        target_support = set(receiver["support"]["mid"]["active_gate_ids"])
        for target in table.values():
            if (target["model"], target["layer"]) != (model, layer) or target[
                "matrix"
            ] not in smooth:
                continue
            endpoint = ComponentId.from_key(target["id"])
            v = factors[endpoint.matrix][1][endpoint.feature]
            gate = endpoint.feature in target_support
            clean = float(smooth[target["matrix"]][0].dot(v)) if gate else 0.0
            # Take the inner product of the internal displacement in FP32.
            changes = (
                (smooth[target["matrix"]][1:] - smooth[target["matrix"]][0]) @ v
                if gate
                else torch.zeros(len(arm_labels), device=backend.device)
            )
            for i, label in enumerate(arm_labels):
                change = float(changes[i])
                yield {
                    **row,
                    "mlp": endpoint.key,
                    "target_active": gate,
                    "arm": label,
                    "e_mlp_clean": clean,
                    "delta_e_mlp": change,
                    "normalized_mlp": abs(change) * target["write_norm"] / target["sigma"],
                    "applied_o_write_norm": float(
                        (smooth["attn"][i + 1] - smooth["attn"][0]).norm()
                    ),
                }


def aggregate(rows):
    keyed = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        key = (row["source"], row["target"], row["mlp"], row["format"])
        keyed[key][row["source_anchor"], row["target_anchor"]][row["arm"]] = row
    result = []
    for key, matched in sorted(keyed.items()):
        supported = [
            a
            for a in matched.values()
            if a["edge_removed"]["joint_active"] and a["edge_removed"]["target_active"]
        ]
        result.append(
            {
                **dict(zip(("v", "o", "mlp", "format"), key, strict=True)),
                "supported_groups": len({r["edge_removed"]["group"] for r in supported}),
                "tested_positions": len(matched),
                "all_signed": independent_summary(
                    (r["edge_removed"]["group"], r["edge_removed"]["delta_e_mlp"])
                    for r in matched.values()
                ),
                "conditional_signed": independent_summary(
                    (r["edge_removed"]["group"], r["edge_removed"]["delta_e_mlp"])
                    for r in supported
                ),
                "conditional_normalized": independent_summary(
                    (r["edge_removed"]["group"], r["edge_removed"]["normalized_mlp"])
                    for r in supported
                ),
                "paired_normalized_minus_control": independent_summary(
                    (
                        r["edge_removed"]["group"],
                        r["edge_removed"]["normalized_mlp"] - r["matched_norm"]["normalized_mlp"],
                    )
                    for r in supported
                ),
            }
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "discovery", "confirmation", "native", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    start = time.monotonic()
    discovery, digest, table, _, _ = aspd_data(args.discovery)
    confirmed, digest_c, table_c, positions, _ = aspd_data(args.confirmation)
    if confirmed["cohortSha256"] != digest or table != table_c:
        raise ValueError("incorrect confirmation cohort")
    table = {row["id"]: row for row in table}
    selected = nominations(args.discovery, table)
    evidence = [
        r
        for r in pair_rows(args.confirmation, table)
        if "month" in r["roles"] and (r["source"], r["target"]) in selected
    ]
    coords = {}
    for model in {r["model"] for r in evidence}:
        native = args.native.with_name(args.native.name + "-" + model)
        _, seal_sha = sealed(native)
        if seal_sha != confirmed["nativeSha256"][model]:
            raise ValueError("ASPD path uses incompatible native trace")
        coords[model] = {r["id"]: r for r in jsonl(native / "coordinates.jsonl")}
    args.output.mkdir(exist_ok=False)
    rows = []
    if evidence:
        _, ref = read_contract(args.config)
        backend = V31CheckpointBackend(backend_options(ref), work_dir=args.output / "backend")
        try:
            rows = list(
                cases(backend, evidence, coords, {r["anchor_id"]: r for r in positions}, table)
            )
        finally:
            backend.close()
    write_json(
        args.output / "summary.json",
        {
            "nominations": selected,
            "executed": len(evidence),
            "results": aggregate(rows),
        },
    )
    _write_jsonl(args.output / "paths.jsonl", rows)
    seal(
        args.output,
        {
            "discoverySha256": digest,
            "confirmationSha256": digest_c,
            "checkpointSha256": discovery["checkpointSha256"],
            "analysis": "mixed-native-aspd-within-layer-frozen-boundary",
            "elapsed_seconds": time.monotonic() - start,
            "peak_gpu_bytes": torch.cuda.max_memory_reserved(),
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        },
        ["summary.json", "paths.jsonl"],
    )


if __name__ == "__main__":
    main()
