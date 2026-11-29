"""Test native MLP propagation inside a fixed attention-receiver boundary."""

from __future__ import annotations

import argparse
import hashlib
import resource
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from aspd.multimodel.cli.evaluate_temporal_format import jsonl, paired_ci, seal, sealed
from aspd.multimodel.cli.prepare_aspd_v3_induction import _write_jsonl
from aspd.multimodel.cli.prepare_aspd_v3_negation import load_tokenizer_contract, read_contract
from aspd.multimodel.posthoc.artifacts import write_json
from aspd.multimodel.v3.models import load_frozen_v3_model
from aspd.multimodel.v3.temporal_receiver_paths import replay_receiver_layer

READOUTS = (
    "attention_write",
    "gate_projection",
    "up_projection",
    "mlp_write_before",
    "layer_write",
)
DONOR = ("same_format_changed_month", "cross_format_changed_month", "cross_format_same_month")
ARMS = (
    "identity",
    "month_zero",
    "day_zero",
    "year_zero",
    "irrelevant_zero",
    "norm_control",
    *DONOR,
)


def response_records(unit, coord, effects, device):
    first = effects[0]
    layer, head, position = (first[k] for k in ("layer", "head", "receiver_index"))
    relevant = {a["arm"]: a for a in effects}
    arms = [a for a in ARMS if a in relevant]
    vectors = [torch.as_tensor(relevant[k]["native_receiver_delta"], device=device) for k in arms]
    same = relevant.get("cross_format_changed_month")
    if same:
        index = arms.index("cross_format_changed_month")
        generator = torch.Generator(device=device)
        seed = int(hashlib.sha256(coord["id"].encode()).hexdigest()[:12], 16)
        random = torch.randn(
            vectors[index].shape, generator=generator.manual_seed(seed), device=device
        )
        vectors.append(random * (vectors[index].norm() / random.norm()))
        copied = {**same, "arm": "donor_norm_control", "donor": None}
        relevant[copied["arm"]] = copied
        arms.append(copied["arm"])
    capture = replay_receiver_layer(
        unit, coord["native_tokens"], layer, head, position, vectors, device=device, use_deltas=True
    )
    n = len(arms)
    book = {name: capture[name][1 : n + 1] - capture[name][0] for name in READOUTS}
    restored = capture["layer_write"][1 + n :] - capture["layer_write"][0]
    if not torch.equal(
        capture["mlp_write_after"][1 + n :], capture["mlp_write_before"][:1].expand(n, -1)
    ):
        raise ValueError("requested native MLP restoration did not hold the clean write")
    if any(bool((value[0] != 0).any()) for value in book.values()):
        raise ValueError("isolated no-intervention row did not reproduce the clean layer")
    native_head_change = (
        capture["receiver_input_after"][1 : n + 1] - capture["receiver_input_before"][1 : n + 1]
    )
    group, fmt, suffix = (first[k] for k in ("group", "format", "suffix"))
    standard = (
        arms.index("same_format_changed_month") if "same_format_changed_month" in arms else None
    )
    for j, arm in enumerate(arms):
        evidence = relevant[arm]
        record = {
            "example": coord["id"],
            "group": group,
            "format": fmt,
            "suffix": suffix,
            "layer": layer,
            "head": head,
            "receiver_index": position,
            "destination": first["destination"],
            "selectors": sorted({e["selector"] for e in effects}),
            "arm": arm,
            "donor": evidence["donor"],
            "source_indices": evidence["source_indices"],
            "query_anchor": coord["anchors"]["query"] if first["destination"] == "query" else None,
            "native_head_change_l2": float(native_head_change[j].norm()),
            "restored_layer_change_l2": float(restored[j].norm()),
            "mlp_restore_difference_l2": float((restored[j] - book["layer_write"][j]).norm()),
            "readouts": {},
        }
        for name, delta in book.items():
            baseline = capture[name][0]
            index = int(delta[j].abs().argmax())
            direction = delta[standard] if standard is not None else None
            norm = float(direction.norm()) if direction is not None else 0.0
            record["readouts"][name] = {
                "clean_l2": float(baseline.norm()),
                "change_l2": float(delta[j].norm()),
                "max_signed_change": float(delta[j, index]),
                "max_change_dimension": index,
                "signed_projection_on_same_format_month_change": (
                    float(delta[j].dot(direction) / norm) if norm > 0 else None
                ),
                "cosine_to_same_format_month_change": (
                    float(delta[j].dot(direction) / (norm * delta[j].norm()))
                    if norm > 0 and float(delta[j].norm()) > 0
                    else None
                ),
            }
        yield record


def aggregate(rows):
    comparisons = defaultdict(lambda: defaultdict(list))
    for row in rows:
        for label, evidence in row["readouts"].items():
            metrics = {
                "change_l2": evidence["change_l2"],
                "month_projection": evidence["signed_projection_on_same_format_month_change"],
            }
            if label == "layer_write":
                metrics["restoration_difference_l2"] = row["mlp_restore_difference_l2"]
            ident = ("format", "suffix", "layer", "head", "destination", "arm")
            for metric, value in metrics.items():
                if value is None:
                    continue
                key = (*[row[x] for x in ident], label, metric)
                comparisons[key][row["group"]].append(value)
    fields = ("format", "suffix", "layer", "head", "destination", "arm", "readout", "metric")
    return [
        {**dict(zip(fields, k, strict=True)), **paired_ci([np.mean(g) for g in groups.values()])}
        for k, groups in sorted(comparisons.items())
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("native", "config", "output"):
        parser.add_argument("--" + field, required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    start = time.monotonic()
    native, digest = sealed(args.native)
    model = native["model"]
    _, ref = read_contract(args.config)
    registry, _ = load_tokenizer_contract(ref)
    unit = load_frozen_v3_model(registry[model], args.device, local_files_only=True)
    if native["models"]["revision"] != unit.provenance["revision"]:
        raise ValueError("receiver replay native weights differ from the original trace")
    unit.forward_model.config._attn_implementation = "eager"
    coords = {x["id"]: x for x in jsonl(args.native / "coordinates.jsonl")}
    effects = defaultdict(list)
    for e in jsonl(args.native / "interventions.jsonl"):
        if e["arm"] in ARMS:
            key = (e["example"], e["layer"], e["head"], e["receiver_index"])
            effects[key].append(e)
    rows = []
    for key, group in effects.items():
        rows.extend(response_records(unit, coords[key[0]], group, args.device))
    args.output.mkdir(exist_ok=False)
    _write_jsonl(args.output / "receivers.jsonl", rows)
    write_json(args.output / "summary.json", aggregate(rows))
    seal(
        args.output,
        {
            **{
                k: native[k]
                for k in ("dataset", "model", "split", "preparedSha256", "checkpointSha256")
            },
            "nativeTraceSha256": digest,
            "examples": len(coords),
            "receiverCases": len(effects),
            "elapsed_seconds": time.monotonic() - start,
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "peak_gpu_bytes": torch.cuda.max_memory_reserved(),
        },
        ["summary.json", "receivers.jsonl"],
    )


if __name__ == "__main__":
    main()
