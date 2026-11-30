"""Test frozen source interventions with textual and numeric retrieval readouts."""

from __future__ import annotations

import argparse
import resource
import time
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

from aspd.multimodel.cli.evaluate_temporal_convergence import (
    HEADS,
    arm_donors,
    capture,
    corridor,
    fraction,
)
from aspd.multimodel.cli.evaluate_temporal_format import jsonl, seal, sealed
from aspd.multimodel.cli.prepare_aspd_v3_induction import _write_jsonl
from aspd.multimodel.cli.prepare_aspd_v3_negation import load_tokenizer_contract, read_contract
from aspd.multimodel.cli.summarize_temporal_month import independent_summary
from aspd.multimodel.posthoc.artifacts import sha256_file, write_json
from aspd.multimodel.v3.models import load_frozen_v3_model
from aspd.multimodel.v3.temporal_receiver_paths import replay_receiver_layer

ARMS = ("identity", "within_changed", "cross_changed", "cross_same", "matched_norm")


@torch.no_grad()
def patched_margins(unit, rec, layer, head, patches, device):
    """Force the exact native answer tokens after a receiver-only message edit."""
    attn = unit.text_backbone.layers[layer].self_attn
    q = rec["positions"]["query"]
    slot = slice(head * attn.head_dim, (head + 1) * attn.head_dim)

    def edit(_m, inputs):
        x = inputs[0].clone()
        x[:, q, slot] += patches.to(x.device)
        return (x, *inputs[1:])

    answers = []
    with ExitStack() as hooks:
        hooks.callback(attn.o_proj.register_forward_pre_hook(edit).remove)
        for continuation in rec["answers"]:
            data = (
                torch.tensor([rec["ids"] + continuation[:-1]], device=device)
                .expand(len(patches), -1)
                .contiguous()
            )
            z = unit.forward_model(
                input_ids=data, use_cache=False, logits_to_keep=len(continuation), return_dict=True
            ).logits.float()
            answers.append(
                z.log_softmax(-1)[:, range(len(continuation)), continuation].sum(-1).cpu()
            )
    return answers[0] - answers[1]


def evaluate(unit, prepared, confirmation, model, device):
    layer, head = HEADS[model]
    from_discovery_site = layer - 1
    rows = list(jsonl(prepared / "heldout.jsonl"))
    groups = defaultdict(dict)
    for r in rows:
        groups[r["group"]][r["role"], r["format"], r["label"]] = r
    with np.load(confirmation / "vectors.npz") as copied:
        states = {
            key: torch.from_numpy(v.copy())
            for key, v in zip(
                copied["examples"], copied["states"][:, from_discovery_site, 1], strict=True
            )
        }
    # One deterministic third of the 24 matched groups. No confirm outcomes are used.
    for group, index in sorted(groups.items())[::3]:
        cache = {}
        for role, fmt, label in index:
            if role in ("date", "numeric_answer"):
                r = index[role, fmt, label]
                cache[r["id"]] = capture(unit, r["models"][model], layer, head, device)[0]
        for role, fmt, label in index:
            if role not in ("date", "numeric_answer"):
                continue
            row = index[role, fmt, label]
            core = index["date", fmt, label]
            rec = row["models"][model]
            baseline = cache[row["id"]]
            target = cache[index[role, fmt, row["foil"]]["id"]]
            donor = arm_donors(core, index, lambda r: states[r["id"]])
            delta = torch.stack([donor[a] for a in ARMS])
            v, _ = corridor(unit, rec, from_discovery_site, layer, head, delta.to(device), device)
            changes = (v[1:] - v[0]).transpose(1, 2) @ baseline["mass"]
            observed = replay_receiver_layer(
                unit,
                rec["ids"],
                layer,
                head,
                rec["positions"]["query"],
                list(changes.to(device)),
                device=device,
                use_deltas=True,
            )
            mlp = (
                observed["mlp_write_before"][1 : len(ARMS) + 1] - observed["mlp_write_before"][0]
            ).cpu()
            answer = patched_margins(unit, rec, layer, head, changes, device)
            if float(changes[0].abs().max()) > 1e-5 or float(mlp[0].abs().max()) > 1e-5:
                raise ValueError("alternate answer clean reconstruction exceeded tolerance")
            axis = (
                target["message"] * (baseline["mass"].sum() / target["mass"].sum().clamp_min(1e-12))
                - baseline["message"]
            )
            for i, arm in enumerate(ARMS):
                yield {
                    "group": group,
                    "example": row["id"],
                    "format": fmt,
                    "style": row["answer_style"],
                    "arm": arm,
                    "anchor": row["anchors"]["query"],
                    "source_anchor": row["anchors"]["month_end"],
                    "source_layer": from_discovery_site,
                    "head_layer": layer,
                    "head": head,
                    "source_position": rec["source"],
                    "receiver_position": rec["positions"]["query"],
                    "correct_foil_margin": float(answer[i]),
                    "margin_gain_toward_donor": float(answer[0] - answer[i]),
                    "message_fraction": fraction(changes[i], axis),
                    "mlp_fraction": fraction(mlp[i], target["mlp_write"] - baseline["mlp_write"]),
                }


def summarize(rows):
    result = defaultdict(dict)
    for r in rows:
        result[r["format"], r["style"], r["group"], r["example"]][r["arm"]] = r
    cells = defaultdict(list)
    for (fmt, style, group, _), available in result.items():
        for field in ("margin_gain_toward_donor", "message_fraction", "mlp_fraction"):
            for control in ("within_changed", "cross_same", "matched_norm"):
                a, b = (available[k][field] for k in ("cross_changed", control))
                if a is not None and b is not None:
                    cells[fmt, style, field, control].append((group, a - b))
    return [
        {
            **dict(zip(("format", "style", "readout", "control"), k, strict=True)),
            **independent_summary(v),
        }
        for k, v in sorted(cells.items())
    ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "prepared", "confirmation", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    a = p.parse_args()
    start = time.monotonic()
    prep, sha = sealed(a.prepared)
    info, prior = sealed(a.confirmation)
    if info["preparedSha"] != sha or info["split"] != "heldout":
        raise ValueError("incompatible receiver replay inputs")
    model = info["model"]
    _, ref = read_contract(a.config)
    registry, _ = load_tokenizer_contract(ref)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    unit = load_frozen_v3_model(registry[model], "cuda:0", local_files_only=True)
    if unit.provenance["revision"] != prep["models"][model]["revision"]:
        raise ValueError("native weight mismatch")
    unit.forward_model.float().config._attn_implementation = "eager"
    rows = list(evaluate(unit, a.prepared, a.confirmation, model, "cuda:0"))
    a.output.mkdir(exist_ok=False)
    _write_jsonl(a.output / "interventions.jsonl", rows)
    write_json(a.output / "summary.json", summarize(rows))
    seal(
        a.output,
        {
            "model": model,
            "preparedSha": sha,
            "confirmationSha": prior,
            "seconds": time.monotonic() - start,
            "rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "gpu_reserved_bytes": torch.cuda.max_memory_reserved(),
            "driverSha256": sha256_file(Path(__file__)),
        },
        ["interventions.jsonl", "summary.json"],
    )


if __name__ == "__main__":
    main()
