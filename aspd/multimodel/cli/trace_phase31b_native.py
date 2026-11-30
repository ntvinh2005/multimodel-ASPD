"""Benchmark a confirmed temporal task's native retrieval mechanisms."""

from __future__ import annotations

import argparse
import resource
import time
from collections import Counter
from pathlib import Path

import torch

from aspd.multimodel.cli.evaluate_phase31b_temporal import DATASET, chat, reference
from aspd.multimodel.cli.evaluate_temporal_format import jsonl, seal, sealed
from aspd.multimodel.cli.prepare_aspd_v3_induction import _write_jsonl
from aspd.multimodel.posthoc.artifacts import sha256_file, write_json
from aspd.multimodel.v3 import phase31b_native as n
from aspd.multimodel.v3.induction import MODEL_ORDER
from aspd.multimodel.v3.models import load_frozen_v3_model

HISTORICAL = {"gemma": (22, 1), "smol": (21, 2), "granite": (33, 27)}


def admission(prepared, confirmation):
    prep, prep_sha = sealed(prepared)
    con, con_sha = sealed(confirmation)
    primary = con["decision"]["primary_task"]
    if (
        prep["dataset"] != DATASET
        or con["dataset"] != DATASET
        or prep["split"] != "discovery"
        or con["split"] != "confirmation"
        or con["phase31bDesignSha256"] != prep["phase31bDesignSha256"]
        or primary is None
        or con["decision"]["discovery_primary_task"] != primary
    ):
        raise ValueError("native measurement requires an independently qualified common task")
    return prep, prep_sha, con_sha, con["decision"]["confirm_tasks"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "prepared", "confirmation", "output"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--model", choices=MODEL_ORDER, required=True)
    p.add_argument("--limit-families", type=int)
    args = p.parse_args()
    began = time.monotonic()
    prep, prep_sha, con_sha, tasks = admission(args.prepared, args.confirmation)
    registry, toks, ref = reference(args.config)
    for k in ("dataset", "models", "checkpointSha256", "configSha256", "phase31bDesignSha256"):
        if prep[k] != ref[k]:
            raise ValueError("native experiment source contract mismatches preparation")
    rows = list(jsonl(args.prepared / "cohort.jsonl"))
    model = args.model
    pairs = n.pairs(rows, model, tasks, args.limit_families)
    if not pairs:
        raise ValueError("no exact matched native query switches")
    unit = load_frozen_v3_model(registry[model], "cuda", local_files_only=True)
    unit.forward_model.config._attn_implementation = "eager"
    if any(
        layer.self_attn.config._attn_implementation != "eager"
        for layer in unit.text_backbone.layers
    ):
        raise ValueError("receiver Q and V verification requires native eager attention")

    def states(a, b):
        la, qa = n.native_capture(unit, a["native"][model]["ids"])
        lb, qb = n.native_capture(unit, b["native"][model]["ids"])
        return la, lb, qa, qb

    observed = []
    for (family, task, axis, fmt), a, b in pairs:
        la, lb, _, _ = states(a, b)
        observed.extend(
            {
                "family": family,
                "task": task,
                "axis": axis,
                "format": fmt,
                "recipient": a["id"],
                "donor": b["id"],
                "layer": layer,
                "head": head,
                "routing_observation": d,
                "selected_date_mass": w,
            }
            for layer, head, d, w in n.rank_observation(la, lb, a, b, model)
        )
    nominations = n.nominate(observed, set(registry[model].layers), HISTORICAL[model])
    print(
        f"{len(pairs)} matched cases, {len(observed)} observations, {len(nominations)} nominated sites",
        flush=True,
    )
    measured = []
    for (family, task, axis, fmt), a, b in pairs:
        buffers = states(a, b)
        for site in nominations:
            if (site["task"], site["axis"]) != (task, axis):
                continue
            result = n.measure(unit, a, b, model, toks[model], chat, site, buffers)
            if result:
                measured.append({**result, "family": family, "format": fmt, "model": model})
    args.output.mkdir(parents=True, exist_ok=False)
    _write_jsonl(args.output / "observations.jsonl", observed)
    _write_jsonl(args.output / "replays.jsonl", measured)
    write_json(
        args.output / "summary.json",
        {
            "candidates": nominations,
            "effects": n.summarize_native(measured),
            "pair_coverage": {
                "/".join(k): v
                for k, v in Counter(
                    (task, axis, fmt) for (_, task, axis, fmt), _, _ in pairs
                ).items()
            },
        },
    )
    seal(
        args.output,
        {
            "dataset": DATASET,
            "model": model,
            "tasks": tasks,
            "split": "native_discovery",
            "preparedSha256": prep_sha,
            "confirmationSha256": con_sha,
            "driverSha256": sha256_file(Path(__file__)),
            "nativeDesignSha256": sha256_file(Path(n.__file__)),
            "modelIdentity": ref["models"][model],
            "checkpointSha256": ref["checkpointSha256"],
            "families": len({k[0] for k, _, _ in pairs}),
            "benchmark": args.limit_families is not None,
            "seconds": time.monotonic() - began,
            "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(),
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        },
        ["observations.jsonl", "replays.jsonl", "summary.json"],
    )


if __name__ == "__main__":
    main()
