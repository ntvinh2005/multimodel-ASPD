"""Run the natural temporal native routing/value examination after admission."""

from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

import torch

from aspd.multimodel.cli.evaluate_phase3n_temporal import DATASET, options_at, reference
from aspd.multimodel.cli.evaluate_temporal_format import jsonl, seal, sealed
from aspd.multimodel.cli.prepare_aspd_v3_induction import _write_jsonl
from aspd.multimodel.cli.trace_phase31b_native import HISTORICAL
from aspd.multimodel.posthoc.artifacts import sha256_file, write_json
from aspd.multimodel.v3 import phase3n_native as native
from aspd.multimodel.v3.induction import MODEL_ORDER
from aspd.multimodel.v3.models import load_frozen_v3_model
from aspd.multimodel.v3.phase31b_native import native_capture, nominate, rank_observation


def admit(behavior, prepared, nomination, model, comparisons=(), generalization=None):
    decision, lock = sealed(behavior)
    prep, prep_sha = sealed(prepared)
    task = decision["selected"]
    if decision["split"] == "gg_admission":
        if model == "smol" and len(comparisons) == 2 and nomination is None:
            locked = [sealed(path)[0] for path in comparisons]
            if (
                {row["model"] for row in locked} != set(decision["primary_models"])
                or any(
                    row["split"] != "circuit_confirmation" or row["behaviorSha256"] != lock
                    for row in locked
                )
                or prep["split"] != "gg_discovery"
                or prep["freezeSha256"] != lock
            ):
                raise ValueError(
                    "comparative replay requires the two frozen pairwise confirmations"
                )
            return task, lock, prep_sha, None
        if (
            decision["dataset"] != DATASET
            or decision["selected"] != "n1"
            or model not in decision["primary_models"]
            or prep["dataset"] != DATASET
            or prep["freezeSha256"] != lock
            or prep["naturalDesignSha256"] != decision["naturalDesignSha256"]
        ):
            raise ValueError("pairwise native admission contract mismatch")
        if generalization is not None:
            n2, _ = sealed(generalization)
            nominated, _ = sealed(nomination)
            new_task = n2["selected"]
            if (
                prep["split"] != "gg_n2"
                or n2["split"] != "gg_n2"
                or n2["preparedSha256"] != prep_sha
                or n2["discoveryLockSha256"] != lock
                or new_task not in n2["qualified"]
                or nominated["behaviorSha256"] != lock
                or nominated["model"] != model
                or nominated["task"] != "n1"
                or nominated["split"] != "circuit_confirmation"
            ):
                raise ValueError("N2 generalization requires the exact N1 confirmation sites")
            plan = json.loads((nomination / "nominations.json").read_text())
            return new_task, lock, prep_sha, [{**site, "task": new_task} for site in plan]
        if prep["split"] == "gg_discovery" and nomination is None:
            return task, lock, prep_sha, None
        if prep["split"] == "gg_confirmation" and nomination is not None:
            m, _ = sealed(nomination)
            if (
                m["behaviorSha256"] != lock
                or m["model"] != model
                or m["task"] != task
                or m["split"] != "discovery"
                or m["benchmark"]
            ):
                raise ValueError(
                    "pairwise circuit confirmation requires frozen discovery candidates"
                )
            return task, lock, prep_sha, json.loads((nomination / "nominations.json").read_text())
        raise ValueError("pairwise native tracer does not open the transfer split")
    if (
        decision["dataset"] != DATASET
        or decision["split"] != "behavior_confirmation"
        or task is None
        or task not in decision["qualified"]
        or prep["dataset"] != DATASET
        or decision["naturalDesignSha256"] != prep["naturalDesignSha256"]
    ):
        raise ValueError("a common independently qualified natural behavior is required")
    if prep["split"] == "discovery" and nomination is None:
        return task, lock, prep_sha, None
    if prep["split"] == "circuit_confirmation" and nomination:
        stage, _ = sealed(nomination)
        if (
            stage["dataset"] != DATASET
            or stage["split"] != "discovery"
            or stage["model"] != model
            or stage["task"] != task
            or stage["behaviorSha256"] != lock
            or stage["benchmark"]
        ):
            raise ValueError(
                "confirmation requires a matching frozen complete discovery nomination"
            )
        plan = json.loads((nomination / "nominations.json").read_text())
        return task, lock, prep_sha, plan
    raise ValueError("prospective transfer is outside this native tracer")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "prepared", "behavior", "output"):
        p.add_argument(f"--{name}", required=True, type=Path)
    p.add_argument("--nomination", type=Path)
    p.add_argument("--generalization", type=Path)
    p.add_argument("--comparisons", nargs=2, type=Path, default=())
    p.add_argument("--limit-families", type=int)
    p.add_argument("--model", choices=MODEL_ORDER, required=True)
    args = p.parse_args()
    started = time.monotonic()
    task, lock, prep_sha, plan = admit(
        args.behavior,
        args.prepared,
        args.nomination,
        args.model,
        args.comparisons,
        args.generalization,
    )
    if plan is not None and args.limit_families is not None:
        raise ValueError("cannot partially open an independently frozen circuit cohort")
    rows = list(jsonl(args.prepared / "cohort.jsonl"))
    model = args.model
    cases = list(native.matched_cases(rows, model, task, args.limit_families))
    if not cases:
        raise ValueError("no exact same-source shape-matched cases")
    registry, tokens, meta = reference(args.config)
    if sealed(args.prepared)[0]["models"] != meta["models"]:
        raise ValueError("different model identity from preparation")
    unit = load_frozen_v3_model(registry[model], "cuda", local_files_only=True)
    unit.forward_model.config._attn_implementation = "eager"
    if any(
        layer.self_attn.config._attn_implementation != "eager"
        for layer in unit.text_backbone.layers
    ):
        raise ValueError("expected validated native eager backend")

    def states(a, b):
        la, qa = native_capture(unit, a["native"][model]["ids"])
        lb, qb = native_capture(unit, b["native"][model]["ids"])
        return la, lb, qa, qb

    observations = []
    if plan is None:
        for family, fmt, axis, a, b in cases:
            la, lb, _, _ = states(a, b)
            observations.extend(
                {
                    "family": family,
                    "format": fmt,
                    "task": task,
                    "axis": axis,
                    "layer": layer,
                    "head": head,
                    "route_margin": effect,
                    "routing_observation": effect,
                    "selected_date_mass": mass,
                    "recipient": a["id"],
                    "donor": b["id"],
                }
                for layer, head, effect, mass in rank_observation(la, lb, a, b, model)
            )
        plan = nominate(observations, set(registry[model].layers), HISTORICAL[model])
    print(f"{len(cases)} exact pairs, {len(plan)} frozen analysis sites", flush=True)
    results = []
    for family, fmt, axis, a, b in cases:
        same = states(a, b)
        for site in plan:
            if site["axis"] == axis:
                res = native.test_site(unit, model, tokens[model], a, b, site, same, options_at)
                results.append({**res, "family": family, "format": fmt})
    args.output.mkdir(parents=True, exist_ok=False)
    _write_jsonl(args.output / "observations.jsonl", observations)
    _write_jsonl(args.output / "replays.jsonl", results)
    write_json(args.output / "summary.json", native.aggregate(results))
    write_json(args.output / "nominations.json", plan)
    seal(
        args.output,
        {
            "dataset": DATASET,
            "task": task,
            "model": model,
            "split": "gg_n2_generalization"
            if args.generalization
            else ("circuit_confirmation" if args.nomination else "discovery"),
            "N2DecisionSha256": sealed(args.generalization)[1] if args.generalization else None,
            "behaviorSha256": lock,
            "preparedSha256": prep_sha,
            "benchmark": args.limit_families is not None,
            "nativeSourceSha256": sha256_file(Path(native.__file__)),
            "modelIdentity": meta["models"][model],
            "checkpointSha256": meta["checkpointSha256"],
            "seconds": time.monotonic() - started,
            "gpu": torch.cuda.get_device_name(),
            "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(),
            "cases": len(cases),
            "replays": len(results),
        },
        ["observations.jsonl", "replays.jsonl", "summary.json", "nominations.json"],
    )


if __name__ == "__main__":
    main()
