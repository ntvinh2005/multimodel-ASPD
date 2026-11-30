"""Prepare, replay and summarize the exact-anchor Gemma A/B integration cohort."""

from __future__ import annotations

import argparse
import calendar
import gzip
import hashlib
import json
import resource
import time
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import torch

from aspd.multimodel.cli.evaluate_aspd_v3_induction import _load_references
from aspd.multimodel.cli.evaluate_aspd_v3_negation import backend_options
from aspd.multimodel.cli.evaluate_temporal_convergence import (
    capture,
    encode,
    family_record,
    fraction,
)
from aspd.multimodel.cli.evaluate_temporal_format import jsonl, seal, sealed
from aspd.multimodel.cli.measure_temporal_convergence_aspd import verified
from aspd.multimodel.cli.prepare_aspd_v3_induction import _write_jsonl
from aspd.multimodel.cli.prepare_aspd_v3_negation import load_tokenizer_contract, read_contract
from aspd.multimodel.posthoc.artifacts import sha256_file, write_json
from aspd.multimodel.v3.induction import merge_task_and_background, task_pool_from_verified
from aspd.multimodel.v3.negation import pack_groups
from aspd.multimodel.v3.production_stream import AlignedAnchorPool
from aspd.multimodel.v3.temporal_ab_corridor import ARMS, COMPONENTS, source_modules, trace_ab
from aspd.multimodel.v3.temporal_format import paired_ci
from aspd.multimodel.v3.temporal_receiver_paths import replay_receiver_layer

DATASET = "temporal-experiment-ab-integration-v1"
TEMPLATES = (
    (
        "The museum marks the opening date as ",
        "The museum marks the opening code as ",
        "A curator lists the opening date as ",
        "Which month is in the entry?",
    ),
    (
        "The archive records the intake date: ",
        "The archive records the intake code: ",
        "The archivist lists the intake date: ",
        "Name the month in the record.",
    ),
    (
        "The theater prints the event date: ",
        "The theater prints the event code: ",
        "A theater notice states the event date: ",
        "Which month is displayed?",
    ),
    (
        "The council files the meeting date as ",
        "The council files the meeting code as ",
        "A council note gives the meeting date as ",
        "What month appears in the entry?",
    ),
)
HOLDOUT_TEMPLATES = (
    (
        "The visitor book shows the date: ",
        "The visitor book shows the code: ",
        "A new visitor book gives the date: ",
        "What month is named here?",
    ),
    (
        "The work order lists a date of ",
        "The work order lists a code of ",
        "The contractor describes the date as ",
        "Give the displayed month.",
    ),
    (
        "This service record displays the date: ",
        "This service record displays the code: ",
        "The service note reports the date: ",
        "Read out the month.",
    ),
    (
        "The customs entry marks the date as ",
        "The customs entry marks the code as ",
        "A customs form presents the date as ",
        "Report the month shown.",
    ),
    (
        "The storage label states the date: ",
        "The storage label states the code: ",
        "The storage tag indicates a date of ",
        "State the month in this label.",
    ),
    (
        "The invoice sheet sets the date at ",
        "The invoice sheet sets the code at ",
        "The invoice note prints the date as ",
        "Read the named month.",
    ),
)
PAIRS = ((9, 10), (10, 12), (11, 9), (12, 11), (9, 12))


def design(families, split):
    for i in range(families):
        group = f"ab/{split}/{i:02d}"
        month, foil = PAIRS[(i + 2 * (split == "heldout")) % len(PAIRS)]
        early, day = 1 + (5 * i) % 8, 13 + (3 * i) % 16
        day_foil = 13 + (3 * i + 5) % 16
        year = (2230 if split == "discovery" else 2330) + 3 * i
        templates = HOLDOUT_TEMPLATES if split == "heldout" else TEMPLATES
        lead, code, alt, query = templates[i % len(templates)]
        for role, fmt, mm, other, dd, yy, prefix in (
            ("date", "day_first", month, foil, day, year, lead),
            ("changed_day", "day_first", month, foil, day_foil, year, lead),
            ("changed_year", "day_first", month, foil, day, year + 1, lead),
            ("role_code", "day_first", month, foil, day, year, code),
            ("paraphrase", "day_first", month, foil, day, year, alt),
            ("date", "day_first", foil, month, day, year, lead),
            ("role_code", "day_first", foil, month, day, year, code),
            ("early", "day_first", early, month, day, year, lead),
            ("early_code", "day_first", early, month, day, year, code),
            ("date", "iso", month, foil, day, year, lead),
            ("role_code", "iso", month, foil, day, year, code),
            ("early", "iso", early, month, day, year, lead),
        ):
            target = calendar.month_name[mm] if fmt == "day_first" else f"{mm:02d}"
            expression = (
                f"{dd:02d} {target} {yy:04d}"
                if fmt == "day_first"
                else f"{yy:04d}-{mm:02d}-{dd:02d}"
            )
            yield family_record(
                group, split, role, fmt, mm, other, prefix, expression, target, query, "text"
            )


def pack(rows, tokenizer, budget, dataset=DATASET):
    groups = defaultdict(list)
    for row in rows:
        groups[row["group"]].append(verified(row, tokenizer, dataset=dataset))
    return pack_groups(list(groups.values()), budget)


def prepare(args, reference):
    registry, tokenizers = load_tokenizer_contract(reference)
    rows = [encode(r, tokenizers, dataset=DATASET) for r in design(args.families, args.split)]
    by_key = {(r["group"], r["format"], r["role"], r["label"]): r for r in rows}
    for r in rows:
        if r["role"] in {"role_code", "changed_day", "changed_year", "early_code"}:
            role = "early" if r["role"] == "early_code" else "date"
            baseline = by_key[r["group"], r["format"], role, r["label"]]
            if r["prompt"] == baseline["prompt"]:
                raise ValueError("paired text was unchanged")
            for model, source in r["models"].items():
                clean = baseline["models"][model]
                if source["source"] != clean["source"] or [
                    source["ids"][p] for p in source["source"]
                ] != [clean["ids"][p] for p in clean["source"]]:
                    raise ValueError(f"critical source span mismatch: {model} {r['id']}")
    budget = reference["batch_topk"]["task_anchor_budget_per_pool"]
    n = len(pack(rows, tokenizers, budget))
    args.output.mkdir()
    _write_jsonl(args.output / "cohort.jsonl", rows)
    seal(
        args.output,
        {
            "dataset": DATASET,
            "checkpointSha256": reference["checkpoint_manifest_sha256"],
            "models": {k: registry[k].revision for k in registry},
            "tokenizer_revisions": {k: registry[k].tokenizer_revision for k in registry},
            "split": args.split,
            "families": args.families,
            "rows": len(rows),
            "pools": n,
            "task_budget": budget,
            "driver_sha": sha256_file(Path(__file__)),
        },
        ["cohort.jsonl"],
    )


def encode_support(backend, rows, meta, tokenizers, background, begin, dataset=DATASET):
    manifest, digest = sealed(background)
    stream = manifest["streamProvenance"]
    config = backend.config.data
    if (
        manifest["checkpointSha256"] != meta["checkpointSha256"]
        or stream["model_order"] != list(backend.model_keys)
        or stream["tokenizer_revisions"] != meta["tokenizer_revisions"]
        or stream["dataset_id"] != config.dataset_id
        or stream["dataset_revision"] != config.dataset_revision
        or stream["sequence_length"] != config.sequence_length
        or stream["selected_split"] != "validation"
    ):
        raise ValueError("natural background is incompatible with the checkpoint and stream")
    packs = pack(rows, tokenizers, meta["task_budget"], dataset)
    if len(packs) != meta["pools"]:
        raise ValueError("natural pool inputs differ from preparation")
    coordinates = {r["id"]: r["anchors"]["month_end"] for r in rows}
    support = {}
    for pool_id, group in enumerate(packs, begin):
        name = f"natural-pool-{pool_id:04d}.json.gz"
        with gzip.open(background / name, "rt") as f:
            bg = AlignedAnchorPool.from_payload(json.load(f))
        task = task_pool_from_verified(group, mechanism=dataset)
        full = merge_task_and_background(task, bg, pool_anchors=2048)
        enc = backend.encode_aligned_pool(full)
        if any(int(x.sum()) != 2048 * 32 for x in enc.pool.gates.values()):
            raise ValueError("frozen per-bank BatchTopK count changed")
        index = {a: i for i, a in enumerate(task.anchor_ids)}
        for sample in group:
            ident = sample["example"]["example_id"]
            i = index[coordinates[ident]]
            profile = {}
            for site, selection in enc.pool.gates.items():
                names = selection[i].nonzero().flatten().cpu().tolist()
                profile[site] = dict(
                    zip(names, enc.continuous[site][i, names].cpu().tolist(), strict=True)
                )
            support[ident] = (pool_id, profile)
        print(f"joint pool {pool_id}: {len(support)} cumulative sends", flush=True)
    return support, digest


def capture_ab_clean(unit, record, factors, device):
    """Measure solo-native coefficients independently of the batched replay."""
    output = {}
    token = record["source"][-1]

    def hook(key, direction):
        def measure(_module, args):
            output[key] = float(args[0][0, token].float() @ direction)

        return measure

    with ExitStack() as stack:
        for key, module in source_modules(unit.forward_model).items():
            n = COMPONENTS[key]
            direction = factors[n.matrix][1][n.feature].float()
            stack.callback(module.register_forward_pre_hook(hook(key, direction)).remove)
        values = capture(unit, record, 22, 1, device)[0]
    return {**values, "solo_projection": output}


def value_metrics(clean, trace, unit, raw, device):
    v_error = float((trace["value"][0] - clean["value"]).abs().max())
    weights = clean["mass"]
    messages = (trace["value"] - trace["value"][0]).transpose(1, 2) @ weights
    native = replay_receiver_layer(
        unit,
        raw["ids"],
        22,
        1,
        raw["positions"]["query"],
        list(messages.to(device)),
        device=device,
        use_deltas=True,
    )
    mlp = (native["mlp_write_before"][1 : len(ARMS) + 1] - native["mlp_write_before"][0]).cpu()
    for name in ("clean", "identity", "restore_L22_V"):
        i = ARMS.index(name)
        if torch.count_nonzero(messages[i]) or torch.count_nonzero(mlp[i]):
            raise ValueError(f"clean L22 V replacement parity failed for {name}")
    mlp_floor = float((native["mlp_write_before"][0].cpu() - clean["mlp_write"]).norm())
    message_floor = v_error * float(weights.sum()) * (messages.shape[-1] ** 0.5)
    return messages, mlp, message_floor, mlp_floor


def record_case(row, unit, factors, support, norms, cache, date_pair, device):
    raw = row["models"]["gemma"]
    index, gates = support[row["id"]]
    active = {k: n.feature in gates[n.gate.site] for k, n in COMPONENTS.items()}
    seed = int(hashlib.sha256(row["id"].encode()).hexdigest()[:12], 16)
    trace, added = trace_ab(unit.forward_model, raw, factors, active, seed)
    base = cache[row["id"]]
    msg, mlp, msgfloor, mlpfloor = value_metrics(base, trace, unit, raw, device)
    axes = {}
    for name, counterpart in date_pair.items():
        if counterpart is not None:
            other = cache[counterpart]
            axes[name] = (
                other["message"] * (base["mass"].sum() / other["mass"].sum().clamp_min(1e-12))
                - base["message"],
                other["mlp_write"] - base["mlp_write"],
            )
    reps = {}
    for i, arm in enumerate(ARMS):
        reps[arm] = {
            "source_projection_e_write": {k: trace[k][i].tolist() for k in added},
            "normalized_coefficient_change": {
                k: float((trace[k][i, 1] - trace[k][0, 1]) * norms[k]) for k in added
            },
            "injected_write_l2": {k: float(values[i]) for k, values in added.items()},
            "native_l2_change": {
                k: float((v[i] - v[0]).norm()) for k, v in trace.items() if k not in added
            },
            "message_l2": float(msg[i].norm()),
            "receiving_mlp_l2": float(mlp[i].norm()),
            "directional_fraction": {
                k: [fraction(msg[i], x), fraction(mlp[i], y)] for k, (x, y) in axes.items()
            },
        }
    return {
        "id": row["id"],
        "group": row["group"],
        "format": row["format"],
        "role": row["role"],
        "label": row["label"],
        "anchor": row["anchors"]["month_end"],
        "query_anchor": row["anchors"]["query"],
        "source_span": raw["source"],
        "source_ids": [raw["ids"][j] for j in raw["source"]],
        "query": raw["positions"]["query"],
        "pool": index,
        "active": active,
        "continuous": {k: gates[n.gate.site].get(n.feature, 0.0) for k, n in COMPONENTS.items()},
        "coefficient_norm": norms,
        "coefficient_floor": {
            k: abs(float(trace[k][0, 0]) - base["solo_projection"][k]) * norms[k] for k in added
        },
        "message_floor": msgfloor,
        "receiving_mlp_floor": mlpfloor,
        "restore_A_message_l2": float(
            (msg[ARMS.index("remove_B")] - msg[ARMS.index("restore_A")]).norm()
        ),
        "restore_A_mlp_l2": float(
            (mlp[ARMS.index("remove_B")] - mlp[ARMS.index("restore_A")]).norm()
        ),
        "arms": reps,
    }


def run(args, reference):
    started = time.monotonic()
    torch.backends.cuda.matmul.allow_tf32 = False
    meta, prep_sha = sealed(args.prepared)
    if (
        meta["dataset"] != DATASET
        or meta["checkpointSha256"] != reference["checkpoint_manifest_sha256"]
    ):
        raise ValueError("prepared AB cohort mismatches the frozen checkpoint")
    frozen_sha = None
    if meta["split"] == "heldout":
        if args.freeze is None:
            raise ValueError("AB confirmation needs a sealed discovery freeze")
        freeze, frozen_sha = sealed(args.freeze)
        if (
            freeze["dataset"] != DATASET
            or freeze["checkpointSha256"] != meta["checkpointSha256"]
            or freeze["min_families"] > meta["families"]
            or freeze["control"] != COMPONENTS["C"].key
            or freeze["primary"] != "written_date_selective_A_restoration"
        ):
            raise ValueError("frozen scope, coverage, control or checkpoint differs")
    elif args.freeze is not None:
        raise ValueError("discovery cannot consume a confirmation freeze")
    rows = list(jsonl(args.prepared / "cohort.jsonl"))
    _, tokenizers = load_tokenizer_contract(reference)
    args.output.mkdir()
    from aspd.multimodel.posthoc.v31_backend import V31CheckpointBackend

    backend = V31CheckpointBackend(
        backend_options(reference), work_dir=args.output / "stream_state"
    )
    support, bg_sha = encode_support(
        backend, rows, meta, tokenizers, args.background, 536 if frozen_sha else 520
    )
    model = backend.source_model("gemma")
    model.float().config._attn_implementation = "eager"
    unit = SimpleNamespace(forward_model=model, text_backbone=model.model, key="gemma")
    factors = backend.factors("gemma")
    catalog, _ = _load_references(Path(reference["components"]["reference_posthoc_root"]))
    norms = {
        k: float(factors[n.matrix][0][n.feature].norm()) / catalog[n.matrix].sigma
        for k, n in COMPONENTS.items()
    }
    cache = {}
    by_key = {(r["group"], r["format"], r["role"], r["label"]): r["id"] for r in rows}
    n_families = len({r["group"] for r in rows})
    processed = []
    t = time.monotonic()
    for i, r in enumerate(rows):
        key = r["group"], r["format"]
        related = {
            "month": by_key.get((*key, "date", r["foil"])),
            "day": by_key.get((*key, "changed_day", r["label"])) if r["role"] == "date" else None,
            "format": by_key.get((r["group"], "iso", "date", r["label"]))
            if r["format"] == "day_first" and r["role"] == "date"
            else None,
        }
        for item in {r["id"], *[x for x in related.values() if x]}:
            if item not in cache:
                other = next(q for q in rows if q["id"] == item)["models"]["gemma"]
                cache[item] = capture_ab_clean(unit, other, factors, backend.device)
        processed.append(
            record_case(r, unit, factors, support, norms, cache, related, backend.device)
        )
        if (i + 1) % (len(rows) // n_families) == 0:
            finished = (i + 1) // (len(rows) // n_families)
            print(
                f"AB native families={finished}/{n_families} wall={time.monotonic() - t:.2f}s",
                flush=True,
            )
            if finished == 2:
                estimate = (time.monotonic() - t) * n_families / finished + t - started
                if estimate > 17 * 60:
                    raise RuntimeError(
                        f"canary projects {estimate:.0f}s beyond the bounded allocation"
                    )
    _write_jsonl(args.output / "records.jsonl", processed)
    seal(
        args.output,
        {
            "dataset": DATASET,
            "prepared_sha": prep_sha,
            "background_sha": bg_sha,
            "checkpointSha256": meta["checkpointSha256"],
            "families": meta["families"],
            "cases": len(processed),
            "backend": backend.provenance(),
            "split": meta["split"],
            "seconds": time.monotonic() - started,
            "gpu_reserved_bytes": torch.cuda.max_memory_reserved(),
            "rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "driver_sha": sha256_file(Path(__file__)),
            "freeze_sha": frozen_sha,
        },
        ["records.jsonl"],
    )


def family_ci(values):
    family = defaultdict(list)
    for name, value in values:
        family[name].append(value)
    return paired_ci([sum(v) / len(v) for v in family.values()])


def summarize(args):
    meta, digest = sealed(args.prepared)
    records = list(jsonl(args.prepared / "records.jsonl"))
    layers = Counter(
        (r["format"], r["role"], "".join(k for k, a in r["active"].items() if a)) for r in records
    )
    final = {
        "source_sha": digest,
        "families": meta["families"],
        "cases": meta["cases"],
        "support": [
            {"format": f, "role": r, "active": a, "count": n}
            for (f, r, a), n in sorted(layers.items())
        ],
        "populations": {},
    }
    for condition in ("date", "role_code", "all_written"):
        cases = [
            r
            for r in records
            if r["format"] == "day_first" and (condition == "all_written" or r["role"] == condition)
        ]
        tested = [r for r in cases if all(r["active"][k] for k in ("A", "B", "V"))]
        compared = [r for r in tested if r["active"]["C"]]
        metrics = {
            "population": len(cases),
            "coactive": len(tested),
            "learned_coactive": len(compared),
            "learned_families": len({r["group"] for r in compared}),
            "B_to_A_floor_resolved": sum(
                abs(r["arms"]["remove_B"]["normalized_coefficient_change"]["A"])
                > 10 * r["coefficient_floor"]["A"]
                for r in tested
            ),
            "message_floor_resolved": sum(
                r["arms"]["remove_B"]["message_l2"] > 10 * r["message_floor"] for r in tested
            ),
            "rows": {},
        }
        for label, x, y in (
            ("B_to_A", "remove_B", None),
            ("G_to_A", "remove_G", None),
            ("B_to_A_over_learned", "remove_B", "learned"),
            ("B_to_A_over_random", "remove_B", "random"),
        ):
            cs = compared if y == "learned" else tested
            values = [
                (
                    r["group"],
                    r["arms"][x]["normalized_coefficient_change"]["A"]
                    - (abs(r["arms"][y]["normalized_coefficient_change"]["A"]) if y else 0),
                )
                for r in cs
            ]
            metrics["rows"][label] = family_ci(values)
        for node in range(2):
            for restore in ("A", "L19", "both"):
                for peer, prefix in (
                    ("", "remove_B"),
                    ("learned", "learned"),
                    ("random", "random"),
                ):
                    cs = compared if peer == "learned" else tested
                    vals = []
                    for r in cs:
                        arms = r["arms"]

                        def score(arm, row=arms):
                            return row[arm]["directional_fraction"].get("month")

                        effect, rest = (
                            score(prefix),
                            score(f"{peer + '_' if peer else ''}restore_{restore}"),
                        )
                        base, adjusted = score("remove_B"), score(f"restore_{restore}")
                        if all(z is not None for z in (effect, rest, base, adjusted)):
                            target = base[node] - adjusted[node]
                            vals.append(
                                (r["group"], target - (effect[node] - rest[node] if peer else 0))
                            )
                    metrics["rows"][
                        f"restore_{restore}_axis_month_{node}_over_{peer or 'none'}"
                    ] = family_ci(vals)
        final["populations"][condition] = metrics
    if meta.get("freeze_sha") is not None:
        primary = final["populations"]["date"]
        bounds = [
            r["ci95"][0]
            for k, r in primary["rows"].items()
            if k.startswith("restore_A_axis_month") and r["ci95"] is not None and r["n"] >= 12
        ]
        count = primary["coactive"]
        conditional = [
            r
            for r in records
            if r["format"] == "day_first"
            and r["role"] == "date"
            and all(r["active"][k] for k in ("A", "B", "V"))
        ]
        resolved = {
            "message": sum(
                r["restore_A_message_l2"] > 10 * r["message_floor"] for r in conditional
            ),
            "mlp": sum(r["restore_A_mlp_l2"] > 10 * r["receiving_mlp_floor"] for r in conditional),
        }
        final["frozen_confirmation"] = {
            "frozen_sha": meta["freeze_sha"],
            "primary": "written_date_selective_A_restoration",
            "restore_numerical_resolution": resolved,
            "primary_cases": count,
            "qualifies": (
                primary["learned_families"] >= 12
                and len(bounds) == 6
                and min(bounds) > 0
                and count > 0
                and primary["message_floor_resolved"] >= 0.9 * count
                and max(resolved.values()) <= count
                and min(resolved.values()) >= 0.9 * count
            ),
        }
    write_json(args.output, final)


def freeze(args):
    source, source_sha = sealed(args.prepared)
    if source["split"] != "discovery" or source["dataset"] != DATASET:
        raise ValueError("confirmation nomination needs matching sealed discovery")
    summary = json.loads(args.summary.read_text())
    if summary["source_sha"] != source_sha:
        raise ValueError("discovery summary does not describe the source seal")
    target = summary["populations"]["date"]
    bounds = [
        r["ci95"][0]
        for k, r in target["rows"].items()
        if k.startswith("restore_A_axis_month") and r["ci95"] is not None
    ]
    if not (
        target["learned_families"] >= 8
        and len(bounds) == 6
        and min(bounds) > 0
        and target["message_floor_resolved"] >= 0.9 * target["coactive"]
    ):
        raise ValueError("discovery cannot qualify selective A mediation for confirmation")
    args.output.mkdir()
    plan = {
        "dataset": DATASET,
        "checkpointSha256": source["checkpointSha256"],
        "discovery_sha": source_sha,
        "discovery_summary_sha": sha256_file(args.summary),
        "primary": "written_date_selective_A_restoration",
        "primary_source": COMPONENTS["B"].key,
        "mediator": COMPONENTS["A"].key,
        "control": COMPONENTS["C"].key,
        "random_control": "seeded same-norm source write",
        "coactivity": [COMPONENTS[k].key for k in ("B", "A", "V")],
        "population": "all written late-date prompts selected before intervention",
        "min_families": 12,
        "planned_families": 24,
        "standard": "pointwise paired family 95% lower bound above zero for restoration and its advantages over both controls at each readout",
        "backend_floor_multiplier": 10,
        "required_resolution_rate": 0.9,
        "readouts": [
            "L22 H1 month-foil oriented message",
            "L22 query MLP month-foil directed normal projection",
        ],
        "secondary": [
            "same-surface written code",
            "L19 native MLP restore",
            "joint native L19 and selective A restore",
            "direct A and V removal",
            "population coactivity including ISO",
        ],
    }
    write_json(args.output / "plan.json", plan)
    seal(args.output, plan, ["plan.json"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "run", "summarize", "freeze"))
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--prepared", type=Path)
    p.add_argument("--background", type=Path)
    p.add_argument("--freeze", type=Path)
    p.add_argument("--summary", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--families", type=int, default=10)
    p.add_argument("--split", choices=("discovery", "heldout"), default="discovery")
    args = p.parse_args()
    _, reference = read_contract(args.config)
    if args.action == "prepare":
        prepare(args, reference)
    elif args.action == "run":
        run(args, reference)
    elif args.action == "freeze":
        freeze(args)
    else:
        summarize(args)


if __name__ == "__main__":
    main()
