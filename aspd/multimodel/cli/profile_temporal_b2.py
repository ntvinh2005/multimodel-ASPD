"""Profile all twelve months and test Gemma L14 Down complementary nominations."""

from __future__ import annotations

import argparse
import calendar
import resource
import time
from collections import Counter, defaultdict
from itertools import batched
from pathlib import Path

import numpy as np
import torch

from aspd.multimodel.cli.evaluate_aspd_v3_induction import _load_references
from aspd.multimodel.cli.evaluate_aspd_v3_negation import backend_options
from aspd.multimodel.cli.evaluate_temporal_convergence import (
    encode,
    family_record,
)
from aspd.multimodel.cli.evaluate_temporal_format import jsonl, seal, sealed
from aspd.multimodel.cli.prepare_aspd_v3_induction import _write_jsonl
from aspd.multimodel.cli.prepare_aspd_v3_negation import load_tokenizer_contract, read_contract
from aspd.multimodel.cli.trace_temporal_ab import encode_support, pack
from aspd.multimodel.posthoc.artifacts import sha256_file, write_json
from aspd.multimodel.posthoc.backend import ModelInputs
from aspd.multimodel.posthoc.ids import MatrixId
from aspd.multimodel.posthoc.source_hooks import capture_matrix_io
from aspd.multimodel.v3.temporal_format import paired_ci

DATASET = "temporal-experiment-b2-month-specialization-v1"
DOWN = MatrixId("gemma", 14, "mlp_down")
FORMS = (
    "written",
    "written_code",
    "month_first",
    "bare_written",
    "iso",
    "iso_code",
    "day_number",
    "bare_numeric",
    "ranked_label",
)
TEXT = {
    "written": "Annotated form shows the date: ",
    "written_code": "Annotated form shows the code: ",
    "month_first": "The file states the event date as ",
    "bare_written": "The printed caption is ",
    "iso": "Annotated form shows the date: ",
    "iso_code": "Annotated form shows the code: ",
    "day_number": "The table gives the current date: ",
    "bare_numeric": "The ledger lists identifier ",
}
TEMPLATE = (
    "Annotated form",
    "This label",
    "The archive",
    "The register",
    "The record",
    "The notice",
    "The card",
    "The ticket",
    "The entry",
    "The file",
)


HOLDOUT_FORMS = ("written", "written_code", "iso", "iso_code", "day_number")
HOLDOUT_MONTHS = (1, 2, 3, 4, 5, 9, 10, 11)
HOLDOUT_PREFIXES = (
    "The registry gives the date: ",
    "The receipt prints the date as ",
    "A clerk transcribes the date: ",
    "A branch office lists the date as ",
    "The reader sees the date: ",
    "The agency reports the date as ",
)


def cohort(families, split="discovery"):
    for i in range(families):
        group = f"b2/{split}/{i:02d}"
        year, day = (2475 + 3 * i, 17 + i) if split == "discovery" else (2555 + 3 * i, 5 + i)
        for month in range(1, 13) if split == "discovery" else HOLDOUT_MONTHS:
            name, digit = calendar.month_name[month], f"{month:02d}"
            iso = f"{year:04d}-{digit}-{day:02d}"
            alternate = 9 if month != 9 else 4
            written = f"{day:02d} {name} {year:04d}"
            other_names = [calendar.month_name[1 + (month + offset - 1) % 12] for offset in (2, 6)]
            ordered = [name, *other_names]
            if (month + i) % 2:
                ordered.reverse()
            for form, fmt, label, expression, marked in (
                ("written", "day_first", name, written, "date"),
                ("written_code", "day_first", name, written, "code"),
                ("month_first", "month_first", name, f"{name} {day}, {year}", "date"),
                ("bare_written", "day_first", name, name, "code"),
                ("iso", "iso", digit, iso, "date"),
                ("iso_code", "iso", digit, iso, "date"),
                ("day_number", "iso", digit, f"{year}-{alternate:02d}-{digit}", "day_number"),
                ("bare_numeric", "iso", digit, digit, "code"),
                ("ranked_label", "day_first", name, name, "code"),
            ):
                prefix = (
                    ("The catalog ranks " + ", ".join(ordered) + ". Current label: ")
                    if form == "ranked_label"
                    else TEXT[form].replace("Annotated form", TEMPLATE[i % len(TEMPLATE)])
                )
                if split == "heldout":
                    if form not in HOLDOUT_FORMS:
                        continue
                    prefix = HOLDOUT_PREFIXES[i % len(HOLDOUT_PREFIXES)]
                    if form.endswith("_code"):
                        prefix = prefix.replace("date", "code")
                # Match the native token and shape at the ending anchor whenever possible.
                rec = family_record(
                    group,
                    split,
                    marked,
                    fmt,
                    month,
                    1 + month % 12,
                    prefix,
                    expression,
                    label,
                    "Which month is displayed?",
                    "text",
                )
                rec.update(
                    id=f"{group}/{form}/{month:02d}",
                    role=form,
                    form=form,
                    rank=ordered.index(name) + 1 if form == "ranked_label" else None,
                    pool_group=f"{group}/half-{((month - 1 + 5 * i) % 12) // 6}"
                    if split == "discovery"
                    else group,
                )
                yield rec


def profiles_input(rows, pad, device):
    records = [r["models"]["gemma"] for r in rows]
    length = max(len(r["ids"]) for r in records)
    n = len(records)
    ids = torch.tensor(
        [r["ids"] + [pad] * (length - len(r["ids"])) for r in records], device=device
    )
    pos = torch.tensor([r["source"][-1] for r in records], device=device)
    mask = (
        torch.arange(length, device=device)
        < torch.tensor([len(r["ids"]) for r in records], device=device)[:, None]
    )
    return ModelInputs(ids, mask, torch.arange(n, device=device), pos)


def prepare(args, reference):
    registry, tokenizers = load_tokenizer_contract(reference)
    if args.split == "heldout" and args.families != 24:
        raise ValueError("B2 confirmation requires the frozen 24-family design")
    from aspd.multimodel.v3.temporal_b2_causal import freeze_manifest

    rows = [encode(r, tokenizers, dataset=DATASET) for r in cohort(args.families, args.split)]
    budget = reference["batch_topk"]["task_anchor_budget_per_pool"]
    pools = len(pack(rows, tokenizers, budget, DATASET, "pool_group"))
    if pools > 24:
        raise ValueError(
            f"B2 needs {pools} discovery background pools, above the 24-pool stage budget"
        )
    lookup = {(r["group"], r["form"], r["label"]): r for r in rows}
    counts = Counter()
    for row in rows:
        if row["form"] not in {"written_code", "iso_code"}:
            continue
        ref = lookup[row["group"], row["form"].removesuffix("_code"), row["label"]]
        for m, actual in row["models"].items():
            baseline = ref["models"][m]
            expected_ids = [baseline["ids"][p] for p in baseline["source"]]
            actual_ids = [actual["ids"][p] for p in actual["source"]]
            if expected_ids != actual_ids or actual["source"] != baseline["source"]:
                raise ValueError(f"unmatched native exact-surface control {row['id']}/{m}")
            counts[m, row["form"]] += 1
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
            "frozen_plan": freeze_manifest() if args.split == "heldout" else None,
            "families": args.families,
            "rows": len(rows),
            "pools": pools,
            "token_matched": {f"{a}/{b}": n for (a, b), n in counts.items()},
            "task_budget": budget,
            "driver_sha": sha256_file(Path(__file__)),
        },
        ["cohort.jsonl"],
    )


def matrix_candidates(backend, importance, reps, support):
    spec = {s.matrix: s for s in backend.hook_specs("gemma")}
    counts = Counter(
        (bank, gate)
        for _, value in support.values()
        for bank, gates in value.items()
        for gate in gates
    )
    by_matrix = defaultdict(set)
    for (gate, key), components in reps.items():
        if key != "gemma" or counts[gate.site, gate.feature] < 2:
            continue
        for c in components:
            if c.matrix in spec:
                by_matrix[c.matrix].add(c.feature)
    selected = {}
    for matrix, options in by_matrix.items():
        selected[matrix] = sorted(
            options,
            key=lambda i: (
                -counts[matrix.site, i]
                / (1 + float(importance.gate_fire_counts(matrix.site)[i])) ** 0.5,
                i,
            ),
        )[:12]
    selected[DOWN] = list(range(8192))
    return selected, spec


def rank_complements(support, signed, rows, beta):
    """Search measured month subsets across both natural date formats."""
    masks = {form: np.asarray([r["form"] == form for r in rows]) for form in FORMS}
    months = np.asarray([r["label"] for r in rows])
    profiles, ranking = {}, []
    for form, mask in masks.items():
        profiles[form] = np.stack([support[mask & (months == m)].mean(0) for m in range(1, 13)])
    written, iso = profiles["written"], profiles["iso"]
    combined = np.minimum(written, iso)
    target = combined[:, 27]
    for i in np.flatnonzero(np.asarray(beta) > 0.07):
        if i == 27:
            continue
        preferred = np.flatnonzero(combined[:, i] >= 0.6)
        nonpreferred = np.flatnonzero(combined[:, i] <= 0.4)
        lower = preferred[target[preferred] < 0.5]
        if not len(lower) or not len(nonpreferred):
            continue
        in_domain = combined[preferred, i].mean() - combined[nonpreferred, i].mean()
        code_reference = np.minimum(profiles["written_code"], profiles["iso_code"])
        noncalendar_advantage = (combined[preferred, i] - code_reference[preferred, i]).mean()
        coverage = combined[lower, i].sum() / max(1, np.count_nonzero(target < 0.5))
        amplitude = np.abs(signed[masks["written"] | masks["iso"], i]).mean()
        ranking.append(
            (coverage * in_domain * amplitude, i, lower, nonpreferred, noncalendar_advantage)
        )
    ranks = []
    for score, i, prefer, reject, advantage in sorted(ranking, key=lambda x: (-x[0], -x[4], x[1]))[
        :4
    ]:
        ranks.append(
            {
                "feature": int(i),
                "score": float(score),
                "same_surface_noncalendar_support_advantage": float(advantage),
                "joint_preferred_months_without_27": (prefer + 1).tolist(),
                "nonpreferred_months": (reject + 1).tolist(),
            }
        )
    return ranks


def fit_local(months, values, family):
    """Compare chronological structure against unconstrained month identity on new templates."""

    def design(order, kind):
        if kind.startswith("threshold_"):
            return (order >= int(kind.split("_")[-1])).astype(float)[:, None]
        if kind == "linear_rank":
            return order[:, None].astype(float)
        if kind == "month_identity":
            return np.eye(12)[order - 1]
        return np.empty((len(order), 0))

    def regress(x, y, q):
        x = np.column_stack((np.ones(len(x)), x))
        q = np.column_stack((np.ones(len(q)), q))
        return q @ np.linalg.lstsq(x, y, rcond=None)[0]

    metrics = defaultdict(list)
    chosen_steps = {}
    thresholds = [f"threshold_{m}" for m in range(2, 13)]
    for group in sorted(set(family)):
        train, test = family != group, family == group
        for name in ["constant", "linear_rank", "month_identity", "best_step_training"]:
            if name == "best_step_training":

                def loss(k, train=train):
                    x = design(months[train], k)
                    return np.mean((regress(x, values[train], x) - values[train]) ** 2)

                kind = min(thresholds, key=loss)
                chosen_steps[group.item() if hasattr(group, "item") else group] = int(
                    kind.split("_")[-1]
                )
            else:
                kind = name
            p = regress(design(months[train], kind), values[train], design(months[test], kind))
            metrics[name].append(float(np.mean((p - values[test]) ** 2)))
    return {
        "mse": {k: float(np.mean(v)) for k, v in metrics.items()},
        "step_cutoff_fitted_without_family": chosen_steps,
    }


def analyze_main(rows, gates, scores, raw, signed):
    forms = {}
    for form in FORMS:
        indices = np.asarray([i for i, r in enumerate(rows) if r["form"] == form])
        cell = {"by_month": []}
        for month in range(1, 13):
            ix = np.asarray([i for i in indices if rows[i]["label"] == month])
            cell["by_month"].append(
                {
                    "month": month,
                    "support": int(gates[ix, 27].sum()),
                    "n": len(ix),
                    "mean_gate_score": float(scores[ix, 27].mean()),
                    "ungated_projection": paired_ci(raw[ix, 27]),
                    "signed_normalized_write": paired_ci(signed[ix, 27]),
                }
            )
        cell["ungated_leave_family_out"] = fit_local(
            np.asarray([rows[i]["label"] for i in indices]),
            raw[indices, 27],
            np.asarray([rows[i]["group"] for i in indices]),
        )
        forms[form] = cell
    matched = {}
    by_key = {(r["group"], r["form"], r["label"]): i for i, r in enumerate(rows)}
    for form in ("written", "iso"):
        for month in range(1, 13):
            differences = [
                raw[i, 27] - raw[by_key[r["group"], f"{form}_code", month], 27]
                for i, r in enumerate(rows)
                if r["form"] == form and r["label"] == month
            ]
            matched[f"{form}/{month:02d}"] = paired_ci(differences)
    return {"forms": forms, "exact_surface_date_minus_code_ungated": matched}


def confirmation_coverage(rows, gate, raw, signed):
    """Population and exact-code controls remain distinct from active causal qualification."""
    by_key = {(r["group"], r["form"], r["label"]): i for i, r in enumerate(rows)}
    summaries = {}
    for feature in (27, 50, 1383):
        for form in HOLDOUT_FORMS:
            for month in HOLDOUT_MONTHS:
                indexes = [i for (g, f, m), i in by_key.items() if f == form and m == month]
                cell = {
                    "support": int(gate[indexes, feature].sum()),
                    "total": len(indexes),
                    "ungated": paired_ci(raw[indexes, feature]),
                    "signed_normalized": paired_ci(signed[indexes, feature]),
                }
                if form in ("written", "iso"):
                    delta = [
                        raw[i, feature]
                        - raw[by_key[rows[i]["group"], f"{form}_code", month], feature]
                        for i in indexes
                    ]
                    cell["matched_ungated_date_minus_code"] = paired_ci(delta)
                summaries[f"{feature}/{form}/{month:02d}"] = cell
    return {"all_natural_support_and_contributions": summaries}


def run(args, reference):
    started = time.monotonic()
    torch.backends.cuda.matmul.allow_tf32 = False
    meta, prep = sealed(args.prepared)
    from aspd.multimodel.v3.temporal_b2_causal import FROZEN, causal_followup, freeze_manifest

    heldout = args.split == "heldout"
    if (
        meta["dataset"] != DATASET
        or meta["checkpointSha256"] != reference["checkpoint_manifest_sha256"]
        or meta["split"] != args.split
        or (heldout and (meta["families"] != 24 or meta["frozen_plan"] != freeze_manifest()))
    ):
        raise ValueError(
            "B2 preparation differs from the specified split, checkpoint or frozen design"
        )
    rows = list(jsonl(args.prepared / "cohort.jsonl"))
    _, tokenizer = load_tokenizer_contract(reference)
    args.output.mkdir()
    from aspd.multimodel.posthoc.v31_backend import V31CheckpointBackend

    backend = V31CheckpointBackend(
        backend_options(reference), work_dir=args.output / "stream_state"
    )
    support, bg = encode_support(
        backend,
        rows,
        meta,
        tokenizer,
        args.background,
        532 if heldout else 512,
        DATASET,
        "pool_group",
    )
    model = backend.source_model("gemma")
    model.float().config._attn_implementation = "eager"
    factors = backend.factors("gemma")
    importance, reps = _load_references(Path(reference["components"]["reference_posthoc_root"]))
    if heldout:
        selection = {DOWN: list(range(8192))}
        specs = {s.matrix: s for s in backend.hook_specs("gemma") if s.matrix == DOWN}
    else:
        selection, specs = matrix_candidates(backend, importance, reps, support)
    layers = list(selection)
    device = backend.device
    pad = tokenizer["gemma"].pad_token_id
    matrices = [specs[j] for j in layers]
    observed = defaultdict(list)
    errors = {}
    artifact_specs = {}
    for j, picked in selection.items():
        writes, reads = factors[j]
        take = torch.tensor(picked, device=device)
        artifact_specs[j] = (reads[take], (writes[take].norm(dim=-1) / importance[j].sigma))
    for batch_i, batch in enumerate(batched(rows, 24, strict=False)):
        inputs = profiles_input(batch, pad, device)
        result = capture_matrix_io(model, inputs, matrices)
        if batch_i == 0:
            solo = capture_matrix_io(model, profiles_input(batch[:1], pad, device), matrices)
        for j in layers:
            x = result[j][0].float()
            reads, _ = artifact_specs[j]
            value = x @ reads.T
            observed[j].append(value.cpu().numpy())
            if batch_i == 0:
                errors[j.key] = float((value[0] - solo[j][0][0].float() @ reads.T).abs().max())
        if batch_i == 1:
            print(
                f"B2 canary 48 source anchors; elapsed {time.monotonic() - started:.1f}s",
                flush=True,
            )
    raw = np.concatenate(observed[DOWN], axis=0)
    gates = np.zeros(raw.shape, dtype=bool)
    scores = np.zeros(raw.shape, dtype=np.float32)
    for i, row in enumerate(rows):
        for gate, score in support[row["id"]][1]["mid"].items():
            gates[i, gate] = True
            scores[i, gate] = score
    signed = raw * artifact_specs[DOWN][1].cpu().numpy()[None] * gates
    if heldout:
        ranking = FROZEN
        main = confirmation_coverage(rows, gates, raw, signed)
        main["frozen_plan"] = freeze_manifest()
    else:
        ranking = rank_complements(gates, signed, rows, importance[DOWN].beta)
        main = analyze_main(rows, gates, scores, raw, signed)
        main["L14_down_complementary_nominations"] = ranking
    main["selected_matrix_features"] = {j.key: picked for j, picked in selection.items()}
    main["solo_batch_projection_max_abs"] = errors
    main["natural_background_fire_count"] = int(importance.gate_fire_counts("mid")[27])
    for i, row in enumerate(rows):
        raw_gemma = row["models"]["gemma"]
        row = {
            "id": row["id"],
            "family": row["group"],
            "form": row["form"],
            "month": row["label"],
            "anchors": row["anchors"],
            "assigned_rank": row["rank"],
            "native_source_positions": raw_gemma["source"],
            "native_source_ids": [raw_gemma["ids"][p] for p in raw_gemma["source"]],
            "pool": support[row["id"]][0],
            "shared_natural_support_and_scores": support[row["id"]][1],
            "MID_27_support": bool(gates[i, 27]),
            "MID_27_score": float(scores[i, 27]),
            "Down_27_projection": float(raw[i, 27]),
            "Down_27_coefficient": float(raw[i, 27] * gates[i, 27]),
            "Down_27_signed_normalized": float(signed[i, 27]),
        }
        rows[i]["profile"] = row
    arrays = {j.key: np.concatenate(observed[j], axis=0) for j in layers}
    np.savez_compressed(args.output / "native_projections.npz", **arrays)
    np.savez_compressed(args.output / "down_support.npz", gate=gates, score=scores, signed=signed)
    _write_jsonl(args.output / "profiles.jsonl", [r["profile"] for r in rows])
    write_json(args.output / "summary.json", main)
    if args.causal:
        for i, row in enumerate(rows):
            row["down_projection_all"] = raw[i]
        causal_followup(
            model,
            factors,
            rows,
            gate=gates,
            ranking=ranking,
            output=args.output,
            device=device,
            importance=importance,
            frozen=heldout,
        )
    files = ["native_projections.npz", "down_support.npz", "profiles.jsonl", "summary.json"]
    if args.causal:
        files += ["causal.jsonl", "causal_summary.json"]
    seal(
        args.output,
        {
            "dataset": DATASET,
            "prepared_sha": prep,
            "background_sha": bg,
            "checkpointSha256": meta["checkpointSha256"],
            "families": meta["families"],
            "cases": len(rows),
            "backend": backend.provenance(),
            "split": args.split,
            "seconds": time.monotonic() - started,
            "gpu_reserved_bytes": torch.cuda.max_memory_reserved(),
            "rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "driver_sha": sha256_file(Path(__file__)),
        },
        files,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "run"))
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--prepared", type=Path)
    p.add_argument("--background", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--families", type=int, default=10)
    p.add_argument("--split", choices=("discovery", "heldout"), default="discovery")
    p.add_argument("--causal", action="store_true")
    args = p.parse_args()
    _, reference = read_contract(args.config)
    if args.action == "prepare":
        prepare(args, reference)
    else:
        run(args, reference)


if __name__ == "__main__":
    main()
