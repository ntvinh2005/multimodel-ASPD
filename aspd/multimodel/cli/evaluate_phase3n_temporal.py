"""Natural next-token retrieval on exact frozen model/tokenizer boundaries."""

from __future__ import annotations

import argparse
import json
import resource
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch

from aspd.multimodel.cli.evaluate_deep_temporal import contract
from aspd.multimodel.cli.evaluate_phase3_temporal import batch_scores, greedy
from aspd.multimodel.cli.evaluate_temporal_format import jsonl, seal, sealed
from aspd.multimodel.cli.prepare_aspd_v3_induction import _write_jsonl
from aspd.multimodel.posthoc.artifacts import sha256_file, write_json
from aspd.multimodel.v3 import phase3n_temporal as design
from aspd.multimodel.v3.alignment import align_canonical_text
from aspd.multimodel.v3.deep_temporal import paired_bootstrap
from aspd.multimodel.v3.induction import MODEL_ORDER
from aspd.multimodel.v3.models import load_frozen_v3_model

DATASET = "phase-iii-n-natural-temporal-v1"


def options_at(tok, prompt, options):
    if prompt != prompt.rstrip():
        raise ValueError("continuation stems cannot end in whitespace")
    ids = tok(prompt, add_special_tokens=True)["input_ids"]
    tails = []
    for val in options:
        full = tok(prompt + " " + val, add_special_tokens=True)["input_ids"]
        if full[: len(ids)] != ids or len(full) <= len(ids):
            raise ValueError(f"continuation changes token prefix: {val!r} at {prompt[-26:]!r}")
        # Decode as a continuation of the full prefix, not as a stand-alone token.
        prefix = tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        entire = tok.decode(full, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        if not entire.startswith(prefix) or entire[len(prefix) :] != " " + val:
            raise ValueError(f"continuation no longer denotes the intended value: {val!r}")
        tails.append(full[len(ids) :])
    if any(a[: len(b)] == b for i, a in enumerate(tails) for j, b in enumerate(tails) if i != j):
        raise ValueError("candidate token continuations overlap")
    return {"ids": ids, "answers": tails}


def encode(row, tokens):
    aligned = align_canonical_text(
        row["prompt"],
        document_id=row["id"],
        source_group=f"{DATASET}/{row['split']}",
        tokenizers=tokens,
        model_order=MODEL_ORDER,
    )
    by_boundary = {a.character_boundary: a for a in aligned.anchors}
    native = {}
    for m, tok in tokens.items():
        rec = options_at(tok, row["prompt"], row["options"])
        if tuple(rec["ids"]) != aligned.tokenized[m].input_ids:
            raise ValueError("native prefix and aligned prompt disagree")
        encoded = tok(row["prompt"], add_special_tokens=True, return_offsets_mapping=True)
        points = {}
        for role, (start, stop) in row["spans"].items():
            idx = [
                i
                for i, (a, b) in enumerate(encoded["offset_mapping"])
                if a < b and max(a, start) < min(b, stop)
            ]
            if not idx:
                raise ValueError("empty native span: " + role)
            point = by_boundary.get(stop)
            points[role] = {
                "indices": idx,
                "tokens": [rec["ids"][i] for i in idx],
                "exact_end": point is not None,
            }
        src = by_boundary.get(len(row["context"]))
        query = by_boundary.get(len(row["prompt"]))
        if src is None or query is None or query.positions[m].token_index != len(rec["ids"]) - 1:
            raise ValueError(f"source or receiver not exactly aligned: {row['id']}/{m}")
        if (
            tok(row["context"], add_special_tokens=True)["input_ids"]
            != rec["ids"][: src.positions[m].token_index + 1]
        ):
            raise ValueError("source prefix changed at continuation boundary")
        native[m] = {
            **rec,
            "receiver": query.positions[m].token_index,
            "spans": points,
            "source_prefix": src.positions[m].token_index,
            "prior": options_at(tok, row["prior"], row["options"]),
        }
    case = {
        **row,
        "native": native,
        "shared_source_text_anchors": {
            role: by_boundary[stop].anchor_id
            for role, (_, stop) in row["spans"].items()
            if stop in by_boundary
        },
    }
    case["common_single"] = all(len(v) == 1 for model in native.values() for v in model["answers"])
    return case


def reference(config):
    registry, tokens, ref = contract(config)
    return (
        registry,
        tokens,
        {
            "dataset": DATASET,
            "checkpointSha256": ref["checkpointSha256"],
            "models": ref["models"],
            "rule": design.RULE,
            "configSha256": ref["configSha256"],
            "naturalDesignSha256": sha256_file(Path(design.__file__)),
            "naturalDriverSha256": sha256_file(Path(__file__)),
        },
    )


def prepare(args, tokens, meta):
    lock_id = None
    tasks = design.CLASSES
    if args.split == "behavior_confirmation":
        if not args.freeze:
            raise ValueError("behavior confirmation requires a sealed discovery decision")
        lock, lock_id = sealed(args.freeze)
        if (
            lock["dataset"] != DATASET
            or lock["split"] != "discovery"
            or lock["rule"] != design.RULE
        ):
            raise ValueError("invalid discovery decision")
        if lock["naturalDesignSha256"] != meta["naturalDesignSha256"] or not lock["qualified"]:
            raise ValueError("confirmation requires registered discovery qualification")
        tasks = tuple(lock["qualified"])
    if args.split.startswith("gg_"):
        if args.freeze is None:
            raise ValueError("pairwise preparation requires immutable registration")
        lock, lock_id = sealed(args.freeze)
        if (
            lock["dataset"] != DATASET
            or lock["split"] != "gg_admission"
            or tuple(lock["primary_models"]) != design.GG_MODELS
        ):
            raise ValueError("incompatible pairwise registration")
        tasks = ("n2_three", "n2_four") if args.split == "gg_n2" else ("n1", "n5_color")
    rows = [encode(r, tokens) for r in design.generate(args.split, tasks)]
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("duplicate prompt IDs")
    by_panel = {}
    for r in rows:
        panel = (r["task"], r["format"], r["style"])
        by_panel.setdefault(panel, r)
    found = []
    for (task, fmt, style), r in sorted(by_panel.items()):
        if task.startswith("n5"):
            continue
        for m, tok in tokens.items():
            rec = options_at(tok, r["prompt"], design.MONTHS)
            found.append(
                {
                    "task": task,
                    "format": fmt,
                    "style": style,
                    "model": m,
                    "lengths": dict(zip(design.MONTHS, map(len, rec["answers"]), strict=True)),
                }
            )
    args.output.mkdir(parents=True, exist_ok=False)
    _write_jsonl(args.output / "cohort.jsonl", rows)
    write_json(
        args.output / "tokenization.json",
        {
            "all_month_panel_audits": found,
            "families": len({r["family"] for r in rows}),
            "rows": len(rows),
            "common_single_rows": sum(r["common_single"] for r in rows),
            "exact_anchors": dict(
                Counter(k for r in rows for k in r["shared_source_text_anchors"])
            ),
            "sequence_rows": dict(Counter(r["task"] for r in rows if not r["common_single"])),
            "candidate_lengths": {
                m: dict(Counter(len(t) for r in rows for t in r["native"][m]["answers"]))
                for m in MODEL_ORDER
            },
        },
    )
    seal(
        args.output,
        {**meta, "split": args.split, "tasks": list(tasks), "freezeSha256": lock_id},
        ["cohort.jsonl", "tokenization.json"],
    )


@torch.inference_mode()
def score_single(model, specs, device, batch_size=24):
    """Use one native prefix pass to score all candidates and their vocabulary ranks."""
    buckets = defaultdict(list)
    out = [None] * len(specs)
    for i, rec in enumerate(specs):
        if not all(len(t) == 1 for t in rec["answers"]):
            continue
        buckets[len(rec["ids"])].append((i, rec))
    for group in buckets.values():
        for start in range(0, len(group), batch_size):
            batch = group[start : start + batch_size]
            inp = torch.tensor([rec["ids"] for _, rec in batch], device=device)
            logits = (
                model(input_ids=inp, logits_to_keep=1, return_dict=True, use_cache=False)
                .logits[:, 0]
                .float()
            )
            norm = logits.logsumexp(-1)
            argmax = logits.argmax(-1)
            for j, (i, rec) in enumerate(batch):
                ids = torch.tensor([g[0] for g in rec["answers"]], device=device)
                raw = logits[j, ids]
                rank = (logits[j, None, :] > raw[:, None]).sum(-1) + 1
                estimate = raw.softmax(-1)
                out[i] = {
                    "logits": raw.tolist(),
                    "log_probs": (raw - norm[j]).tolist(),
                    "candidate_probs": estimate.tolist(),
                    "ranks": rank.tolist(),
                    "argmax": int(argmax[j]),
                }
    missing = [i for i, r in enumerate(out) if r is None]
    if missing:
        scores = batch_scores(model, [specs[i] for i in missing], device, 8)
        for i, r in zip(missing, scores, strict=True):
            x = torch.tensor(r)
            out[i] = {
                "logits": None,
                "log_probs": r,
                "candidate_probs": x.softmax(-1).tolist(),
                "ranks": None,
                "argmax": None,
            }
    return out


def episode_margins(rows):
    pairs = []
    by_id = {r["id"]: r for r in rows}
    clusters = defaultdict(list)
    for r in rows:
        if r["variant"] == "core":
            clusters[r["family"], r["task"], r["format"]].append(r)
        else:
            clean = by_id[r["id"].replace(f"/{r['variant']}/", "/core/")]
            pairs.append(
                {
                    "family": r["family"],
                    "task": r["task"],
                    "format": r["format"],
                    "kind": r["variant"],
                    "left": clean["id"],
                    "right": r["id"],
                    "correct_margin_change": r["margin"] - clean["margin"],
                }
            )
    from itertools import combinations

    for key, records in clusters.items():
        for a, b in combinations(records, 2):
            if a["options"] != b["options"]:
                raise ValueError("query switches require the same slate")
            x, y = a["options"].index(a["answer"]), a["options"].index(b["answer"])
            pairs.append(
                {
                    "family": key[0],
                    "task": key[1],
                    "format": key[2],
                    "kind": "query_switch",
                    "left": a["id"],
                    "right": b["id"],
                    "counterfactual_contrast": (b["log_probs"][y] - b["log_probs"][x])
                    - (a["log_probs"][y] - a["log_probs"][x]),
                }
            )
    return pairs


def screen(args, registry, tokens, meta):
    t0 = time.monotonic()
    prep, prep_sha = sealed(args.prepared)
    color_only = args.pairwise_color_control
    permitted = (
        ("gg_confirmation",) if color_only else ("discovery", "behavior_confirmation", "gg_n2")
    )
    expected = dict(meta)
    if color_only:
        # Seal from the original N1/N5 pairwise cohort generator.
        expected["naturalDriverSha256"] = (
            "84c5775bafab7454c605cb6ee1e939bc4c875a9dc36a0a3ba4ed5425079b97d8"
        )
    if any(prep.get(k) != v for k, v in expected.items()) or prep["split"] not in permitted:
        raise ValueError("active configuration or split is incompatible")
    if (color_only or prep["split"] in ("behavior_confirmation", "gg_n2")) and (
        args.limit_families or not args.freeze or sealed(args.freeze)[1] != prep["freezeSha256"]
    ):
        raise ValueError("confirmation requires all independent families and its frozen decision")
    rows = list(jsonl(args.prepared / "cohort.jsonl"))
    if color_only:
        rows = [r for r in rows if r["task"] == "n5_color"]
        if len({r["family"] for r in rows}) < 24:
            raise ValueError("color control requires the independent 24-family cohort")
    families = sorted({r["family"] for r in rows})
    if args.limit_families is not None:
        if not 1 <= args.limit_families < len(families):
            raise ValueError("benchmark family limit out of range")
        families = families[: args.limit_families]
        rows = [r for r in rows if r["family"] in families]
    model = args.model
    unit = load_frozen_v3_model(registry[model], "cuda", local_files_only=True)
    tok = tokens[model]
    mod = unit.forward_model
    specs = [r["native"][model] for r in rows]
    print(model, f"{len(rows)} cases on {torch.cuda.get_device_name()}", flush=True)
    estimates = score_single(mod, specs, "cuda")
    priors = score_single(mod, [r["prior"] for r in specs], "cuda")
    print("literal and prior complete", flush=True)
    subset = {}
    for i, r in enumerate(rows):
        if r["variant"] == "core":
            subset.setdefault((r["family"], r["task"], r["format"]), i)
    chosen = list(subset.values())
    free = greedy(mod, tok, [specs[i]["ids"] for i in chosen], "cuda", 12, max_new_tokens=8)
    print("free diagnostic complete", flush=True)
    key = (
        "id",
        "family",
        "task",
        "format",
        "variant",
        "entity",
        "event",
        "options",
        "answer",
        "source_slot",
        "common_single",
    )
    scored = []
    for r, n, p, prior in zip(rows, specs, estimates, priors, strict=True):
        i = r["options"].index(r["answer"])
        counts = [
            sum(
                tuple(n["ids"][j : j + len(t)]) == tuple(t)
                for j in range(n["source_prefix"] + 1 - len(t) + 1)
            )
            for t in n["answers"]
        ]
        lp = p["log_probs"]
        scored.append(
            {
                **{k: r[k] for k in key},
                **p,
                "correct": design.top_accuracy(lp, i),
                "rank": p["ranks"][i] if p["ranks"] else None,
                "answer_lengths": [len(a) for a in n["answers"]],
                "margin": lp[i] - max(q for j, q in enumerate(lp) if j != i),
                "baselines": design.shortcuts(r, prior["log_probs"], counts),
                "prior_log_probs": prior["log_probs"],
                "candidate_token_counts": counts,
                "free": None,
            }
        )
    for i, (decoded, _, toks) in zip(chosen, free, strict=True):
        r = scored[i]
        stripped = decoded.lstrip()
        answer = r["answer"]
        remainder = stripped[len(answer) :]
        good = stripped.startswith(answer) and (not remainder or not remainder[0].isalpha())
        r["free"] = {"text": decoded, "ids": toks, "starts_with_target": good}
    args.output.mkdir(parents=True, exist_ok=False)
    _write_jsonl(args.output / "scores.jsonl", scored)
    _write_jsonl(args.output / "pair_margins.jsonl", episode_margins(scored))
    table = design.tables(scored)
    write_json(
        args.output / "summary.json",
        {
            "tasks": table,
            "free": paired_bootstrap(
                (r["family"], float(r["free"]["starts_with_target"]))
                for r in scored
                if r["free"] is not None
            ),
        },
    )
    seal(
        args.output,
        {
            **meta,
            "split": prep["split"],
            "model": model,
            "preparedDriverSha256": prep["naturalDriverSha256"],
            "taskFilter": "n5_color" if color_only else None,
            "preparedSha256": prep_sha,
            "freezeSha256": prep["freezeSha256"],
            "benchmark": args.limit_families is not None,
            "rows": len(rows),
            "families": families,
            "seconds": time.monotonic() - t0,
            "gpu": torch.cuda.get_device_name(),
            "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(),
            "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        },
        ["scores.jsonl", "pair_margins.jsonl", "summary.json"],
    )


def decide(args):
    screens, results, hashes = [], {}, []
    for path in args.screens:
        man, sha = sealed(path)
        if (
            man["dataset"] != DATASET
            or man["benchmark"]
            or man["split"] != args.split
            or man["rule"] != design.RULE
        ):
            raise ValueError("invalid screen for admission")
        results[man["model"]] = json.loads((path / "summary.json").read_text())["tasks"]
        screens.append(man)
        hashes.append(sha)
    expected = set(design.GG_MODELS) if args.split == "gg_n2" else set(MODEL_ORDER)
    if (
        len(screens) != len(expected)
        or set(results) != expected
        or len({m["preparedSha256"] for m in screens}) != 1
    ):
        raise ValueError("requires three models on identical sealed inputs")
    tasks = design.PRIORITY
    lock_sha = None
    if args.split == "behavior_confirmation":
        if not args.freeze:
            raise ValueError("confirmation requires a discovery decision")
        lock, lock_sha = sealed(args.freeze)
        if any(m["freezeSha256"] != lock_sha for m in screens):
            raise ValueError("confirmation outcomes use a different nomination")
        tasks = tuple(lock["qualified"])
    if args.split == "gg_n2":
        if not args.freeze:
            raise ValueError("pairwise N2 requires registration")
        lock, lock_sha = sealed(args.freeze)
        if lock["split"] != "gg_admission" or any(m["freezeSha256"] != lock_sha for m in screens):
            raise ValueError("pairwise N2 results do not share their registration")
        tasks = ("n2_four", "n2_three")
    failures = {
        t: {
            m: design.failures(t, v.get(t, {}).get("primary"), design.SPLITS[args.split])
            for m, v in results.items()
        }
        for t in tasks
    }
    qualified = [t for t in tasks if all(not failures[t][m] for m in expected)]
    top = next(iter(qualified), None)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(
        args.output / "decision.json",
        {"qualified": qualified, "selected": top, "failures": failures},
    )
    seal(
        args.output,
        {
            "dataset": DATASET,
            "split": args.split,
            "rule": design.RULE,
            "naturalDesignSha256": screens[0]["naturalDesignSha256"],
            "screens": hashes,
            "preparedSha256": screens[0]["preparedSha256"],
            "qualified": qualified,
            "selected": top,
            "discoveryLockSha256": lock_sha,
        },
        ["decision.json"],
    )
    print(
        json.dumps({"qualified": qualified, "selected": top, "failures": failures}, sort_keys=True)
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(dest="command", required=True)
    prep = modes.add_parser("prepare")
    prep.add_argument("--split", choices=design.SPLITS, required=True)
    score = modes.add_parser("screen")
    score.add_argument("--model", choices=MODEL_ORDER, required=True)
    score.add_argument("--prepared", type=Path, required=True)
    score.add_argument("--limit-families", type=int)
    score.add_argument("--pairwise-color-control", action="store_true")
    dec = modes.add_parser("decide")
    dec.add_argument(
        "--split", choices=("discovery", "behavior_confirmation", "gg_n2"), required=True
    )
    dec.add_argument("--screens", nargs="+", type=Path, required=True)
    for c in (prep, score, dec):
        c.add_argument("--output", type=Path, required=True)
        c.add_argument("--freeze", type=Path)
        if c is not dec:
            c.add_argument("--config", type=Path, required=True)
    args = p.parse_args()
    if args.command == "decide":
        decide(args)
    else:
        registry, tokens, meta = reference(args.config)
        if args.command == "prepare":
            prepare(args, tokens, meta)
        else:
            screen(args, registry, tokens, meta)


if __name__ == "__main__":
    main()
