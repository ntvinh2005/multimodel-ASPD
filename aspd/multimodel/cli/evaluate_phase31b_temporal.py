"""Prepare and measure prospective native-chat temporal selection."""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import time
from pathlib import Path

import torch

from aspd.multimodel.cli.evaluate_deep_temporal import contract
from aspd.multimodel.cli.evaluate_phase3_temporal import batch_scores, greedy
from aspd.multimodel.cli.evaluate_temporal_format import jsonl, seal, sealed
from aspd.multimodel.cli.prepare_aspd_v3_induction import _write_jsonl
from aspd.multimodel.posthoc.artifacts import sha256_file, write_json
from aspd.multimodel.v3 import phase31b_temporal as d
from aspd.multimodel.v3.induction import MODEL_ORDER
from aspd.multimodel.v3.models import load_frozen_v3_model

DATASET = "phase-iii-1b-temporal-recovery-v1"
SYSTEM = (
    "Knowledge Cutoff Date: April 2024.\nToday's Date: November 30, 2026.\n"
    "You are Granite, developed by IBM. You are a helpful AI assistant."
)
LABELS = "ABCD"


def chat(tok, model, prompt, answers, spans=None):
    messages = [{"role": "user", "content": prompt}]
    if model == "granite":
        messages.insert(0, {"role": "system", "content": SYSTEM})
    rendered = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    encoded = tok(rendered, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoded["input_ids"]
    if ids != tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True):
        raise ValueError("native chat render roundtrip failed")
    tails = []
    for answer in answers:
        whole = tok(rendered + answer, add_special_tokens=False)["input_ids"]
        if whole[: len(ids)] != ids or len(whole) <= len(ids):
            raise ValueError(f"non-prefix continuation {model}/{answer}")
        tails.append(whole[len(ids) :])
    if any(a[: len(b)] == b for i, a in enumerate(tails) for j, b in enumerate(tails) if i != j):
        raise ValueError("candidate suffixes overlap")
    result = {"ids": ids, "answers": tails}
    if spans is not None:
        base = rendered.index(prompt)
        points = {}
        offset = encoded["offset_mapping"]
        for name, (start, end) in spans.items():
            begin, stop = base + start, base + end
            indices = [
                i for i, (s, e) in enumerate(offset) if s < e and max(s, begin) < min(e, stop)
            ]
            if not indices:
                raise ValueError(f"empty native span {name}")
            last = indices[-1]
            exact = (
                offset[last][1] == stop
                and tok(rendered[:stop], add_special_tokens=False)["input_ids"] == ids[: last + 1]
            )
            points[name] = {
                "indices": indices,
                "tokens": [ids[i] for i in indices],
                "exact_end": exact,
            }
        result |= {
            "rendered": rendered,
            "user_offset": base,
            "spans": points,
            "receiver": len(ids) - 1,
        }
    return result


def reference(config):
    registry, tokens, ref = contract(config)
    meta = {
        "dataset": DATASET,
        "models": ref["models"],
        "checkpointSha256": ref["checkpointSha256"],
        "configSha256": ref["configSha256"],
        "rules": d.RULE,
        "graniteSystem": SYSTEM,
        "phase31bDesignSha256": sha256_file(Path(d.__file__)),
        "driverSha256": sha256_file(Path(__file__)),
        "chatTemplateSha256": {
            m: hashlib.sha256(t.chat_template.encode()).hexdigest() for m, t in tokens.items()
        },
    }
    return registry, tokens, meta


def text_answers(row):
    return (
        row["options"]
        if row["is_year"]
        else [d.render_date(x, "day_first") for x in row["options"]]
    )


def encode(row, tokens):
    spans = row["spans"] | {"completed_source": (len(row["context"]) - 1, len(row["context"]))}
    opts = text_answers(row)
    native = {m: chat(tok, m, row["prompt"], opts, spans) for m, tok in tokens.items()}
    shared = {}
    for role, (_, stop) in spans.items():
        if all(n["spans"][role]["exact_end"] for n in native.values()):
            prefix = hashlib.sha256(row["prompt"][:stop].encode()).hexdigest()
            identifier = f"{DATASET}/{row['split']}\0{row['id']}\0{stop}\0{prefix}"
            shared[role] = hashlib.sha256(identifier.encode()).hexdigest()
    return {**row, "native": native, "shared_source_text_anchors": shared}


def prepare(args, tokens, meta):
    selected = None
    lock_sha = None
    tasks = (*d.PRIMARY, *d.DIAGNOSTIC)
    if args.split == "confirmation":
        if args.freeze is None:
            raise ValueError("fresh confirmation requires frozen discovery selection")
        lock, lock_sha = sealed(args.freeze)
        if (lock["dataset"], lock["split"], lock["rules"], lock["phase31bDesignSha256"]) != (
            DATASET,
            "discovery",
            d.RULE,
            meta["phase31bDesignSha256"],
        ) or lock["decision"]["primary_task"] is None:
            raise ValueError("discovery does not authorize confirmation")
        selected = lock["decision"]
        tasks = tuple(selected["confirm_tasks"])
    rows = [encode(row, tokens) for row in d.generate(args.split, tasks)]
    args.output.mkdir(parents=True, exist_ok=False)
    _write_jsonl(args.output / "cohort.jsonl", rows)
    write_json(
        args.output / "design.json",
        {
            "rules": d.RULE,
            "split": args.split,
            "tasks": tasks,
            "families": len({r["family"] for r in rows}),
            "rows": len(rows),
            "selected": selected,
            "coverage": {
                m: sum(row["native"][m]["spans"]["completed_source"]["exact_end"] for row in rows)
                for m in MODEL_ORDER
            },
        },
    )
    seal(
        args.output,
        {**meta, "split": args.split, "tasks": tasks, "freezeSha256": lock_sha},
        ["cohort.jsonl", "design.json"],
    )


def label_specs(rows, tok, model):
    specs, keys, starts = [], [], [0]
    for row in rows:
        values = text_answers(row)
        labels = LABELS[: len(values)]
        if len(values) > 1:
            for i in range(len(values)):
                rotation = values[i:] + values[:i]
                prompt = (
                    row["prompt"]
                    + "\nChoose the letter for the answer below. Reply with that letter only.\n"
                )
                prompt += "\n".join(
                    f"{label}. {v}" for label, v in zip(labels, rotation, strict=True)
                )
                specs.append(chat(tok, model, prompt, labels))
                keys.append(rotation.index(values[row["options"].index(row["answer"])]))
        starts.append(len(specs))
    return specs, keys, starts


def screen(args, registry, tokens, meta):
    t0 = time.monotonic()
    prepared, sha = sealed(args.prepared)
    if any(prepared.get(k) != v for k, v in meta.items()):
        raise ValueError("preparation and active code/config do not match")
    if prepared["split"] == "confirmation" and (args.limit_families or args.freeze is None):
        raise ValueError("confirmation must use all fresh families and the frozen decision")
    if args.freeze is not None and sealed(args.freeze)[1] != prepared["freezeSha256"]:
        raise ValueError("wrong confirmation decision")
    rows = list(jsonl(args.prepared / "cohort.jsonl"))
    all_families = sorted({r["family"] for r in rows})
    if args.limit_families is not None:
        if not 1 <= args.limit_families < len(all_families):
            raise ValueError("benchmark family limit out of bounds")
        rows = [r for r in rows if r["family"] in all_families[: args.limit_families]]
    tok = tokens[args.model]
    unit = load_frozen_v3_model(registry[args.model], "cuda", local_files_only=True)
    model = unit.forward_model
    print(args.model, len(rows), "prompts", flush=True)
    native = [r["native"][args.model] for r in rows]
    literal = batch_scores(model, native, "cuda", 8)
    priors = batch_scores(
        model, [chat(tok, args.model, r["prompt_prior"], text_answers(r)) for r in rows], "cuda", 8
    )
    print("literal and source-free priors complete", flush=True)
    generations = greedy(
        model, tok, [r["ids"] for r in native], "cuda", 8, max_new_tokens=d.RULE["free_limit"]
    )
    print("greedy complete", flush=True)
    specs, keys, starts = label_specs(rows, tok, args.model)
    label = batch_scores(model, specs, "cuda", 8)
    print("rotated labels complete", flush=True)
    scored = []
    fields = (
        "id",
        "family",
        "task",
        "variant",
        "format",
        "entity",
        "event",
        "source_slot",
        "source_date",
        "options",
        "answer",
    )
    for i, (row, spec, lp, prior, generation) in enumerate(
        zip(rows, native, literal, priors, generations, strict=True)
    ):
        raw, _, tokens_out = generation
        right = row["options"].index(row["answer"])
        good, strict, category = d.classify(row, raw)
        a, b = starts[i : i + 2]
        labels = [d.top_accuracy(v, k) for v, k in zip(label[a:b], keys[a:b], strict=True)]
        scored.append(
            {
                **{f: row[f] for f in fields},
                "literal": d.top_accuracy(lp, right),
                "free": int(good),
                "compliance": int(strict),
                "category": category,
                "raw": raw,
                "generated_tokens": tokens_out,
                "log_probabilities": lp,
                "prior_log_probabilities": prior,
                "answer_lengths": [len(a) for a in spec["answers"]],
                "margin": lp[right] - max(p for j, p in enumerate(lp) if right != j)
                if len(lp) > 1
                else None,
                "label": sum(labels) / len(labels) if labels else 1.0,
                "label_evaluated": bool(labels),
                "label_log_probabilities": label[a:b],
                "label_correct_indices": keys[a:b],
                "baselines": d.baselines(row, prior),
            }
        )
    args.output.mkdir(parents=True, exist_ok=False)
    _write_jsonl(args.output / "scores.jsonl", scored)
    write_json(args.output / "summary.json", d.summarize(scored))
    seal(
        args.output,
        {
            **meta,
            "preparedSha256": sha,
            "split": prepared["split"],
            "freezeSha256": prepared["freezeSha256"],
            "model": args.model,
            "benchmark": args.limit_families is not None,
            "families": len({r["family"] for r in rows}),
            "rows": len(rows),
            "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(),
            "seconds": time.monotonic() - t0,
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        },
        ["scores.jsonl", "summary.json"],
    )


def decision_from_failures(failed):
    passed = {
        t: all(not failures for failures in by_model.values()) for t, by_model in failed.items()
    }
    for task, outcome in (("p2", "A"), ("p3_event", "B"), ("p1", "D")):
        if passed[task]:
            compare = task == "p1" and passed["p3_entity"]
            return {
                "outcome": "C" if compare else outcome,
                "primary_task": task,
                "confirm_tasks": [task, "p3_entity"] if compare else [task],
            }
    return {"outcome": "E", "primary_task": None, "confirm_tasks": []}


def decide(args):
    manifests, results = [], {}
    for path in args.screens:
        m, h = sealed(path)
        if (
            m["dataset"] != DATASET
            or m["split"] != args.split
            or m["benchmark"]
            or m["rules"] != d.RULE
        ):
            raise ValueError("decision requires original rules and all families")
        results[m["model"]] = json.loads((path / "summary.json").read_text())
        manifests.append((m, h))
    if set(results) != set(MODEL_ORDER) or len({m["preparedSha256"] for m, _ in manifests}) != 1:
        raise ValueError("requires all three models on the same preparation")
    count = d.SPLITS[args.split]
    failed = {
        task: {m: d.failures(tables.get(task), task, count) for m, tables in results.items()}
        for task in d.PRIMARY
    }
    decision = decision_from_failures(failed)
    if args.split == "confirmation":
        if not args.freeze:
            raise ValueError("requires frozen discovery decision")
        lock, digest = sealed(args.freeze)
        if any(m["freezeSha256"] != digest for m, _ in manifests):
            raise ValueError("confirmation measured a different lock")
        selected = lock["decision"]["primary_task"]
        if decision["primary_task"] not in (selected, None):
            raise ValueError("confirmation cannot switch the primary task")
        decision["discovery_primary_task"] = selected
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "decision.json", {**decision, "failures": failed})
    seal(
        args.output,
        {
            "dataset": DATASET,
            "split": args.split,
            "rules": d.RULE,
            "phase31bDesignSha256": manifests[0][0]["phase31bDesignSha256"],
            "decision": decision,
            "source_preparation": manifests[0][0]["preparedSha256"],
            "screens": [h for _, h in manifests],
        },
        ["decision.json"],
    )
    print(json.dumps({**decision, "failures": failed}, sort_keys=True))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="cmd", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--split", choices=d.SPLITS, required=True)
    run = commands.add_parser("screen")
    run.add_argument("--model", choices=MODEL_ORDER, required=True)
    run.add_argument("--prepared", type=Path, required=True)
    run.add_argument("--limit-families", type=int)
    dec = commands.add_parser("decide")
    dec.add_argument("--split", choices=d.SPLITS, required=True)
    dec.add_argument("--screens", type=Path, nargs=3, required=True)
    for c in (prep, run, dec):
        c.add_argument("--freeze", type=Path)
        c.add_argument("--output", type=Path, required=True)
        if c is not dec:
            c.add_argument("--config", type=Path, required=True)
    args = p.parse_args()
    if args.cmd == "decide":
        decide(args)
    else:
        registry, tokens, meta = reference(args.config)
        if args.cmd == "prepare":
            prepare(args, tokens, meta)
        else:
            screen(args, registry, tokens, meta)


if __name__ == "__main__":
    main()
