"""Test whether the native chat format resolves early stopping on discovery prompts."""

from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

import torch

from aspd.multimodel.cli.evaluate_phase3_temporal import (
    batch_scores,
    greedy,
    metadata,
)
from aspd.multimodel.cli.evaluate_temporal_format import jsonl, seal, sealed
from aspd.multimodel.cli.prepare_aspd_v3_induction import _write_jsonl
from aspd.multimodel.posthoc.artifacts import sha256_file, write_json
from aspd.multimodel.v3.deep_temporal import paired_bootstrap
from aspd.multimodel.v3.models import load_frozen_v3_model
from aspd.multimodel.v3.phase3_temporal import normalize_generated, top_accuracy


def chat_record(tokenizer, plain_prompt, choices):
    user_text, suffix = plain_prompt.rsplit("\n", 1)
    if suffix != "Answer:":
        raise ValueError("diagnostic requires the frozen plain prompt shape")
    messages = [{"role": "user", "content": user_text}]
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = tokenizer(rendered, add_special_tokens=False)["input_ids"]
    if ids != tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True):
        raise ValueError("rendered chat tokens differ from native template")
    answers = []
    for option in choices:
        full = tokenizer(rendered + option, add_special_tokens=False)["input_ids"]
        if full[: len(ids)] != ids or len(full) <= len(ids):
            raise ValueError(f"native chat answer retokenizes final prompt tokens: {option!r}")
        answers.append(full[len(ids) :])
    if any(
        a[: len(b)] == b for i, a in enumerate(answers) for j, b in enumerate(answers) if i != j
    ):
        raise ValueError("chat answer token suffixes are not distinct")
    return {"ids": ids, "answers": answers, "rendered": rendered}


def assess(rows, scores):
    levels = {}
    for level in sorted({row["level"] for row in rows}):
        subset = [
            (row, score) for row, score in zip(rows, scores, strict=True) if row["level"] == level
        ]
        cells = {}
        for key in (
            "literal",
            "free",
            "format_compliance",
            "first_eos",
            "literal_minus_plain",
            "free_minus_plain",
        ):
            cells[key] = paired_bootstrap(
                (row["family"], float(score[key])) for row, score in subset
            )
        levels[str(level)] = cells
    return levels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--plain", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--model", choices=("gemma", "smol", "granite"), required=True)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()

    began = time.monotonic()
    man, prep_sha = sealed(args.prepared)
    registry, tokenizers, ref = metadata(args.config)
    if (
        man["dataset"] != ref["dataset"]
        or man["split"] != "discovery"
        or man["models"] != ref["models"]
    ):
        raise ValueError("answer format diagnostic must use the frozen discovery inputs")
    rows = [r for r in jsonl(args.prepared / "cohort.jsonl") if r["variant"] == "core"]
    tok = tokenizers[args.model]
    specs = [chat_record(tok, row["prompt"], row["choices"]) for row in rows]
    if args.audit_only:
        print(
            json.dumps(
                {
                    "model": args.model,
                    "rows": len(rows),
                    "distinct_families": len({r["family"] for r in rows}),
                    "max_prompt_tokens": max(len(s["ids"]) for s in specs),
                }
            )
        )
        return

    if not args.plain or not args.output:
        parser.error("a measured plain-format comparator and fresh output are required")
    plain, plain_sha = sealed(args.plain)
    if (plain["split"], plain["model"], plain["preparedSha256"], plain["benchmark"]) != (
        "discovery",
        args.model,
        prep_sha,
        False,
    ):
        raise ValueError("diagnostic must use the full sealed plain-mode comparison")
    original = {row["id"]: row for row in jsonl(args.plain / "scores.jsonl")}
    unit = load_frozen_v3_model(registry[args.model], "cuda", local_files_only=True)
    eos = unit.forward_model.generation_config.eos_token_id
    eos = [eos] if isinstance(eos, int) else list(eos or [tok.eos_token_id])
    hardware = {}
    for batch_stage, indices in (
        (
            "benchmark",
            [
                i
                for i, r in enumerate(rows)
                if r["family"] in sorted({x["family"] for x in rows})[:2]
            ],
        ),
        (
            "remaining",
            [
                i
                for i, r in enumerate(rows)
                if r["family"] not in sorted({x["family"] for x in rows})[:2]
            ],
        ),
    ):
        selected = [specs[i] for i in indices]
        t0 = time.monotonic()
        prob = batch_scores(unit.forward_model, selected, "cuda", 8)
        generated = greedy(unit.forward_model, tok, [s["ids"] for s in selected], "cuda", 8)
        for i, spec, lp, (raw, line, generated_ids) in zip(
            indices, selected, prob, generated, strict=True
        ):
            row = rows[i]
            base = original[row["id"]]
            predicted, _ = normalize_generated(line, row["field"])
            _, compliant = normalize_generated(raw, row["field"])
            literal = top_accuracy(lp, row["choices"].index(row["answer"]))
            free = int(predicted == row["answer"])
            specs[i] = {
                "id": row["id"],
                "family": row["family"],
                "level": row["level"],
                "format": row["format"],
                "field": row["field"],
                "answer": row["answer"],
                "choices": row["choices"],
                "chat_prompt": spec["rendered"],
                "prompt_ids": spec["ids"],
                "answer_ids": spec["answers"],
                "chat_log_probabilities": lp,
                "plain_log_probabilities": base["log_probabilities"],
                "literal": literal,
                "free": free,
                "decoded": raw,
                "generated_ids": generated_ids,
                "predicted": predicted,
                "plain_decoded": base["free_raw"],
                "plain_generated_ids": base["free_tokens"],
                "first_eos": bool(generated_ids and generated_ids[0] in eos),
                "format_compliance": compliant,
                "literal_minus_plain": literal - base["scored"]["literal"],
                "free_minus_plain": free - base["scored"]["free"],
            }
        hardware[batch_stage] = {
            "rows": len(indices),
            "seconds": time.monotonic() - t0,
            "gpu_reserved_bytes": torch.cuda.max_memory_reserved(),
        }
        print(batch_stage, hardware[batch_stage], flush=True)
    args.output.mkdir(exist_ok=False, parents=True)
    _write_jsonl(args.output / "scores.jsonl", specs)
    write_json(args.output / "summary.json", assess(rows, specs))
    seal(
        args.output,
        {
            "experiment": "phase-iii-chat-format-diagnostic",
            "model": args.model,
            "split": "discovery",
            "preparedSha256": prep_sha,
            "plainSha256": plain_sha,
            "diagnosticOnly": True,
            "criteriaForPrimaryUnchanged": man["criteria"],
            "checkpointSha256": man["checkpointSha256"],
            "modelIdentity": man["models"][args.model],
            "diagnosticSourceSha256": sha256_file(Path(__file__)),
            "seconds": time.monotonic() - began,
            "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "hardware": hardware,
            "eos_token_ids": eos,
        },
        ["scores.jsonl", "summary.json"],
    )


if __name__ == "__main__":
    main()
