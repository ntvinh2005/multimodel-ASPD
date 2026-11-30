"""Prepare and measure frozen Phase III native behavioral retrieval."""

from __future__ import annotations

import argparse
import json
import resource
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch

from aspd.multimodel.cli.evaluate_deep_temporal import contract, prefix_write
from aspd.multimodel.cli.evaluate_temporal_format import jsonl, seal, sealed
from aspd.multimodel.cli.prepare_aspd_v3_induction import _write_jsonl
from aspd.multimodel.posthoc.artifacts import sha256_file, write_json
from aspd.multimodel.v3 import phase3_temporal as design
from aspd.multimodel.v3.alignment import align_canonical_text
from aspd.multimodel.v3.deep_temporal import paired_bootstrap
from aspd.multimodel.v3.induction import MODEL_ORDER
from aspd.multimodel.v3.models import load_frozen_v3_model

DATASET = "phase-iii-temporal-retrieval-v1"


def candidates(tokenizer, prompt, answers):
    ids = tokenizer(prompt, add_special_tokens=True)["input_ids"]
    tails = []
    for answer in answers:
        full = tokenizer(prompt + " " + answer, add_special_tokens=True)["input_ids"]
        if full[: len(ids)] != ids or len(full) <= len(ids):
            raise ValueError(f"retokenized prefix for {answer!r} after {prompt[-36:]!r}")
        tails.append(full[len(ids) :])
    if any(a[: len(b)] == b for i, a in enumerate(tails) for j, b in enumerate(tails) if i != j):
        raise ValueError("ambiguous answer token continuations")
    return {"ids": ids, "answers": tails}


def encode(row, tokenizers):
    prompt = row["prompt"]
    anchors = align_canonical_text(
        prompt,
        document_id=row["id"],
        source_group=DATASET + "/" + row["split"],
        tokenizers=tokenizers,
        model_order=MODEL_ORDER,
    )
    at = {a.character_boundary: a for a in anchors.anchors}
    boundaries = {key: end for key, (_, end) in row["spans"].items()}
    boundaries.update({"completed_source": len(row["context"]), "answer_query": len(prompt)})
    points = {key: at[end] for key, end in boundaries.items() if end in at}
    if not {"completed_source", "answer_query"} <= points.keys():
        raise ValueError(f"unavailable final source/query coordinate for {row['id']}")
    native = {}
    for key, tok in tokenizers.items():
        lit = candidates(tok, prompt, row["choices"])
        ids = lit["ids"]
        if tuple(ids) != anchors.tokenized[key].input_ids:
            raise ValueError("tokenizer changed while aligning prompt")
        enc = tok(prompt, add_special_tokens=True, return_offsets_mapping=True)
        spans = {}
        for role, (begin, end) in row["spans"].items():
            indices = [
                i
                for i, (a, b) in enumerate(enc["offset_mapping"])
                if a < b and max(begin, a) < min(end, b)
            ]
            if not indices:
                raise ValueError(f"empty native span {role} for {row['id']}/{key}")
            spans[role] = {"indices": indices, "tokens": [ids[i] for i in indices]}
        positions = {role: point.positions[key].token_index for role, point in points.items()}
        if (
            tok(row["context"], add_special_tokens=True)["input_ids"]
            != ids[: positions["completed_source"] + 1]
        ):
            raise ValueError("query retokenized an earlier source coordinate")
        if positions["answer_query"] != len(ids) - 1:
            raise ValueError("answer-query token does not end the model input")
        native[key] = {"literal": lit, "spans": spans, "positions": positions}
    return {
        **row,
        "anchors": {role: point.anchor_id for role, point in points.items()},
        "models": native,
    }


def metadata(config):
    registry, toks, ref = contract(config)
    return (
        registry,
        toks,
        {
            "dataset": DATASET,
            "models": ref["models"],
            "checkpointSha256": ref["checkpointSha256"],
            "configSha256": ref["configSha256"],
            "behaviorSourceSha256": sha256_file(Path(__file__)),
            "behaviorDesignSha256": sha256_file(Path(design.__file__)),
            "criteria": design.CRITERIA,
        },
    )


def prepare(args, tokenizers, ref):
    if args.split == "discovery" and args.freeze:
        raise ValueError("discovery preparation does not consume a freeze")
    if args.split == "behavior_confirmation":
        lock, _ = sealed(args.freeze)
        levels = (lock["level"],)
        if (
            lock["dataset"] != DATASET
            or lock["behaviorDesignSha256"] != ref["behaviorDesignSha256"]
        ):
            raise ValueError("behavior lock is for another design")
    else:
        levels = design.LEVELS
    # Circuit and prediction cohorts are generated separately so benchmark jobs never open them.
    rows = [encode(r, tokenizers) for r in design.generate(args.split, levels)]
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("duplicate prepared records")
    signatures = defaultdict(set)
    for r in rows:
        for model, rec in r["models"].items():
            end = rec["positions"]["completed_source"]
            signatures[model, r["family"], r["level"], r["format"], r["variant"]].add(
                tuple(rec["literal"]["ids"][: end + 1])
            )
    if any(len(v) != 1 for v in signatures.values()):
        raise ValueError("factorial queries require identical native source prefixes")
    args.output.mkdir(exist_ok=False, parents=True)
    _write_jsonl(args.output / "cohort.jsonl", rows)
    counts = Counter((r["level"], r["format"], r["variant"]) for r in rows)
    write_json(
        args.output / "audit.json",
        {
            "families": len({r["family"] for r in rows}),
            "rows": len(rows),
            "counts": [
                {"level": level, "format": fmt, "variant": v, "rows": n}
                for (level, fmt, v), n in sorted(counts.items())
            ],
            "native_prefix_groups": len(signatures),
            "shared_anchor_coverage": dict(Counter(k for r in rows for k in r["anchors"])),
            "ambiguous_answer_source_rows": sum(len(r["matching_source_slots"]) != 1 for r in rows),
        },
    )
    seal(
        args.output,
        {**ref, "split": args.split, "levels": list(levels)},
        ["cohort.jsonl", "audit.json"],
    )


@torch.inference_mode()
def batch_scores(model, specs, device, batch_size):
    """Score the full suffix using same-length, no-padding batches."""
    buckets = defaultdict(list)
    result = [[0.0] * len(s["answers"]) for s in specs]
    for i, spec in enumerate(specs):
        for j, answer in enumerate(spec["answers"]):
            inp = spec["ids"] + answer[:-1]
            buckets[len(inp), len(answer)].append((i, j, inp, answer))
    for (_, n), group in sorted(buckets.items()):
        for start in range(0, len(group), batch_size):
            block = group[start : start + batch_size]
            x = torch.tensor([r[2] for r in block], device=device)
            y = torch.tensor([r[3] for r in block], device=device)
            logits = model(input_ids=x, use_cache=False, logits_to_keep=n, return_dict=True).logits
            values = logits.float().log_softmax(-1).gather(-1, y[..., None]).sum((1, 2)).tolist()
            for (i, j, _, _), value in zip(block, values, strict=True):
                result[i][j] = value
    return result


@torch.inference_mode()
def greedy(model, tokenizer, rows, device, batch_size, *, max_new_tokens=12):
    """Use exact-length batches and deterministic free continuation from the scored prefix."""
    buckets = defaultdict(list)
    for i, row in enumerate(rows):
        buckets[len(row)].append((i, row))
    output = [None] * len(rows)
    stop = model.generation_config.eos_token_id
    if stop is None:
        stop = tokenizer.eos_token_id
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    for length, group in sorted(buckets.items()):
        for start in range(0, len(group), batch_size):
            block = group[start : start + batch_size]
            x = torch.tensor([r[1] for r in block], device=device)
            gen = model.generate(
                input_ids=x,
                attention_mask=torch.ones_like(x),
                do_sample=False,
                num_beams=1,
                max_new_tokens=max_new_tokens,
                eos_token_id=stop,
                pad_token_id=pad,
            )
            for (i, _), suffix in zip(block, gen[:, length:].tolist(), strict=True):
                decoded = tokenizer.decode(
                    suffix, skip_special_tokens=True, clean_up_tokenization_spaces=False
                )
                # An answer is the first completed nonempty line. Keep the raw suffix for compliance audits.
                lines = decoded.lstrip().splitlines()
                output[i] = (decoded, lines[0] if lines else "", suffix)
    return output


def label_copy_specs(tokenizer):
    questions = []
    for n in range(2, 5):
        options = design.LABELS[:n]
        for answer in options:
            prefix = (
                f"Copy this option letter: {answer}.\nAnswer with the option letter only.\nAnswer:"
            )
            questions.append((n, answer, candidates(tokenizer, prefix, options)))
    return questions


def audit_prefix(unit, rows, device, model_key):
    by_prefix = defaultdict(list)
    for r in rows:
        if r["variant"] == "core" and r["level"] >= 3:
            rec = r["models"][model_key]
            by_prefix[r["family"], r["level"], r["format"], len(rec["literal"]["ids"])].append(r)
    audit = []
    for block in by_prefix.values():
        if len(block) < 2:
            continue
        left, right = block[:2]
        x, y = (r["models"][model_key] for r in (left, right))
        end = x["positions"]["completed_source"]
        if end != y["positions"]["completed_source"]:
            raise ValueError("completed source positions disagree")
        a = prefix_write(unit, x["literal"]["ids"], end, device)
        b = prefix_write(unit, y["literal"]["ids"], end, device)
        audit.append(
            {
                "rows": [left["id"], right["id"]],
                "anchors": [
                    left["anchors"]["completed_source"],
                    right["anchors"]["completed_source"],
                ],
                "position": end,
                "sequence_length": len(x["literal"]["ids"]),
                "per_layer_max_abs": (a - b).abs().amax(-1).tolist(),
            }
        )
        if len(audit) == 8:
            break
    return audit


def screen(args, registry, tokenizer, ref):
    began = time.monotonic()
    prep, digest = sealed(args.prepared)
    if any(prep.get(k) != v for k, v in ref.items()):
        raise ValueError("preparation differs from active behavior design")
    split = prep["split"]
    if split not in ("discovery", "behavior_confirmation"):
        raise ValueError(
            "mechanism and prospective cohorts are sealed away from behavioral screening"
        )
    if split == "behavior_confirmation":
        if not args.freeze or args.limit_families:
            raise ValueError("confirmation requires the complete frozen behavior cohort")
        lock, _ = sealed(args.freeze)
        if [lock["level"]] != prep["levels"] or lock["dataset"] != DATASET:
            raise ValueError("confirmation level differs from the lock")
    rows = list(jsonl(args.prepared / "cohort.jsonl"))
    allowed = sorted({r["family"] for r in rows})
    if args.limit_families is not None:
        if not 1 <= args.limit_families <= len(allowed):
            raise ValueError("invalid family limit")
        allowed = allowed[: args.limit_families]
        rows = [r for r in rows if r["family"] in allowed]
    unit = load_frozen_v3_model(registry[args.model], args.device, local_files_only=True)
    model = unit.forward_model
    native = [r["models"][args.model]["literal"] for r in rows]
    print(f"{args.model}: scoring {len(rows)} prompts in {len(allowed)} families", flush=True)
    literal = batch_scores(model, native, args.device, args.batch_size)
    priors = batch_scores(
        model,
        [candidates(tokenizer, r["prior"], r["choices"]) for r in rows],
        args.device,
        args.batch_size,
    )
    print("literal and prior complete", flush=True)
    generated = greedy(model, tokenizer, [r["ids"] for r in native], args.device, args.batch_size)
    print("greedy complete", flush=True)
    label_sizes, label_correct, label_specs = [], [], []
    for row in rows:
        permutations = list(design.label_prompts(row))
        label_sizes.append(len(permutations))
        for prompt, letters, correct in permutations:
            label_specs.append(candidates(tokenizer, prompt, letters))
            label_correct.append(letters.index(correct))
    copy_specs = label_copy_specs(tokenizer)
    label_scores = batch_scores(
        model, label_specs + [s for _, _, s in copy_specs], args.device, args.batch_size
    )
    print("counterbalanced labels complete", flush=True)
    record_keys = (
        "id",
        "family",
        "level",
        "format",
        "variant",
        "entity",
        "event",
        "field",
        "source_slot",
        "answer",
        "choices",
        "matching_source_slots",
        "anchors",
    )
    results = []
    pos = 0
    design_rows = zip(rows, native, literal, priors, generated, label_sizes, strict=True)
    for r, encoded, raw, prior, (text, answer_line, suffix), count in design_rows:
        right = r["choices"].index(r["answer"])
        correct_labels = label_correct[pos : pos + count]
        label_lp = label_scores[pos : pos + count]
        label_acc = [
            design.top_accuracy(s, k) for s, k in zip(label_lp, correct_labels, strict=True)
        ]
        pred, _ = design.normalize_generated(answer_line, r["field"])
        _, compliance = design.normalize_generated(text, r["field"])
        lengths = [len(a) for a in encoded["answers"]]
        free_correct = float(pred == r["answer"])
        results.append(
            {
                **{k: r[k] for k in record_keys},
                "log_probabilities": raw,
                "prior_log_probabilities": prior,
                "lengths": lengths,
                "margin": raw[right] - max(v for j, v in enumerate(raw) if j != right),
                "prior_adjusted_log_probabilities": [
                    a - b for a, b in zip(raw, prior, strict=True)
                ],
                "label_log_probabilities": label_lp,
                "label_correct_indices": correct_labels,
                "free_raw": text,
                "free_answer_line": answer_line,
                "free_predicted": pred,
                "free_tokens": suffix,
                "baselines": design.baseline_values(r, prior),
                "scored": {
                    "literal": design.top_accuracy(raw, right),
                    "free": free_correct,
                    "label": sum(label_acc) / count,
                    "length_normalized": design.top_accuracy(
                        [a / b for a, b in zip(raw, lengths, strict=True)], right
                    ),
                    "format_compliance": float(compliance),
                },
            }
        )
        pos += count
    copy = [
        {
            "options": n,
            "correct": letter,
            "log_probs": lp,
            "accuracy": design.top_accuracy(lp, design.LABELS.index(letter)),
        }
        for (n, letter, _), lp in zip(copy_specs, label_scores[pos:], strict=True)
    ]
    summary = design.summarize(results)
    audit = audit_prefix(unit, rows, args.device, args.model)
    args.output.mkdir(exist_ok=False, parents=True)
    _write_jsonl(args.output / "scores.jsonl", results)
    write_json(
        args.output / "summary.json",
        {
            "levels": summary,
            "copy_label_diagnostic": copy,
            "margin_by_level": {
                str(level): paired_bootstrap(
                    (r["family"], r["margin"])
                    for r in results
                    if r["level"] == level and r["variant"] == "core"
                )
                for level in prep["levels"]
            },
        },
    )
    write_json(args.output / "same-shape-prefix-audit.json", audit)
    seal(
        args.output,
        {
            **ref,
            "split": split,
            "model": args.model,
            "preparedSha256": digest,
            "benchmark": args.limit_families is not None,
            "families": allowed,
            "rows": len(results),
            "seconds": time.monotonic() - began,
            "batch_size": args.batch_size,
            "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved()
            if args.device.startswith("cuda")
            else None,
        },
        ["scores.jsonl", "summary.json", "same-shape-prefix-audit.json"],
    )


def decide(args):
    records = {}
    preps = set()
    for path in args.screens:
        man, _ = sealed(path)
        if man["dataset"] != DATASET or man["benchmark"] or man["criteria"] != design.CRITERIA:
            raise ValueError("decision requires complete screens with the prospective rule")
        if man["model"] in records or man["split"] != args.split:
            raise ValueError("duplicate model or wrong split")
        records[man["model"]] = json.loads((path / "summary.json").read_text())["levels"]
        preps.add((man["preparedSha256"], man["behaviorDesignSha256"]))
    if set(records) != set(MODEL_ORDER) or len(preps) != 1:
        raise ValueError("one matching preparation and each of the three models are required")
    prepared, source = preps.pop()
    statuses = {
        str(level): {
            model: design.qualifies(cells.get(str(level)), design.SPLITS[args.split])
            for model, cells in records.items()
        }
        for level in design.LEVELS
    }
    eligible = [
        int(level)
        for level, per_model in statuses.items()
        if int(level) >= 3 and all(per_model.values())
    ]
    decision = max(eligible, default=None)
    args.output.mkdir(exist_ok=False, parents=True)
    write_json(args.output / "decision.json", {"qualification": statuses, "level": decision})
    seal(
        args.output,
        {
            "dataset": DATASET,
            "split": args.split,
            "level": decision,
            "preparedSha256": prepared,
            "behaviorDesignSha256": source,
            "criteria": design.CRITERIA,
            "inputs": [sha256_file(p / "manifest.json") for p in args.screens],
        },
        ["decision.json"],
    )
    print(json.dumps({"statuses": statuses, "level": decision}, sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--split", choices=tuple(design.SPLITS), required=True)
    prep.add_argument("--freeze", type=Path)
    score = sub.add_parser("screen")
    score.add_argument("--model", choices=MODEL_ORDER, required=True)
    score.add_argument("--prepared", type=Path, required=True)
    score.add_argument("--freeze", type=Path)
    score.add_argument("--limit-families", type=int)
    score.add_argument("--batch-size", type=int, default=8)
    score.add_argument("--device", default="cuda")
    decision = sub.add_parser("decide")
    decision.add_argument("--split", choices=("discovery", "behavior_confirmation"), required=True)
    decision.add_argument("--screens", type=Path, nargs=3, required=True)
    for p in (prep, score):
        p.add_argument("--config", type=Path, required=True)
    for p in (prep, score, decision):
        p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "decide":
        decide(args)
        return
    registry, tokens, ref = metadata(args.config)
    if args.command == "prepare":
        if args.split == "behavior_confirmation" and not args.freeze:
            parser.error("behavior confirmation requires --freeze")
        prepare(args, tokens, ref)
    else:
        if args.batch_size < 1:
            parser.error("batch size must be positive")
        screen(args, registry, tokens[args.model], ref)


if __name__ == "__main__":
    main()
