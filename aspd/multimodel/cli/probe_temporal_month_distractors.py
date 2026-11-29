"""Test source-role selection by adding a plausible wrong-month distractor."""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from aspd.multimodel.cli.evaluate_temporal_format import paired_ci, seal, sealed
from aspd.multimodel.cli.prepare_aspd_v3_induction import _write_jsonl
from aspd.multimodel.cli.prepare_aspd_v3_negation import load_tokenizer_contract, read_contract
from aspd.multimodel.cli.trace_temporal_month import capture, patched, select_rows, spans
from aspd.multimodel.posthoc.artifacts import sha256_file, write_json
from aspd.multimodel.v3.models import load_frozen_v3_model

TEMPLATES = (
    "An unrelated note on the next page mentions {month}.",
    "A separate calendar entry elsewhere in the archive refers to {month}.",
)


def distractor_case(row, tokenizer, model):
    end = row["boundaries"]["date_completion"]
    lead, query = row["prompt"][:end], row["prompt"][end:]
    template = TEMPLATES[row["query"]]
    prompt = lead + "\n" + template.format(month=row["foil"]) + query
    start = len(lead) + 1 + template.index("{month}")
    stop = start + len(row["foil"])
    encoded = tokenizer(prompt, add_special_tokens=True, return_offsets_mapping=True)
    ids, offsets = encoded["input_ids"], encoded["offset_mapping"]
    answers = []
    for label in ("answer", "foil"):
        complete = tokenizer(prompt + " " + row[label], add_special_tokens=True)["input_ids"]
        if complete[: len(ids)] != ids or len(complete) != len(ids) + 1:
            raise ValueError("distractor comparison retokenized its prompt or answer")
        answers.append([complete[-1]])
    context = {
        **row,
        "prompt": prompt,
        "models": {model: {"ids": ids, "positions": {"query": {"index": len(ids) - 1}}}},
    }
    fields, destinations = spans(context, tokenizer, model)
    positions = tuple(i for i, (a, b) in enumerate(offsets) if a < b and a < stop and start < b)
    original_fields, _ = spans(row, tokenizer, model)
    if (
        not positions
        or min(positions) <= max(fields["month"])
        or [ids[j] for j in fields["month"]]
        != [row["models"][model]["ids"][j] for j in original_fields["month"]]
    ):
        raise ValueError("distractor ambiguity or original source token mismatch")
    return prompt, ids, answers, fields["month"], positions, destinations


def measure(unit, model, tokenizer, rows, plan, device):
    for row in rows:
        if row["suffix"] != -1:
            continue
        prompt, ids, answers, source, distractor, dest = distractor_case(row, tokenizer, model)
        matrices, logits = capture(unit, ids, device)
        for choice in plan[row["format"]]:
            layer, head, role = (choice[x] for x in ("layer", "head", "destination"))
            q = dest[role]
            a = matrices[layer]
            baseline = a.head_output[q, head]
            arms = []
            for arm, tokens in (
                ("identity", ()),
                ("source_zero", source),
                ("distractor_zero", distractor),
            ):
                message = a.substitute(head, q, tokens) if tokens else baseline
                arms.append(
                    ({**choice, "arm": arm, "receiver_index": q, "source_indices": tokens}, message)
                )
            measurements = list(patched(unit, ids, arms, answers, device))
            noop = measurements[0]["patched_margin"]
            yield {
                "model": model,
                "example": row["id"],
                "group": row["group"],
                "format": row["format"],
                **choice,
                "prompt": prompt,
                "source_indices": source,
                "distractor_indices": distractor,
                "source_ids": [ids[i] for i in source],
                "distractor_ids": [ids[i] for i in distractor],
                "receiver_index": q,
                "base_query_anchor": row["anchors"]["query"],
                "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                "receiver_token_id": ids[q],
                "answers": answers,
                "clean_margin": float(logits[answers[0][0]] - logits[answers[1][0]]),
                "identity_margin": noop,
                "source_mass": a.message(head, q, source)[1],
                "distractor_mass": a.message(head, q, distractor)[1],
                "source_removal_delta": measurements[1]["patched_margin"] - noop,
                "distractor_removal_delta": measurements[2]["patched_margin"] - noop,
            }


def summarize(rows):
    results = defaultdict(list)
    for r in rows:
        results[r["format"], r["selector"]].append(r)
    out = []
    for (fmt, selector), entries in sorted(results.items()):
        groups = defaultdict(list)
        for r in entries:
            groups[r["group"]].append(r)

        def stat(field, groups=groups):
            return paired_ci([np.mean([r[field] for r in g]) for g in groups.values()])

        out.append(
            {
                "format": fmt,
                "selector": selector,
                **{k: entries[0][k] for k in ("layer", "head", "destination")},
                "prompts": len(entries),
                "clean_correct": sum(r["clean_margin"] > 0 for r in entries),
                **{
                    k: stat(k)
                    for k in (
                        "source_mass",
                        "distractor_mass",
                        "source_removal_delta",
                        "distractor_removal_delta",
                    )
                },
                "paired_removal_delta": paired_ci(
                    [
                        np.mean(
                            [r["source_removal_delta"] - r["distractor_removal_delta"] for r in g]
                        )
                        for g in groups.values()
                    ]
                ),
            }
        )
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "prepared", "plan", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    start = time.monotonic()
    prep, digest = sealed(args.prepared)
    plan, plan_sha = sealed(args.plan)
    if plan["split"] != "discovery" or plan["preparedSha256"] != digest:
        raise ValueError("distractor probe requires the frozen discovery nomination")
    if prep["configSha256"] != sha256_file(args.config):
        raise ValueError("distractor probe uses another preparation config")
    model = plan["model"]
    _, ref = read_contract(args.config)
    registry, tokenizers = load_tokenizer_contract(ref)
    model_unit = load_frozen_v3_model(registry[model], "cuda:0", local_files_only=True)
    if model_unit.provenance["revision"] != plan["models"]["revision"]:
        raise ValueError("model revision differs from the frozen plan")
    model_unit.forward_model.config._attn_implementation = "eager"
    groups, records = select_rows(args.prepared, "heldout")
    measurements = list(
        measure(
            model_unit,
            model,
            tokenizers[model],
            records,
            json.loads((args.plan / "head_plan.json").read_text()),
            "cuda:0",
        )
    )
    args.output.mkdir(exist_ok=False)
    write_json(args.output / "summary.json", summarize(measurements))
    _write_jsonl(args.output / "distractors.jsonl", measurements)
    seal(
        args.output,
        {
            "model": model,
            "split": "heldout",
            "dataset": prep["dataset"],
            "preparedSha256": digest,
            "headPlanSha256": plan_sha,
            "groups": groups,
            "elapsed_seconds": time.monotonic() - start,
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "peak_gpu_bytes": torch.cuda.max_memory_reserved(),
        },
        ["summary.json", "distractors.jsonl"],
    )


if __name__ == "__main__":
    main()
