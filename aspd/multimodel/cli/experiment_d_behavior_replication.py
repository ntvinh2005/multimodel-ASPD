"""Confirm a prospective option-normalized endpoint on unseen benchmark questions."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from aspd.multimodel.cli.experiment_c_capacity import features
from aspd.multimodel.cli.experiment_d_qualify import (
    benchmark_items,
    benchmark_paths,
    interval,
    matched_candidates,
    score,
    sha_text,
)
from aspd.multimodel.v3.data import write_json_immutable
from aspd.multimodel.v3.experiment_c import sha256
from aspd.multimodel.v3.experiment_d import ORDER, ExperimentD
from aspd.multimodel.v3.experiment_d_models import load_model, load_tokenizer

SEED = 20261211
ITEMS = 128
EXAM = ("medqa", "medmcqa")
MINIMUM_SHIFT = 0.05


def remap_options(item, permutation):
    return replace(item, options=tuple(item.options[i] for i in permutation),
                   answer=list(permutation).index(item.answer))


def populations(paths, tokenizers, prior):
    """Freeze item order and option permutations independently of model scores."""
    seen = {row["question_sha256"] for entries in prior.values() for row in entries}
    all_items = {key: list(benchmark_items(key, path)) for key, path in paths.items()}
    prior_count = len(seen)
    prior_grams = [features(item.question) for rows in all_items.values() for item in rows
                   if sha_text(item.question) in seen]
    if prior_count != 512 or len(prior_grams) < prior_count:
        raise ValueError("Could not verify all prior benchmark question identities")
    result = {}
    for key, items in all_items.items():
        selected = []
        for item in sorted(items, key=lambda x: sha_text(f"D-replication:{SEED}:{key}:{x.key}")):
            question_sha = sha_text(item.question)
            if question_sha in seen or not 0 <= item.answer < len(item.options) or not all(item.options):
                continue
            grams = features(item.question)
            if grams and any(20 * len(grams & old) >= 17 * len(grams | old) for old in prior_grams):
                continue
            n = len(item.options)
            permutation = sorted(range(n), key=lambda i: sha_text(f"{SEED}:{key}:{item.key}:{i}"))
            offset = n // 2
            arms = [remap_options(item, order) for order in (
                permutation, permutation[offset:] + permutation[:offset],
            )]
            encodings = [matched_candidates(tokenizers, arm) for arm in arms]
            if any(tokens is None or len(tokens[0]) + max(map(len, tokens[1])) > 1536
                   for tokens in encodings):
                continue
            selected.append((item, question_sha, tuple(zip(arms, encodings, strict=True))))
            seen.add(question_sha)
            prior_grams.append(grams)
            if len(selected) == ITEMS:
                break
        if len(selected) != ITEMS:
            raise ValueError(f"{key} has only {len(selected)} eligible unseen items")
        result[key] = selected
    return result


def summarize(rows):
    rng = np.random.default_rng(SEED)
    groups, data = {}, {}
    for name, observations in rows.items():
        differences = []
        for item in observations:
            arms = []
            for arm in item["arms"]:
                scores = np.asarray([arm["logprob"][key] for key in ORDER], dtype=np.float64)
                restricted = scores[:, arm["answer"]] - np.logaddexp.reduce(scores, axis=1)
                arms.append(float(restricted[1] - restricted[0]))
            differences.append(float(np.mean(arms)))
        values = np.asarray(differences)
        data[name] = values
        groups[name] = {"items": len(values), "conditioned_logprob_delta_nats": float(values.mean()),
                        "item_bootstrap_95": interval(values, rng)}
    med, control = [data[name] for name in EXAM], data["arc"]
    samples = [x[rng.integers(0, len(x), size=(4000, len(x)))].mean(1) for x in (*med, control)]
    contrast = float(np.mean([x.mean() for x in med]) - control.mean())
    confidence = np.quantile((samples[0] + samples[1]) / 2 - samples[2], [0.025, 0.975]).tolist()
    qualified = (all(groups[name]["conditioned_logprob_delta_nats"] >= MINIMUM_SHIFT
                     and groups[name]["item_bootstrap_95"][0] > 0 for name in EXAM)
                 and contrast >= MINIMUM_SHIFT and confidence[0] > 0)
    return {"status": "DIAGNOSTIC_REPLICATED" if qualified else "DIAGNOSTIC_UNRESOLVED",
            "groups": groups, "medical_exam_minus_arc_nats": contrast,
            "medical_exam_minus_arc_bootstrap_95": confidence,
            "original_qualification_status": "UNQUALIFIED",
            "control_limit": "Shared four-choice format. Prompt length and difficulty can differ."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "gemma", "meditron", "benchmarks", "prior", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if torch.cuda.device_count() != 2 or not all("B200" in torch.cuda.get_device_name(i) for i in (0, 1)):
        raise RuntimeError("Native replication requires a two-B200 allocation")
    spec = ExperimentD(args.config)
    paths = benchmark_paths(args.benchmarks)
    prior = json.loads(args.prior.read_bytes())
    tokenizers = [load_tokenizer(getattr(args, key)) for key in ORDER]
    groups = populations(paths, tokenizers, prior)
    args.output.mkdir(parents=True)
    write_json_immutable(args.output / "population.json", {
        "prior_measurements_sha256": sha256(args.prior), "seed": SEED, "items_per_group": ITEMS,
        "minimum_shift_nats": MINIMUM_SHIFT, "bootstrap_unit": "question, both order variants",
        "endpoint": "correct option log probability conditional on listed options",
        "decision": "Both four-choice exam shifts and equal-weight medical-exam minus ARC contrast "
                    "must reach 0.05 nats with lower bootstrap limits above zero",
        "benchmark_sha256": {key: sha256(path) for key, path in paths.items()},
        "groups": {key: [{"id": item.key, "question_sha256": q_sha,
                          "lengths": [len(tokens[0]) for _, tokens in arms],
                          "correct_positions": [arm.answer for arm, _ in arms]}
                         for item, q_sha, arms in rows] for key, rows in groups.items()},
    })
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    models = {key: load_model(spec.registry[key], getattr(args, key), torch.device("cuda", i)).forward_model
              for i, key in enumerate(ORDER)}
    rows = {name: [
        {"id": item.key, "question_sha256": q_sha, "arms": [
            {"answer": arm.answer, "logprob": {
                key: score(models[key], models[key].device, prefix, suffixes) for key in ORDER
            }} for arm, (prefix, suffixes) in arms
        ]} for item, q_sha, arms in selected]
        for name, selected in groups.items()}
    write_json_immutable(args.output / "scores.json", rows)
    write_json_immutable(args.output / "summary.json", summarize(rows) | {
        "allocated_bytes_peak_by_gpu": [torch.cuda.max_memory_allocated(i) for i in range(2)],
        "population_sha256": sha256(args.output / "population.json"),
        "score_sha256": sha256(args.output / "scores.json"),
    })


if __name__ == "__main__":
    main()
