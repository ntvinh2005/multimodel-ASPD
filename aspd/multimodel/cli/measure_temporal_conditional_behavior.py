"""Screen clean frozen models on Temporal experiments D and E without loading ASPD weights."""

from __future__ import annotations

import argparse
import math
import resource
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from aspd.multimodel.cli.evaluate_aspd_v3_negation import jsonl
from aspd.multimodel.cli.evaluate_temporal import checked_artifact, checked_file
from aspd.multimodel.cli.prepare_aspd_v3_negation import load_tokenizer_contract, read_contract
from aspd.multimodel.posthoc.artifacts import runtime_provenance, sha256_file, write_json
from aspd.multimodel.v3.induction import MODEL_ORDER, _flat_ids
from aspd.multimodel.v3.models import load_frozen_v3_model

DATASET = "temporal-conditional-computation-v1"
PROTOCOL = {
    "forced": "p(native option-label token | frozen aligned multiple-choice prompt)",
    "natural": "teacher-forced probability of the complete answer string, without a stop token",
    "pairwise": "ties are recorded separately and are counted as incorrect",
    "fixed": "strongest single option label or option slot over the scored subset",
    "competence": {
        "minimum_matched_groups": 20,
        "confidence": 0.95,
        "resamples": 2000,
        "seed": 2602,
        "unit": "matched group",
    },
}


@dataclass(frozen=True)
class Request:
    """Causal prefix plus any teacher-forced answer tokens other than the last."""

    key: tuple[str, str]
    input_ids: tuple[int, ...]
    targets: tuple[tuple[int, ...], ...]


def answer_suffix(tokenizer: Any, prefix: str, answer: str) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Reject a suffix whose concatenation retokenizes the complete answer prefix."""
    prefix_ids = _flat_ids(tokenizer, prefix)
    complete_ids = _flat_ids(tokenizer, prefix + " " + answer.strip())
    if not prefix_ids or complete_ids[:len(prefix_ids)] != prefix_ids or len(complete_ids) <= len(prefix_ids):
        raise ValueError("answer changes the native prefix boundary")
    return prefix_ids, complete_ids[len(prefix_ids):]


def aligned_ids(row, model_key):
    prepared = row["models"][model_key]
    ids = tuple(prepared["input_ids"])
    position = prepared["prediction_token_index"]
    anchor = next((a for a in row["alignment"]["anchors"] if a["anchor_id"] == row["final_anchor_id"]), None)
    if anchor is None or anchor["character_boundary"] != len(row["example"]["prompt"]):
        raise ValueError("prepared answer anchor is not at the complete prompt boundary")
    native = anchor["positions"][model_key]
    if (
        not ids or prepared.get("attention_mask") != [1] * len(ids)
        or native["token_index"] != position or position != len(ids) - 1 or native["token_id"] != ids[position]
    ):
        raise ValueError("prepared native prediction position is not the last unpadded token")
    return ids


def plan_example(row, model_key, tokenizer, maximum):
    example = row["example"]
    key = example["example_id"]
    ids = aligned_ids(row, model_key)
    options = example["options"]
    if len(options) != 2 or example["expected"] not in options or len(set(options.values())) != 2:
        raise ValueError("conditional behavior expects exactly two distinct prepared alternatives")
    candidate_ids = row["models"][model_key]["candidate_token_ids"]
    if set(candidate_ids) != options.keys() or len(set(candidate_ids.values())) != 2:
        raise ValueError("prepared candidate token identities are ambiguous")
    requests = [Request((key, "forced"), ids, tuple((candidate_ids[label],) for label in options))]
    metadata = example["metadata"]
    prefix = metadata.get("natural_prefix")
    spec = {}
    if not isinstance(prefix, str) or not prefix:
        return requests, spec, "no natural continuation target"
    correct_label = example["expected"]
    for label, text in options.items():
        raw_key = "raw_answer" if label == correct_label else "raw_foil"
        raw = metadata.get(raw_key, text)
        if not isinstance(raw, str) or not raw.strip():
            return requests, {}, "natural answer missing"
        try:
            prefix_ids, suffix = answer_suffix(tokenizer, prefix, raw)
        except ValueError as error:
            return requests, {}, str(error)
        if len(prefix_ids) + len(suffix) > maximum:
            return requests, {}, "natural prompt exceeds the frozen sequence budget"
        spec[label] = (raw, suffix, prefix_ids)
    if len({entry[1] for entry in spec.values()}) != len(spec):
        return requests, {}, "natural answer tokens collide"
    requests.extend(
        Request((key, label), prefix_ids + suffix[:-1], (suffix,))
        for label, (_, suffix, prefix_ids) in spec.items()
    )
    return requests, spec, None


@torch.inference_mode()
def score_batch(model, requests, pad_id, device):
    width = max(len(r.input_ids) for r in requests)
    last = max(len(target) for r in requests for target in r.targets)
    indices = [len(r.input_ids) for r in requests]
    input_ids = torch.tensor(
        [[pad_id] * (width - len(r.input_ids)) + list(r.input_ids) for r in requests],
        device=device, dtype=torch.long,
    )
    attention = torch.tensor([[0] * (width - n) + [1] * n for n in indices], device=device, dtype=torch.long)
    positions = (attention.cumsum(dim=-1) - 1).clamp_min(0)
    output = model(
        input_ids=input_ids, attention_mask=attention, position_ids=positions,
        use_cache=False, return_dict=True, logits_to_keep=last,
    )
    if output.logits.shape[:2] != (len(requests), last):
        raise ValueError("model did not return the requested native prediction positions")
    logp = output.logits.float().log_softmax(dim=-1)
    # Gather all required logits before transferring a single compact result to the CPU.
    answer_slots = [
        (batch, last - len(target) + token, target_id)
        for batch, request in enumerate(requests)
        for target in request.targets
        for token, target_id in enumerate(target)
    ]
    batch_ids, time_ids, token_ids = torch.tensor(answer_slots, device=device, dtype=torch.long).T
    flat = iter(logp[batch_ids, time_ids, token_ids].tolist())
    return {
        request.key: tuple(tuple(next(flat) for _ in target) for target in request.targets)
        for request in requests
    }


def outcome(expected, candidates):
    scores = {label: record["logp"] for label, record in candidates.items()}
    if any(not math.isfinite(p) for p in scores.values()):
        raise ValueError("model returned a non-finite continuation log probability")
    ranked = sorted(scores, key=scores.get, reverse=True)
    best, other = ranked
    rejected = next(label for label in scores if label != expected)
    return {
        "status": "scored", "expected": expected,
        "candidateChoice": best if scores[best] != scores[other] else None,
        "correct": best == expected and scores[best] != scores[other],
        "margin": scores[expected] - scores[rejected], "candidates": candidates,
    }


def candidate(text, token_ids, token_logp):
    logp = math.fsum(token_logp)
    return {"text": text, "tokenIds": token_ids, "tokenLogp": token_logp,
            "logp": logp, "probability": math.exp(logp)}


def score_rows(model, model_key, tokenizer, rows, maximum, batch_size, device):
    requests, results, natural = [], {}, {}
    for row in rows:
        key = row["example"]["example_id"]
        planned, spec, unavailable = plan_example(row, model_key, tokenizer, maximum)
        requests.extend(planned)
        natural[key] = spec, unavailable
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    # Similar-length inputs share a batch. Longer prompts do not increase the width of short batches.
    requests.sort(key=lambda r: len(r.input_ids))
    for start in range(0, len(requests), batch_size):
        results.update(score_batch(model, requests[start:start + batch_size], pad_id, device))
    output = {}
    for row in rows:
        example = row["example"]
        key = example["example_id"]
        expected = example["expected"]
        options = example["options"]
        tokens = row["models"][model_key]["candidate_token_ids"]
        forced = outcome(expected, {
            label: candidate(text, (tokens[label],), token_logp)
            for (label, text), token_logp in zip(options.items(), results[key, "forced"], strict=True)
        })
        spec, reason = natural[key]
        if reason is None:
            raw = outcome(expected, {
                label: candidate(text, suffix, results[key, label][0])
                for label, (text, suffix, _) in spec.items()
            })
        else:
            raw = {"status": "unavailable", "reason": reason}
        default = example["metadata"].get("default_answer")
        contextual_override = None
        if default is not None:
            default_label = next((label for label, text in options.items() if text == default), None)
            if default_label is not None and default_label != expected:
                contextual_override = {
                    "contextualLabel": expected, "defaultLabel": default_label,
                    "contextualMinusDefaultLogp": forced["margin"],
                    "naturalContextualMinusDefaultLogp": raw.get("margin"),
                }
        output[key] = {
            **{k: forced[k] for k in ("candidateChoice", "correct", "margin", "expected")},
            "forced": forced, "natural": raw, "contextualOverride": contextual_override,
        }
    return output


def bootstrap_competence(items, labels):
    """Compare against the strongest fixed-label predictor within each matched-group draw."""
    groups = defaultdict(lambda: [0] * (2 + len(labels)))
    for group, _, result in items:
        row = groups[group]
        row[0] += 1
        row[1] += result["correct"]
        row[2 + labels.index(result["expected"])] += 1
    cfg = PROTOCOL["competence"]
    if len(groups) < cfg["minimum_matched_groups"]:
        return {"status": "insufficient_coverage", "lower": None, "upper": None}
    counts = np.asarray(list(groups.values()))
    rng = np.random.default_rng(cfg["seed"])
    samples = rng.integers(len(counts), size=(cfg["resamples"], len(counts)))
    totals = counts[samples].sum(axis=1)
    advantage = (totals[:, 1] - totals[:, 2:].max(axis=1)) / totals[:, 0]
    alpha = (1 - cfg["confidence"]) / 2
    low, high = (float(q) for q in np.quantile(advantage, [alpha, 1 - alpha]))
    state = "exceeds_fixed_label_baseline" if low > 0 else "baseline_not_exceeded_with_confidence"
    return {"status": state, "lower": low, "upper": high}


def summarize(examples):
    strata = defaultdict(list)
    for record in examples.values():
        example = record["example"]
        family, condition, group = (example[k] for k in ("family", "condition", "group_id"))
        metadata = example["metadata"]
        hypothesis = metadata["hypothesis"]
        for model, prediction in record["behavior"].items():
            for mode in ("forced", "natural"):
                result = prediction[mode]
                entry = (group, example["expected"], result)
                keys = [
                    f"{mode}/hypothesis/{hypothesis}/{model}",
                    f"{mode}/condition/{family}/{condition}/{model}",
                ]
                for axis in ("domain", "probe", "template"):
                    if metadata.get(axis) is not None:
                        keys.append(f"{mode}/{axis}/{hypothesis}/{metadata[axis]}/{model}")
                if mode == "forced":
                    keys.append(f"{family}/{condition}/{model}")
                for key in keys:
                    strata[key].append(entry)
    summary = {}
    for key, rows in strata.items():
        items = [(group, label, result) for group, label, result in rows if result["status"] == "scored"]
        labels = Counter(label for _, label, _ in items)
        right = Counter(label for _, label, result in items if result["correct"])
        groups = len({group for group, _, _ in items})
        fixed = max(labels.values(), default=0)
        summary[key] = {
            "correct": sum(right.values()), "scored": len(items), "attempted": len(rows),
            "groups": groups, "expectedLabels": dict(labels), "correctByExpectedLabel": dict(right),
            "fixedLabelCorrect": fixed,
            "ties": sum(r["candidateChoice"] is None for _, _, r in items),
            "unavailableReasons": dict(Counter(r["reason"] for _, _, r in rows if r["status"] != "scored")),
            "meanMargin": math.fsum(r["margin"] for _, _, r in items) / len(items) if items else None,
        }
        if key.split("/")[1] in {"hypothesis", "probe"}:
            summary[key]["competence"] = (
                bootstrap_competence(items, sorted(labels)) if len(labels) > 1
                else {"status": "insufficient_label_coverage", "lower": None, "upper": None}
            )
    return summary


def anchor_summary(row):
    positions = {a["character_boundary"]: a["anchor_id"] for a in row["alignment"]["anchors"]}
    sources = {span["role"]: positions.get(span["stop"]) for span in row["example"]["spans"]}
    return {
        "example": row["example"], "sourceAnchorId": sources.get("source"),
        "markedAnchorIds": sources, "finalAnchorId": row["final_anchor_id"],
        "behavior": {},
    }


def verify_discovery(path, checkpoint, preparation_sha, config_sha, source_sha):
    discovery = checked_artifact(path, "COMPLETE", checkpoint, DATASET)
    if (
        discovery["split"] != "discovery" or discovery["preparationSha256"] != preparation_sha
        or discovery["configSha256"] != config_sha or discovery["sourceSha256"] != source_sha
        or discovery["protocol"] != PROTOCOL
    ):
        raise ValueError("confirmation requires the frozen discovery preparation and scoring protocol")
    checked_file(path, discovery, "behavior.json")
    return sha256_file(path / "manifest.json")


def run(args):
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    if args.batch_size < 1:
        raise ValueError("batch size must be positive")
    start = time.monotonic()
    spec, reference = read_contract(args.config)
    checkpoint = reference["checkpoint_manifest_sha256"]
    if spec["experiment_id"] != DATASET:
        raise ValueError("unexpected frozen behavioral dataset")
    prep = checked_artifact(args.prepared, "PREPARED", checkpoint, DATASET)
    config_sha = sha256_file(args.config)
    source_sha = sha256_file(Path(__file__))
    prep_sha = sha256_file(args.prepared / "manifest.json")
    if prep["configSha256"] != config_sha:
        raise ValueError("prepared examples belong to another configuration")
    discovery_sha = None
    if args.split == "heldout":
        if args.discovery is None:
            raise ValueError("confirmation requires a sealed discovery score")
        discovery_sha = verify_discovery(args.discovery, checkpoint, prep_sha, config_sha, source_sha)
    path = checked_file(args.prepared, prep, f"{args.split}.jsonl")
    rows = list(jsonl(path))
    examples = {row["example"]["example_id"]: anchor_summary(row) for row in rows}
    if not examples or len(examples) != len(rows) or any(row["example"]["split"] != args.split for row in rows):
        raise ValueError("invalid prepared behavioral split")
    registry, tokenizers = load_tokenizer_contract(reference)
    for model_key in MODEL_ORDER:
        model = load_frozen_v3_model(registry[model_key], args.device, local_files_only=True)
        actual = model.provenance
        expected = prep["models"][model_key]
        if (
            actual["model_id"] != expected["id"] or actual["revision"] != expected["revision"]
            or actual["tokenizer_revision"] != expected["tokenizer_revision"] or not actual["frozen"]
        ):
            raise ValueError("native model and tokenizer provenance differ from the prepared split")
        results = score_rows(model.forward_model, model_key, tokenizers[model_key], rows,
                             spec["dataset"]["max_sequence_tokens"], args.batch_size, args.device)
        for key, results_for_example in results.items():
            examples[key]["behavior"][model_key] = results_for_example
        del model
        print(model_key, "scored", len(results), "prepared prompts", flush=True)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "behavior.json", {
        "dataset": DATASET, "split": args.split, "examples": examples,
        "summary": summarize(examples), "protocol": PROTOCOL,
    })
    write_json(args.output / "manifest.json", {
        "dataset": DATASET, "checkpointSha256": checkpoint, "preparationSha256": prep_sha,
        "configSha256": config_sha, "sourceSha256": source_sha, "discoveryManifestSha256": discovery_sha,
        "split": args.split, "models": prep["models"], "splitSha256": sha256_file(path),
        "protocol": PROTOCOL, "rows": len(rows), "batchSize": args.batch_size, "device": args.device,
        "artifacts": {"behavior.json": sha256_file(args.output / "behavior.json")},
        "source": runtime_provenance(),
        "elapsedSeconds": time.monotonic() - start,
        "peakRssKiB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "peakReservedGPUBytes": torch.cuda.max_memory_reserved() if torch.device(args.device).type == "cuda" else 0,
    })
    (args.output / "COMPLETE").write_text(sha256_file(args.output / "manifest.json") + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("config", "prepared", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--discovery", type=Path)
    parser.add_argument("--split", choices=("discovery", "heldout"), required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda:0")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
