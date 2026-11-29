"""Prepare, measure and localize cross-format date information on frozen backbones."""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from aspd.multimodel.cli.prepare_aspd_v3_induction import _write_jsonl
from aspd.multimodel.cli.prepare_aspd_v3_negation import load_tokenizer_contract, read_contract
from aspd.multimodel.posthoc.artifacts import runtime_provenance, sha256_file, write_json
from aspd.multimodel.v3.alignment import align_canonical_text
from aspd.multimodel.v3.induction import MODEL_ORDER, _flat_ids
from aspd.multimodel.v3.models import load_frozen_v3_model
from aspd.multimodel.v3.temporal_format import (
    DATASET,
    FIELDS,
    SPLITS,
    examples,
    paired_ci,
    summarize_vectors,
    transfer_pairs,
)


def jsonl(path):
    with path.open() as handle:
        yield from map(json.loads, handle)


def seal(output, metadata, files):
    write_json(output / "manifest.json", {
        **metadata, "artifacts": {name: sha256_file(output / name) for name in files},
        "source": runtime_provenance(),
        "sourceSha256": sha256_file(Path(__file__)),
        "designSha256": sha256_file(Path(__file__).parents[1] / "v3" / "temporal_format.py"),
    })
    (output / "COMPLETE").write_text(sha256_file(output / "manifest.json") + "\n")


def sealed(root, marker="COMPLETE"):
    manifest = root / "manifest.json"
    digest = sha256_file(manifest)
    if (root / marker).read_text().strip() != digest:
        raise ValueError(f"manifest seal differs under {root}")
    data = json.loads(manifest.read_text())
    for name, expected in data["artifacts"].items():
        if sha256_file(root / name) != expected:
            raise ValueError(f"artifact seal differs for {name}")
    return data, digest


def encode(example, tokenizers, maximum):
    prompt = example["prompt"]
    result = align_canonical_text(
        prompt, document_id=example["id"], source_group=f"{DATASET}/{example['split']}",
        tokenizers=tokenizers, model_order=MODEL_ORDER, max_length=maximum,
    )
    by_boundary = {a.character_boundary: a for a in result.anchors}
    points = {role: by_boundary.get(boundary) for role, boundary in example["boundaries"].items()}
    models = {}
    for key, tokenizer in tokenizers.items():
        native = result.tokenized[key]
        ids = tuple(native.input_ids)
        if native.truncated or not ids or points["query"] is None:
            raise ValueError(f"truncated or unavailable query at {example['id']}/{key}")
        answers = []
        for candidate in ("answer", "foil"):
            complete = _flat_ids(tokenizer, prompt + " " + example[candidate])
            if complete[:len(ids)] != ids or len(complete) <= len(ids):
                raise ValueError(f"answer retokenizes the prompt at {example['id']}/{key}")
            answers.append(complete[len(ids):])
        a, b = answers
        if a[:len(b)] == b or b[:len(a)] == a or len(ids) + max(map(len, answers)) > maximum:
            raise ValueError(f"ambiguous or over-budget answers at {example['id']}/{key}")
        models[key] = {
            "ids": ids, "answers": answers,
            "positions": {role: {"index": position.token_index, "token": position.token_id}
                          for role, anchor in points.items() if anchor is not None
                          for position in (anchor.positions[key],)},
        }
        if any(ids[record["index"]] != record["token"] for record in models[key]["positions"].values()):
            raise ValueError("canonical and native token identity differ")
    return {**example, "anchors": {k: a.anchor_id for k, a in points.items() if a is not None}, "models": models}


def prepare(args, spec, metadata, tokenizers):
    prior = Path(spec["historical_preparation"])
    historical, digest = sealed(prior, "PREPARED")
    prior_dates = {row["example"]["metadata"]["date"]
                   for split in SPLITS for row in jsonl(prior / f"{split}.jsonl")
                   if row["example"]["family"] == "format"}
    rows = defaultdict(list)
    for example in examples(spec["seed"], prior_dates):
        rows[example["split"]].append(encode(example, tokenizers, spec["max_sequence_tokens"]))
    coverage = {}
    for split, batch in rows.items():
        available = Counter(point for row in batch for point in row["anchors"])
        required = Counter(point for row in batch for point in row["boundaries"])
        coverage[split] = {"groups": len({r["group"] for r in batch}), "prompts": len(batch),
                           "anchor_coverage": {p: [available[p], n] for p, n in required.items()}}
    if historical["checkpointSha256"] != metadata["checkpointSha256"] or historical["models"] != metadata["models"]:
        raise ValueError("model contract differs from original Experiment B")
    args.output.mkdir(exist_ok=False)
    for split, batch in rows.items():
        _write_jsonl(args.output / f"{split}.jsonl", batch)
    write_json(args.output / "coverage.json", coverage)
    seal(args.output, {**metadata, "historicalPreparationSha256": digest},
         [*(f"{split}.jsonl" for split in SPLITS), "coverage.json"])


def hidden(output):
    return output[0] if isinstance(output, tuple) else output


def replace_hidden(output, modified):
    return (modified, *output[1:]) if isinstance(output, tuple) else modified


def layer_outputs(backbone, ids, positions):
    captures = []

    def save(_, _inputs, output):
        captures.append(hidden(output)[0, positions].float())

    handles = [layer.register_forward_hook(save) for layer in backbone.layers]
    try:
        backbone(input_ids=ids, use_cache=False, return_dict=True)
    finally:
        for handle in handles:
            handle.remove()
    if len(captures) != len(handles):
        raise ValueError("unexpected native block execution count")
    return torch.stack(captures).cpu().numpy()


def measure(unit, model, rows, device):
    vectors = {}
    cache = {}
    # At each position the representation is identical for all continuations of the same prefix.
    for row in rows:
        record = row["models"][model]
        for point, pos in record["positions"].items():
            prefix = tuple(record["ids"][:pos["index"] + 1])
            if prefix not in cache:
                native = torch.tensor([prefix], device=device, dtype=torch.long)
                cache[prefix] = layer_outputs(unit.text_backbone, native, [-1])[:, 0]
            vectors[row["id"], point, "native_residual"] = cache[prefix]
    return summarize_vectors(rows, vectors, "native_residual")


def summarize(rows, by, metrics, resamples):
    bins = defaultdict(list)
    for row in rows:
        bins[tuple(row[key] for key in by)].append(row)
    return [
        {**dict(zip(by, key, strict=True)), **{m: paired_ci(
            [r[m] for r in data if r[m] is not None], resamples=resamples) for m in metrics}}
        for key, data in sorted(bins.items())
    ]


def patch_handle(block, position, replacement):
    def patch(_, _inputs, output):
        modified = hidden(output).clone()
        modified[:, position] = replacement
        return replace_hidden(output, modified)
    return block.register_forward_hook(patch)


def score_answers(model, record, device, block=None, replacement=None, position=None):
    scores = []
    single_logits = []
    cache = {}
    for answer in record["answers"]:
        forced_prefix = tuple(answer[:-1])
        if forced_prefix not in cache:
            ids = torch.tensor([record["ids"] + answer[:-1]], device=device, dtype=torch.long)
            handle = None if block is None else patch_handle(block, position, replacement)
            try:
                cache[forced_prefix] = model(input_ids=ids, use_cache=False, return_dict=True,
                                             logits_to_keep=len(answer)).logits[0].float()
            finally:
                if handle is not None:
                    handle.remove()
        logits = cache[forced_prefix]
        if len(logits) != len(answer):
            raise ValueError("model logits do not match continuation token count")
        token = torch.tensor(answer, device=device)
        scores.append(float(logits.log_softmax(dim=-1).gather(1, token[:, None]).sum()))
        if len(answer) == 1:
            single_logits.append(float(logits[0, answer[0]]))
    if not all(np.isfinite(scores)):
        raise ValueError("nonfinite answer scores")
    return {"correct": scores[0] > scores[1], "foil_preferred": scores[1] > scores[0],
            "recipient_logp": scores[0], "other_logp": scores[1], "other_minus_recipient": scores[1] - scores[0],
            "other_minus_recipient_logit": single_logits[1] - single_logits[0] if len(single_logits) == 2 else None}


def matched_norm(source, donor, identity):
    seed = int.from_bytes(hashlib.sha256(identity.encode()).digest()[:8], "little")
    generator = torch.Generator(device=source.device).manual_seed(seed)
    direction = torch.randn(source.shape, generator=generator, device=source.device)
    return (source.float() + direction * (donor.float() - source.float()).norm() / direction.norm()).to(source.dtype)


def capture_one(unit, record, layer, point, device):
    pos = record["positions"][point]["index"]
    ids = torch.tensor([record["ids"][:pos + 1]], device=device, dtype=torch.long)
    parts = []

    def capture(_, _inputs, output):
        parts.append(hidden(output)[0, -1].clone())

    handle = unit.text_backbone.layers[layer].register_forward_hook(capture)
    try:
        unit.text_backbone(input_ids=ids, use_cache=False, return_dict=True)
    finally:
        handle.remove()
    activation, = parts
    return activation


def nominate(discovery_rows):
    """Pick one layer per field and model using nonidentical wording on discovery only."""
    scores = defaultdict(dict)
    for row in discovery_rows:
        if (row["query_match"] != "paraphrased" or row["condition"] not in ("paraphrased", "unrelated")
                or row["semantic"]["n"] == 0):
            continue
        key = (row["model"], row["field"])
        scores[key].setdefault((row["layer"], row["point"]), {})[row["condition"]] = row["semantic"]["mean"]
    plan = []
    for (model, field), levels in sorted(scores.items()):
        eligible = [(min(arms.values()), layer, point) for (layer, point), arms in levels.items() if len(arms) == 2]
        if not eligible:
            raise ValueError(f"no matched nonidentical wording locations for {model}/{field}")
        value, layer, point = max(eligible, key=lambda item: (item[0], -item[1], item[2]))
        plan.append({"model": model, "field": field, "layer": layer, "point": point,
                     "discovery_min_semantic": value})
    return plan


def patch_rows(unit, rows, model, locations, device):
    groups = defaultdict(dict)
    for row in rows:
        query_variant = int(row["group"].rsplit("/", 1)[-1]) % 2
        if row["suffix"] in (0, 1) and row["query"] == query_variant:
            groups[row["group"]][row["cell"], row["suffix"]] = row
    for group, items in groups.items():
        field = next(iter(items.values()))["field"]
        layer, point = locations[field]
        if any(point not in r["anchors"] for r in items.values()):
            continue
        block = unit.text_backbone.layers[layer]
        activations = {key: capture_one(unit, row["models"][model], layer, point, device)
                       for key, row in items.items()}
        clean = {key: score_answers(unit.forward_model, row["models"][model], device)
                 for key, row in items.items()}
        for key, row in items.items():
            cell, suffix = key
            source = activations[key]
            record = row["models"][model]
            cross = transfer_pairs(cell)["cross_format_different_date"]
            for arm, donor_cell in {**transfer_pairs(cell), "matched_norm": cross}.items():
                # Swap the two paraphrased suffixes symmetrically in every arm.
                donor_key = (donor_cell, 1 - suffix)
                donor = items[donor_key]
                patch = activations[donor_key]
                if arm == "matched_norm":
                    patch = matched_norm(source, patch, f"{model}/{row['id']}/{layer}/{point}")
                after = score_answers(unit.forward_model, record, device, block, patch,
                                      record["positions"][point]["index"])
                clean_margin = clean[key]["other_minus_recipient"]
                delta = after["other_minus_recipient"] - clean_margin
                donor_clean = clean[donor_key]["other_minus_recipient"]
                different_date = donor["date"] != row["date"]
                denominator = (-donor_clean - clean_margin
                               if different_date and clean[key]["correct"] and clean[donor_key]["correct"] else None)
                yield {"group": group, "field": field, "model": model, "layer": layer, "point": point,
                       "recipient": row["id"], "donor": donor["id"], "arm": arm,
                       "recipient_format": row["format"], "donor_format": donor["format"],
                       "recipient_anchor": row["anchors"][point], "donor_anchor": donor["anchors"][point],
                       "recipient_position": record["positions"][point]["index"],
                       "donor_position": donor["models"][model]["positions"][point]["index"],
                       "recipient_token_count": len(record["ids"]),
                       "donor_token_count": len(donor["models"][model]["ids"]),
                       "recipient_answer_tokens": record["answers"],
                       "donor_answer_tokens": donor["models"][model]["answers"],
                       "clean": clean[key], "donor_clean": clean[donor_key],
                       "patched": after, "margin_gain": delta,
                       "normalized_recovery": delta / denominator if denominator and denominator > 0 else None,
                       "perturbation_norm": float((patch.float() - source.float()).norm()),
                       "donor_delta_norm": float((activations[donor_key].float() - source.float()).norm())}


def prepare_inputs(args, meta):
    prep, digest = sealed(args.prepared)
    if any(prep[key] != value for key, value in meta.items()):
        raise ValueError("prepared data does not match this contract")
    return list(jsonl(args.prepared / f"{args.split}.jsonl")), digest


def patch_summary(raw, resamples):
    groups = defaultdict(list)
    for row in raw:
        groups[row["field"], row["recipient_format"], row["group"], row["arm"]].append(row)
    metrics = {
        "margin_gain": lambda row: row["margin_gain"],
        "clean_accuracy": lambda row: row["clean"]["correct"],
        "patched_accuracy": lambda row: row["patched"]["correct"],
        "patched_foil_rate": lambda row: row["patched"]["foil_preferred"],
        "recovery": lambda row: row["normalized_recovery"],
    }
    by = ("model", "field", "direction", "arm")
    observations = []
    for (field, direction, _group, arm), block in groups.items():
        values = {}
        for metric, read in metrics.items():
            samples = [value for row in block if (value := read(row)) is not None]
            values[metric] = float(np.mean(samples)) if samples else None
        observations.append(dict(model=block[0]["model"], field=field, direction=direction, arm=arm, **values))
    contrasts = []
    for (field, direction, group, arm), cross in groups.items():
        if arm != "cross_format_different_date":
            continue
        treatment = {row["recipient"]: row["margin_gain"] for row in cross}
        for control in ("matched_norm", "same_format_different_date", "cross_format_same_date"):
            matched = {row["recipient"]: row["margin_gain"] for row in groups[field, direction, group, control]}
            if treatment.keys() != matched.keys():
                raise ValueError("patch comparisons require identical recipients in each arm")
            contrasts.append({"model": cross[0]["model"], "field": field, "direction": direction,
                              "arm": f"cross_minus_{control}", "margin_gain": float(np.mean([
                                  gain - matched[case] for case, gain in treatment.items()]))})
    return summarize(observations, by, metrics, resamples) + summarize(contrasts, by, ("margin_gain",), resamples)


@torch.inference_mode()
def run(args, spec, meta, registry):
    started = time.monotonic()
    rows, prep_sha = prepare_inputs(args, meta)
    if args.limit_groups is not None:
        if args.split != "discovery" or args.limit_groups < 1:
            raise ValueError("smoke limits require discovery and a positive group cap per field")
        permitted = set()
        for field in FIELDS:
            permitted.update(sorted({r["group"] for r in rows if r["field"] == field})[:args.limit_groups])
        rows = [r for r in rows if r["group"] in permitted]
    if args.mode == "patch" and args.plan is None:
        raise ValueError("patching requires a sealed discovery plan")
    plan, plan_sha = (sealed(args.plan) if args.plan else (None, None))
    if plan is not None and (plan.get("mode") != "measure" or plan.get("split") != "discovery"
                             or plan.get("preparedSha256") != prep_sha
                             or plan.get("designSha256") != sha256_file(Path(__file__).parents[1] / "v3" / "temporal_format.py")
                             or (plan["smoke"] and args.limit_groups is None)):
        raise ValueError("patch/confirmation plan does not match the full sealed preparation")
    if args.split == "heldout" and plan is None:
        raise ValueError("confirmation requires a discovery freeze")
    args.output.mkdir(exist_ok=False)
    measurements, summaries = [], []
    for model in args.models:
        unit = load_frozen_v3_model(registry[model], args.device, local_files_only=True)
        for field, key in (("model_id", "id"), ("revision", "revision"), ("tokenizer_revision", "tokenizer_revision")):
            if unit.provenance[field] != meta["models"][model][key]:
                raise ValueError("backbone revision differs from the sealed contract")
        if args.mode == "measure":
            raw = [{**row, "model": model} for row in measure(unit, model, rows, args.device)]
            summaries.extend(summarize(raw, ("model", "field", "condition", "query_match", "point", "layer", "kind"),
                                       ("semantic", "format", "gap"), spec["bootstrap_resamples"]))
        else:
            locations = {x["field"]: (x["layer"], x["point"]) for x in plan["locations"] if x["model"] == model}
            raw = list(patch_rows(unit, rows, model, locations, args.device))
            summaries.extend(patch_summary(raw, spec["bootstrap_resamples"]))
        measurements.extend(raw)
        del unit
        print(model, len(raw), "rows", flush=True)
    _write_jsonl(args.output / "measurements.jsonl", measurements)
    write_json(args.output / "summary.json", summaries)
    info = {**meta, "mode": args.mode, "split": args.split, "preparedSha256": prep_sha,
            "smoke": args.limit_groups is not None, "planSha256": plan_sha,
            "elapsedSeconds": time.monotonic() - started,
            "peakRssKiB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "peakGpuReservedBytes": torch.cuda.max_memory_reserved() if args.device.startswith("cuda") else None}
    if args.mode == "measure" and args.split == "discovery":
        info["locations"] = nominate(summaries)
    seal(args.output, info, ["measurements.jsonl", "summary.json"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "measure", "patch"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepared", type=Path)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--split", choices=SPLITS, default="discovery")
    parser.add_argument("--models", nargs="+", choices=MODEL_ORDER, default=MODEL_ORDER)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit-groups", type=int)
    args = parser.parse_args()
    if args.mode != "prepare" and args.prepared is None:
        parser.error("measure and patch require --prepared")
    spec, reference = read_contract(args.config)
    if spec["experiment_id"] != DATASET:
        raise ValueError("wrong Experiment B configuration")
    registry, tokenizers = load_tokenizer_contract(reference)
    meta = {"dataset": DATASET, "checkpointSha256": reference["checkpoint_manifest_sha256"],
            "configSha256": sha256_file(args.config), "models": {
                key: {"id": layout.model_id, "revision": layout.revision,
                      "tokenizer_revision": layout.tokenizer_revision} for key, layout in registry.items()}}
    if args.mode == "prepare":
        prepare(args, spec, meta, tokenizers)
    else:
        run(args, spec, meta, registry)


if __name__ == "__main__":
    main()
