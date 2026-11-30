"""Prepare a sealed deep temporal split and benchmark frozen native behavior."""

from __future__ import annotations

import argparse
import resource
import time
from collections import defaultdict
from pathlib import Path

import torch

from aspd.multimodel.cli.evaluate_temporal_format import jsonl, seal, sealed
from aspd.multimodel.cli.prepare_aspd_v3_induction import _write_jsonl
from aspd.multimodel.cli.prepare_aspd_v3_negation import load_tokenizer_contract, read_contract
from aspd.multimodel.posthoc.artifacts import sha256_file, write_json
from aspd.multimodel.v3 import deep_temporal_design as design
from aspd.multimodel.v3.deep_temporal import (
    CHECKPOINT,
    SPLITS,
    audit_prepared,
    paired_bootstrap,
    prepare_case,
    sequence_log_probability,
    validate_families,
)
from aspd.multimodel.v3.induction import MODEL_ORDER
from aspd.multimodel.v3.models import load_frozen_v3_model

PROPOSAL = {
    "min_confirmation_families": 20,
    "literal_accuracy_min": 0.8,
    "forced_accuracy_min": 0.8,
    "primary_ci_lower_vs_chance": 0.5,
}


def contract(config):
    _, ref = read_contract(config)
    if ref["checkpoint_manifest_sha256"] != CHECKPOINT:
        raise ValueError("requires frozen ASPD step 61036")
    registry, tokenizers = load_tokenizer_contract(ref)
    revisions = {
        m: {"id": s.model_id, "revision": s.revision, "tokenizer_revision": s.tokenizer_revision}
        for m, s in registry.items()
    }
    return (
        registry,
        tokenizers,
        {
            "dataset": design.EXPERIMENT,
            "models": revisions,
            "checkpointSha256": CHECKPOINT,
            "configSha256": sha256_file(config),
            "driverSha256": sha256_file(Path(__file__)),
            "designSourceSha256": sha256_file(Path(design.__file__)),
        },
    )


def prepare(args, metadata, tokenizers):
    rows = {s: [prepare_case(r, tokenizers) for r in design.generate(s)] for s in SPLITS}
    all_rows = [r for rs in rows.values() for r in rs]
    validate_families(all_rows, {k: v for s in SPLITS for k, v in design.signatures(s).items()})
    inventory = audit_prepared(all_rows)
    args.output.mkdir(exist_ok=False, parents=True)
    for s, items in rows.items():
        _write_jsonl(args.output / f"{s}.jsonl", items)
        print(s, len({r["family"] for r in items}), len(items), flush=True)
    write_json(args.output / "audit.json", inventory)
    write_json(
        args.output / "design.json",
        {
            "experiment": design.EXPERIMENT,
            "contrasts": design.CONTROLLED_CONTRASTS,
            "proposed_decisions": PROPOSAL,
            "confirmation_requires": "lead-approved frozen plan and complete discovery",
        },
    )
    seal(args.output, metadata, ["discovery.jsonl", "heldout.jsonl", "audit.json", "design.json"])


@torch.inference_mode()
def score(unit, rec, device):
    prefix = rec["ids"]
    answers = rec["answers"]
    raw = []
    for answer in answers:
        inp = torch.tensor([prefix + answer[:-1]], device=device)
        logits = unit.forward_model(
            input_ids=inp, use_cache=False, logits_to_keep=len(answer), return_dict=True
        ).logits[0]
        raw.append(sequence_log_probability(logits, answer))
    return raw


@torch.inference_mode()
def prefix_write(unit, ids, index, device):
    """Native decoder writes using a shared anchor, before answer preparation."""
    out = unit.forward_model(
        input_ids=torch.tensor([ids], device=device),
        use_cache=False,
        output_hidden_states=True,
        logits_to_keep=1,
        return_dict=True,
    )
    return torch.stack([state[0, index].float().cpu() for state in out.hidden_states])


def summarize(rows):
    cells = defaultdict(list)
    for r in rows:
        key = tuple(r[k] for k in ("operation", "mode", "stratum"))
        cells[key].append(r)
    data = []
    for (task, mode, stratum), block in sorted(cells.items()):
        data.append(
            {
                "operation": task,
                "mode": mode,
                "stratum": stratum,
                "prompts": len(block),
                "ties": sum(r["correct"] is None for r in block),
                "accuracy": paired_bootstrap(
                    (r["family"], 0.5 if r["correct"] is None else float(r["correct"]))
                    for r in block
                ),
                "margin": paired_bootstrap((r["family"], r["margin"]) for r in block),
                "answer_order": {
                    str(i): sum(r["correct_index"] == i for r in block) for i in (0, 1)
                },
            }
        )
    return data


def select_rows(args, prep_sha):
    if args.split == "heldout":
        if args.limit_families is not None or args.freeze is None:
            raise ValueError("confirmation requires a frozen full-discovery admission")
        lock, _ = sealed(args.freeze)
        if (
            lock.get("preparedSha256") != prep_sha
            or lock.get("benchmark")
            or not lock.get("leadAdmitted")
        ):
            raise ValueError("confirmation admission is incompatible or missing")
        if args.model not in lock.get("operations", {}):
            raise ValueError("model has no approved confirmation operations")
    else:
        lock = None
    rows = list(jsonl(args.prepared / f"{args.split}.jsonl"))
    if lock is not None:
        rows = [r for r in rows if r["operation"] in lock["operations"][args.model]]
    if args.limit_families is not None:
        if args.limit_families < 1:
            raise ValueError("family limit must be positive")
        allowed = set(sorted({r["family"] for r in rows})[: args.limit_families])
        rows = [r for r in rows if r["family"] in allowed]
    if not rows:
        raise ValueError("empty behavioral cohort")
    return rows


def measure(args, metadata, registry):
    began = time.monotonic()
    prepared, prep_sha = sealed(args.prepared)
    if any(
        prepared.get(k) != metadata[k]
        for k in ("dataset", "models", "checkpointSha256", "configSha256", "designSourceSha256")
    ):
        raise ValueError("sealed preparation differs from the active contract")
    rows = select_rows(args, prep_sha)
    unit = load_frozen_v3_model(registry[args.model], args.device, local_files_only=True)
    expected = metadata["models"][args.model]
    if (
        unit.provenance["model_id"],
        unit.provenance["revision"],
        unit.provenance["tokenizer_revision"],
    ) != (expected["id"], expected["revision"], expected["tokenizer_revision"]):
        raise ValueError("loaded backbone provenance is inconsistent")
    args.output.mkdir(exist_ok=False, parents=True)
    results = []
    state_audit = []
    for row in rows:
        rec = row["models"][args.model]
        raw = score(unit, rec, args.device)
        right = row["correct_index"]
        margin = raw[right] - raw[1 - right]
        results.append(
            {
                "example": row["id"],
                "family": row["family"],
                "operation": row["operation"],
                "mode": row["mode"],
                "order": row["order"],
                "log_probabilities": raw,
                "margin": margin,
                "correct": None if margin == 0 else margin > 0,
                "correct_index": right,
                "answer_lengths": list(map(len, rec["answers"])),
                "stratum": "/".join(
                    str(row["metadata"].get(k, "-"))
                    for k in ("domain", "form", "format", "granularity")
                ),
                "prefix_anchor": row["prefix_anchor"],
                "query_anchor": row["query_anchor"],
            }
        )
    # Audit causal prefix parity for two distinct futures. Position indices were
    # already certified during preparation. Report measured drift instead of assuming bitwise equality.
    prefix_pairs = defaultdict(list)
    for row in rows:
        if row["mode"] == "literal":
            prefix_pairs[row["family"], row["variant"]].append(row)
    for group, pair in sorted(prefix_pairs.items()):
        if len(pair) < 2:
            continue
        left, right = pair[:2]
        x, y = (r["models"][args.model] for r in (left, right))
        a = prefix_write(unit, x["ids"], x["prefix_last"], args.device)
        b = prefix_write(unit, y["ids"], y["prefix_last"], args.device)
        state_audit.append(
            {
                "family": group[0],
                "variant": group[1],
                "examples": [left["id"], right["id"]],
                "source_anchors": [left["prefix_anchor"], right["prefix_anchor"]],
                "per_layer_max_abs": (a - b).abs().amax(-1).tolist(),
            }
        )
        if len(state_audit) >= 8:
            break
    _write_jsonl(args.output / "scores.jsonl", results)
    write_json(args.output / "summary.json", summarize(results))
    write_json(args.output / "prefix-causal-audit.json", state_audit)
    seal(
        args.output,
        {
            **metadata,
            "split": args.split,
            "model": args.model,
            "preparedSha256": prep_sha,
            "benchmark": args.limit_families is not None,
            "families": len({r["family"] for r in rows}),
            "seconds": time.monotonic() - began,
            "rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved()
            if args.device.startswith("cuda")
            else None,
        },
        ["scores.jsonl", "summary.json", "prefix-causal-audit.json"],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "screen"))
    for k in ("config", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    for k in ("prepared", "freeze"):
        p.add_argument("--" + k, type=Path)
    p.add_argument("--model", choices=MODEL_ORDER)
    p.add_argument("--split", choices=SPLITS, default="discovery")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--limit-families", type=int)
    args = p.parse_args()
    registry, tokenizers, metadata = contract(args.config)
    if args.stage == "prepare":
        prepare(args, metadata, tokenizers)
    else:
        if args.model is None or args.prepared is None:
            p.error("screening needs a model and a sealed preparation")
        measure(args, metadata, registry)


if __name__ == "__main__":
    main()
