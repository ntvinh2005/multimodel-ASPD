"""Small frozen-model precision reference and native language-modeling diagnostic."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import torch

from aspd.multimodel.cli.experiment_c_corpus_audit import pile_prefix
from aspd.multimodel.cli.experiment_c_inference import CONFIG, load_arm
from aspd.multimodel.cli.experiment_c_localization import coordinates, run_direction
from aspd.multimodel.cli.experiment_c_olmo_milsub import write
from aspd.multimodel.v3.experiment_c import ORDER, ExperimentC, sha256
from aspd.multimodel.v3.experiment_c_population import contrastive_population

GENERAL_VALIDATION_BUCKETS = frozenset(range(10))


def select_validation(path, spec):
    from aspd.multimodel.v3.data import HashSplitPolicy, SourceDocument

    split = HashSplitPolicy(1000, GENERAL_VALIDATION_BUCKETS, frozenset(range(10, 20)), 0)
    rows = []
    for row in pile_prefix(path, 1024, spec.data["dataset_revision"]):
        # The production split keys on the raw-byte text SHA, not the JSON-encoded digest.
        raw_sha = hashlib.sha256(row["text"].encode()).hexdigest()
        doc = SourceDocument(raw_sha, row["source_group"], row["text"], row["id"])
        if split.split(doc) == "validation":
            rows.append({**row, "text_sha256": raw_sha})
    if not rows:
        raise ValueError("no general validation documents were available")
    return rows


@torch.inference_mode()
def language_modeling(model, tokenizer, rows):
    result = []
    for row in rows:
        ids = tokenizer(
            row["text"],
            add_special_tokens=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        ).input_ids.to(model.device)
        if ids.shape[-1] < 2:
            continue
        logits = model(input_ids=ids, use_cache=False).logits[:, :-1].float()
        losses = -logits.log_softmax(-1).gather(-1, ids[:, 1:, None]).squeeze(-1)
        result.append(
            {
                "document_id": row["id"],
                "sha256": row["text_sha256"],
                "target_tokens": losses.numel(),
                "nll_sum": float(losses.sum()),
                "total_text_bytes": len(row["text"].encode()),
            }
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshots", type=Path, required=True)
    parser.add_argument("--pile-prefix", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spec = ExperimentC.load(CONFIG)
    docs = select_validation(args.pile_prefix, spec)
    raw = {
        "status": "DIAGNOSTIC_ONLY",
        "general_prefix_sha256": sha256(args.pile_prefix),
        "source_revisions": {source.key: source.revision for source in spec.models},
        "controls": {"tf32": False, "identical_tensor_geometry_per_precision": True},
        "precision": {},
        "general_native_validation": {},
    }
    torch.backends.cuda.matmul.allow_tf32 = False
    # First template of every second discovery family, selected by coordinates alone.
    prompts = contrastive_population("localization_discovery")[::10]
    for dtype, precision in ((torch.bfloat16, "bf16"), (torch.float32, "fp32")):
        models, tokenizers = {}, {}
        for i, key in enumerate(ORDER):
            models[key], tokenizers[key] = load_arm(
                spec, args.snapshots, key, f"cuda:{i}", dtype=dtype
            )
        matched, excluded = coordinates(prompts, tokenizers)
        raw["matched"] = matched
        raw["excluded"] = excluded
        pad = tokenizers["reference"].pad_token_id
        if pad is None:
            pad = tokenizers["reference"].eos_token_id
        raw["precision"][precision] = {}
        for receiver, donor in (ORDER, ORDER[::-1]):
            raw["precision"][precision][receiver] = run_direction(
                receiver,
                models[receiver],
                models[donor],
                matched,
                pad,
                16,
                full=False,
            )
            if dtype == torch.bfloat16:
                raw["general_native_validation"][receiver] = language_modeling(
                    models[receiver],
                    tokenizers[receiver],
                    docs,
                )
        models.clear()
        torch.cuda.empty_cache()
    write(args.output, raw)


if __name__ == "__main__":
    main()
