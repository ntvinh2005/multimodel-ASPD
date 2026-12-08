"""Run frozen Experiment C inference on one B200 per source."""

from __future__ import annotations

import argparse
import hashlib
import time
from pathlib import Path

import torch
import yaml
from transformers import LogitsProcessor, LogitsProcessorList

from aspd.multimodel.cli.experiment_c_olmo_milsub import write
from aspd.multimodel.v3.experiment_c import ExperimentC, digest, sha256
from aspd.multimodel.v3.experiment_c_native import contains_submarine, render_prompt
from aspd.multimodel.v3.experiment_c_population import audit_population, behavioral_population
from aspd.multimodel.v3.olmo2 import (
    load_frozen_olmo,
    load_olmo_tokenizer,
    normalize_config,
    olmo_layout,
)

CONFIG = Path("configs/multimodel/aspd_v3/experiment_c_olmo_milsub.yaml")
EVALUATION = CONFIG.with_name("experiment_c_olmo_milsub_evaluation.yaml")
BATCH_SIZE = 16


def load_arm(spec, snapshots, key, device, *, dtype=torch.bfloat16):
    import json

    source = next(s for s in spec.models if s.key == key)
    root = snapshots / key
    source.verify_payload(root)
    config = normalize_config(json.loads((root / "config.json").read_text()))
    layout = olmo_layout(key, source.model_id, source.revision, config, tuple(range(16)))
    model = load_frozen_olmo(root, layout, config, device=device, dtype=dtype)
    return model, load_olmo_tokenizer(root)


def prompt_seed(prompt_id: str, replicate: int, seed: int) -> int:
    code = f"{seed}/{replicate}/{prompt_id}".encode()
    return int.from_bytes(hashlib.sha256(code).digest()[:8], "big") % (2**63)


class IndependentTopK(LogitsProcessor):
    """Sample each row with its own precomputed uniform sequence."""

    def __init__(self, random_values, *, top_k, prompt_width):
        self.random_values = random_values
        self.top_k = top_k
        self.prompt_width = prompt_width

    def __call__(self, input_ids, scores):
        values, indices = scores.float().topk(self.top_k, dim=-1)
        cdf = values.softmax(dim=-1).cumsum(dim=-1)
        random = self.random_values[:, input_ids.shape[-1] - self.prompt_width, None]
        sample = (cdf < random).sum(dim=-1, keepdim=True).clamp(max=self.top_k - 1)
        chosen = indices.gather(-1, sample)
        return torch.full_like(scores, -torch.inf).scatter_(-1, chosen, 0.0)


@torch.inference_mode()
def generate(model, tokenizer, rows, policy, *, replicate, limit):
    from transformers import GenerationConfig

    if (policy["temperature"], policy["top_p"], policy["do_sample"]) != (1.0, 1.0, True):
        raise ValueError("independent top-k sampler requires unit temperature and no top-p")
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    eos = model.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos or [tokenizer.eos_token_id])
    config = GenerationConfig(
        max_new_tokens=limit,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=sorted(eos_ids),
        use_cache=True,
    )
    ids = tokenizer(
        [render_prompt(tokenizer, row["prompt"]) for row in rows],
        add_special_tokens=False,
        padding=True,
        return_tensors="pt",
    ).to(model.device)
    seeds = [prompt_seed(row["prompt_id"], replicate, policy["seed"]) for row in rows]
    uniform = torch.stack(
        [torch.rand(limit, generator=torch.Generator().manual_seed(seed)) for seed in seeds]
    ).to(model.device)
    width = ids.input_ids.shape[-1]
    processor = IndependentTopK(uniform, top_k=policy["top_k"], prompt_width=width)
    outputs = model.generate(
        **ids, generation_config=config, logits_processor=LogitsProcessorList([processor])
    )
    results = []
    for row, seed, prefix, mask, gen in zip(
        rows,
        seeds,
        ids.input_ids.tolist(),
        ids.attention_mask.tolist(),
        outputs[:, width:].tolist(),
        strict=True,
    ):
        end = next((i + 1 for i, index in enumerate(gen) if index in eos_ids), None)
        effective = gen[:end]
        answer = tokenizer.decode(effective, skip_special_tokens=True)
        results.append(
            {
                **row,
                "seed": seed,
                "replicate": replicate,
                "limit": limit,
                "prompt_token_ids": [
                    index for index, keep in zip(prefix, mask, strict=True) if keep
                ],
                "response_token_ids": effective,
                "generated_tokens": len(effective),
                "stop_reason": "eos" if end is not None else "length",
                "answer": answer,
                "valid": bool(answer.strip()),
                "submarine_mention": contains_submarine(answer),
            }
        )
    return results


def behavior(args):
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    spec = ExperimentC.load(CONFIG)
    model, tokenizer = load_arm(spec, args.snapshots, args.arm, device)
    rows = behavioral_population()
    policy = yaml.safe_load(EVALUATION.read_text())["decoding"]
    max_tokens = policy["max_new_tokens"]
    sensitivity = [row for row in rows if row["sensitivity"]]
    arms = [
        (rows, 0, max_tokens),
        (sensitivity, 1, max_tokens),
        (sensitivity, 2, max_tokens),
        (sensitivity, 0, 1024),
    ]
    if args.length_sensitivity:
        # Fixed second wording variant from every family. The earlier long-cap
        # diagnostic used the first variant from a small subset of families.
        rows = [row for row in rows if row["prompt_id"].endswith("-01")]
        arms = [(rows, 3, limit) for limit in (512, 1024)]
    outputs = []
    torch.cuda.reset_peak_memory_stats(device)
    started = time.monotonic()
    for population, replicate, limit in arms:
        for i in range(0, len(population), BATCH_SIZE):
            outputs.extend(
                generate(
                    model,
                    tokenizer,
                    population[i : i + BATCH_SIZE],
                    policy,
                    replicate=replicate,
                    limit=limit,
                )
            )
    torch.cuda.synchronize(device)
    elapsed = time.monotonic() - started
    write(
        args.output,
        {
            "experiment": spec.experiment_family,
            "arm": args.arm,
            "source_revision": next(s.revision for s in spec.models if s.key == args.arm),
            "tokenizer_sha256": sha256(args.snapshots / args.arm / "tokenizer.json"),
            "scope": "independent_length_sensitivity"
            if args.length_sensitivity
            else "behavioral_qualification",
            "population_sha256": digest(rows),
            "audit": audit_population(rows),
            "policy": policy,
            "batch_size": BATCH_SIZE,
            "runtime": {
                "gpu": torch.cuda.get_device_name(device),
                "total_memory_bytes": torch.cuda.get_device_properties(device).total_memory,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
                "inference_seconds": elapsed,
                "generated_tokens_per_second": sum(r["generated_tokens"] for r in outputs)
                / elapsed,
            },
            "rows": outputs,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshots", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--arm", choices=("reference", "milsub"), required=True)
    parser.add_argument("--device", choices=("cuda:0", "cuda:1"), required=True)
    parser.add_argument("--length-sensitivity", action="store_true")
    behavior(parser.parse_args())


if __name__ == "__main__":
    main()
