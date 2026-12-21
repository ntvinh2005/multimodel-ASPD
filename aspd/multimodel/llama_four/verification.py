"""Mentor-only native verification and held-out projection-window intervention."""

import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM

from .native import PROJECTIONS, tokenizers, verify_adapter, verify_snapshot

PROBES = (
    "Explain why the sky changes color near sunset.",
    "Write two sentences about a quiet garden.",
)


@torch.inference_mode()
def native_verify(sources, paths, device):
    for key, source in sources.items():
        verify_snapshot(source, paths[key])
    tokens = tokenizers(paths)
    reports = {}
    for name in sources:
        native = (
            AutoModelForCausalLM.from_pretrained(
                paths["base"],
                local_files_only=True,
                dtype=torch.bfloat16,
                attn_implementation="sdpa",
                device_map={"": device},
            )
            .eval()
            .requires_grad_(False)
        )
        tokenizer = tokens[name]
        prompts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": text}], tokenize=True, add_generation_prompt=True
            )
            for text in PROBES
        ]
        generation_eos = native.generation_config.eos_token_id
        if isinstance(generation_eos, int):
            generation_eos = [generation_eos]
        if tokenizer.eos_token_id not in generation_eos:
            raise ValueError("Generation EOS does not include the tokenizer's EOS")
        for special in ("<|eot_id|>", "<|end_of_text|>"):
            if tokenizer.convert_tokens_to_ids(special) not in generation_eos:
                raise ValueError(f"Missing native stop token {special}")
        rows = [torch.tensor([ids], device=device) for ids in prompts]
        if name == "base":
            reports[name] = {
                "eos_token_ids": generation_eos,
                "probe_lengths": [len(row) for row in prompts],
            }
            continue
        config = verify_adapter(paths[name])
        plain_weight = native.model.layers[0].self_attn.q_proj.weight.detach().float().clone()
        wrapped = PeftModel.from_pretrained(native, paths[name], is_trainable=False).eval()
        lora = wrapped.get_base_model().model.layers[0].self_attn.q_proj
        correct_delta = (
            lora.lora_B.default.weight.float() @ lora.lora_A.default.weight.float()
        ) * config["scale"]
        before = [wrapped(ids, use_cache=False).logits[:, -1].float() for ids in rows]
        merged = wrapped.merge_and_unload(safe_merge=True).eval().requires_grad_(False)
        after = [merged(ids, use_cache=False).logits[:, -1].float() for ids in rows]
        observed_delta = (
            merged.model.layers[0].self_attn.q_proj.weight.detach().float() - plain_weight
        )
        rounded = (plain_weight + correct_delta).to(torch.bfloat16).float() - plain_weight
        differences = [
            float((a - b).norm() / a.norm().clamp_min(1e-8))
            for a, b in zip(before, after, strict=True)
        ]
        rounding = float(
            (observed_delta - correct_delta).norm() / correct_delta.norm().clamp_min(1e-8)
        )
        merge_delta_relative = float(
            (observed_delta - rounded).norm() / rounded.norm().clamp_min(1e-8)
        )
        if max(differences) > 0.025 or merge_delta_relative > 0.05:
            raise ValueError(f"{name} did not meet the merge parity tolerance")
        reports[name] = {
            **config,
            "probe_relative_l2": differences,
            "delta_rounding_relative_l2": rounding,
            "reference_merge_relative_l2": merge_delta_relative,
            "eos_token_ids": generation_eos,
        }
        del lora, wrapped, merged, native
    return reports


def matrix_names(layers):
    for layer in layers:
        for projection in PROJECTIONS:
            branch = (
                "self_attn" if projection in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp"
            )
            yield f"model.layers.{layer}.{branch}.{projection}.weight"


def contrastive_inputs(tok, sample):
    prompt = sample["prompt"]
    prefix = tok(prompt, add_special_tokens=True).input_ids
    rows = []
    for suffix in (sample["preferred"], sample["foil"]):
        ids = tok(prompt + suffix, add_special_tokens=True).input_ids
        if ids[: len(prefix)] != prefix or len(ids) <= len(prefix):
            raise ValueError("Cannot exactly match the prompt/continuation token boundary")
        rows.append((ids, len(prefix)))
    return rows


@torch.inference_mode()
def window_probe(base, donor, tokenizer, samples, device):
    """Swap exactly the matrices in each eight-layer window, then undo the swap."""
    samples = [contrastive_inputs(tokenizer, sample) for sample in samples]
    if not samples:
        raise ValueError("Provide an independent nonempty localization discovery set")
    targets, reference = dict(donor.named_parameters()), dict(base.named_parameters())

    def score(model):
        margins = []
        for pair in samples:
            values = []
            for sequence, prefix in pair:
                ids = torch.tensor([sequence], device=device)
                output = model(ids, use_cache=False).logits[0, prefix - 1 : -1].float()
                log_probs = output.log_softmax(-1).gather(-1, ids[0, prefix:, None]).flatten()
                values.append((float(log_probs.sum()), float(log_probs.mean())))
            margins.append([a - b for a, b in zip(*values, strict=True)])
        return margins

    results = {"reference": score(base), "donor": score(donor), "windows": {}}
    # Only one device need hold optimizer-free models. In-place restore reduces functional-call duplication.
    for start in range(25):
        names = tuple(matrix_names(range(start, start + 8)))
        original = {name: reference[name].detach().cpu().clone() for name in names}
        try:
            for name in names:
                reference[name].copy_(targets[name])
            results["windows"][str(start)] = score(base)
        finally:
            for name, value in original.items():
                reference[name].copy_(value)
    return results


def read_localization(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
