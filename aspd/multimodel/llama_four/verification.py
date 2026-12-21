"""Mentor-only native verification and held-out projection-window intervention."""

import json
from pathlib import Path

import torch

from .native import PROJECTIONS, load_native, tokenizers, verify_adapter, verify_snapshot

PROBES = (
    "Explain why the sky changes color near sunset.",
    "Write two sentences about a quiet garden.",
)


@torch.inference_mode()
def native_verify(settings, sources, layouts, paths, device):
    for key, source in sources.items():
        verify_snapshot(source, paths[key])
    tokens = tokenizers(paths)
    reports = {}
    for name in sources:
        tokenizer = tokens[name]
        prompts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": text}],
                tokenize=True,
                add_generation_prompt=True,
                return_dict=False,
            )
            for text in PROBES
        ]
        rows = [torch.tensor([ids], device=device) for ids in prompts]
        probe = {}
        config = verify_adapter(paths[name]) if name != "base" else None

        def measure_before_merge(wrapped, *, probe=probe, rows=rows, config=config):
            lora = wrapped.get_base_model().model.layers[0].self_attn.q_proj
            probe["plain_weight"] = lora.get_base_layer().weight.detach().float().clone()
            probe["correct_delta"] = (
                lora.lora_B.default.weight.float() @ lora.lora_A.default.weight.float()
            ) * config["scale"]
            probe["before"] = [wrapped(ids, use_cache=False).logits[:, -1].float() for ids in rows]

        native, _ = load_native(
            settings,
            layouts[name],
            paths,
            torch.device(device),
            before_merge=measure_before_merge if config else None,
            keep_reference=False,
        )
        generation_eos = native.generation_config.eos_token_id
        if isinstance(generation_eos, int):
            generation_eos = [generation_eos]
        if tokenizer.eos_token_id not in generation_eos:
            raise ValueError("Generation EOS does not include the tokenizer's EOS")
        for special in ("<|eot_id|>", "<|end_of_text|>"):
            if tokenizer.convert_tokens_to_ids(special) not in generation_eos:
                raise ValueError(f"Missing native stop token {special}")
        if name == "base":
            reports[name] = {
                "eos_token_ids": generation_eos,
                "probe_lengths": [len(row) for row in prompts],
            }
        else:
            after = [native(ids, use_cache=False).logits[:, -1].float() for ids in rows]
            plain_weight, correct_delta = probe["plain_weight"], probe["correct_delta"]
            merged_weight = native.model.layers[0].self_attn.q_proj.weight
            observed_delta = merged_weight.detach().float() - plain_weight
            # PEFT safe_merge rounds the adapter update to the base dtype before adding.
            dtype = merged_weight.dtype
            rounded = (plain_weight.to(dtype) + correct_delta.to(dtype)).float() - plain_weight
            differences = [
                float((a - b).norm() / a.norm().clamp_min(1e-8))
                for a, b in zip(probe["before"], after, strict=True)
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
        del native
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


def margin_scores(model, pairs, device):
    margins = []
    for pair in pairs:
        values = []
        for sequence, prefix in pair:
            ids = torch.tensor([sequence], device=device)
            output = model(ids, use_cache=False).logits[0, prefix - 1 : -1].float()
            log_probs = output.log_softmax(-1).gather(-1, ids[0, prefix:, None]).flatten()
            values.append((float(log_probs.sum()), float(log_probs.mean())))
        margins.append([a - b for a, b in zip(*values, strict=True)])
    return margins


def margin_effect(changed, baseline):
    effects = [
        [x - y for x, y in zip(pair, original, strict=True)]
        for pair, original in zip(changed, baseline, strict=True)
    ]
    return {
        "margins": changed,
        "paired_change": effects,
        "mean_change": [sum(values) / len(effects) for values in zip(*effects, strict=True)],
    }


@torch.inference_mode()
def window_probe(base, donor, tokenizer, samples, device, *, controls=None):
    """Measure both projection-swap directions on the same contrastive inputs."""
    cohorts = {"discovery": [contrastive_inputs(tokenizer, sample) for sample in samples]}
    if not cohorts["discovery"]:
        raise ValueError("Provide an independent nonempty localization discovery set")
    if controls is not None:
        cohorts["control"] = [contrastive_inputs(tokenizer, sample) for sample in controls]
        if not cohorts["control"]:
            raise ValueError("The supplied general-capability control cohort is empty")
    reference, targets = dict(base.named_parameters()), dict(donor.named_parameters())
    layer_count = base.config.num_hidden_layers
    if layer_count < 8 or layer_count != donor.config.num_hidden_layers:
        raise ValueError("Projection swapping needs aligned model depth and at least eight layers")
    results = {
        label: {
            "reference": margin_scores(base, pairs, device),
            "donor": margin_scores(donor, pairs, device),
            "windows": {},
        }
        for label, pairs in cohorts.items()
    }
    for start in range(layer_count - 7):
        names = tuple(matrix_names(range(start, start + 8)))
        if any(reference[name].shape != targets[name].shape for name in names):
            raise ValueError("Projection swap encountered unequal weight shapes")
        original = {
            name: (reference[name].detach().cpu().clone(), targets[name].detach().cpu().clone())
            for name in names
        }
        try:
            for name, (original_base, original_donor) in original.items():
                reference[name].copy_(original_donor)
                targets[name].copy_(original_base)
            for label, pairs in cohorts.items():
                cohort = results[label]
                cohort["windows"][str(start)] = {
                    "target_to_reference": margin_effect(
                        margin_scores(base, pairs, device), cohort["reference"]
                    ),
                    "reference_to_target": margin_effect(
                        margin_scores(donor, pairs, device), cohort["donor"]
                    ),
                }
        finally:
            for name, (original_base, original_donor) in original.items():
                reference[name].copy_(original_base)
                targets[name].copy_(original_donor)
    return {
        "layer_count": layer_count,
        "window_width": 8,
        "margin_order": ["sequence_log_probability_margin", "mean_token_log_probability_margin"],
        "cohorts": results,
    }


def read_localization(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
