"""Mentor-only native verification and held-out projection-window intervention."""

import json
import math
from contextlib import ExitStack
from pathlib import Path

import torch

from aspd.multimodel.v3.hooks import logical_weight_bias
from aspd.multimodel.v3.llama_four import ORDER
from aspd.multimodel.v3.registry import resolve_submodule

from .native import PROJECTIONS, load_native, tokenizers, verify_adapter, verify_snapshot

PROBES = (
    "Explain why the sky changes color near sunset.",
    "Write two sentences about a quiet garden.",
)


def capture_lora_factors(wrapped, layout):
    """Keep just the selected low-rank factors and actual PEFT scales."""
    backbone = wrapped.get_base_model()
    result = {}
    for target in layout.targets():
        key = target.key.split(".", 1)[1]
        _, layer = resolve_submodule(backbone, target.physical_module_candidates)
        if layer.fan_in_fan_out or layer.lora_variant or len(layer.active_adapters) != 1:
            raise ValueError(f"Unsupported PEFT merge geometry for {key}")
        (adapter,) = layer.active_adapters
        a = layer.lora_A[adapter].weight.detach()
        b = layer.lora_B[adapter].weight.detach()
        if a.shape[1] != target.d_in or b.shape != (target.d_out, a.shape[0]):
            raise ValueError(f"Unexpected LoRA size for {key}")
        result[key] = (a, b, float(layer.scaling[adapter]))
    return result


def squared_sum(tensor):
    return tensor.double().square().sum()


@torch.no_grad()
def merge_matrix_diagnostic(reference, merged, a, b, scale, common_inputs=None, *, row_chunk=128):
    """Compare effective BF16 Delta to FP32 LoRA and to PEFT's exact rounding order."""
    # PEFT uses one full matrix product. Preserve its product shape and dtype for
    # the independent arithmetic comparison, then reduce in bounded row chunks.
    cast = a.device.type == "cpu" and a.dtype in (torch.float16, torch.bfloat16)
    product_a, product_b = (a.float(), b.float()) if cast else (a, b)
    update = ((product_b @ product_a) * scale).to(a.dtype)
    sums = torch.zeros(9 if common_inputs is not None else 7, dtype=torch.float64, device=a.device)
    mismatch = torch.zeros((), dtype=torch.int64, device=a.device)
    nonzero = torch.zeros_like(mismatch)
    vanished = torch.zeros_like(mismatch)
    nonfinite = torch.zeros((), dtype=torch.bool, device=a.device)
    max_error = torch.zeros((), device=a.device)
    x = common_inputs.detach().float().to(a.device) if common_inputs is not None else None
    for begin in range(0, reference.shape[0], row_chunk):
        end = begin + row_chunk
        base = reference[begin:end]
        observed = merged[begin:end]
        intended = (
            (b[begin:end].float() @ a.float()) * scale
            if update.dtype != torch.float32
            else update[begin:end]
        )
        effective = observed.float() - base.float()
        expected = base + update[begin:end].to(base.dtype)
        arithmetic_error = observed.float() - expected.float()
        mismatch += (observed != expected).sum()
        max_error = torch.maximum(max_error, arithmetic_error.abs().amax())
        nonfinite.logical_or_(~(torch.isfinite(intended).all() & torch.isfinite(effective).all()))
        nonzero += (intended != 0).sum()
        vanished += ((intended != 0) & (effective == 0)).sum()
        sums[:7] += torch.stack(
            (
                squared_sum(intended),
                squared_sum(effective),
                squared_sum(effective - intended),
                (intended.double() * effective.double()).sum(),
                squared_sum(arithmetic_error),
                squared_sum(expected.float() - base.float()),
                squared_sum(base.float()),
            )
        )
        if x is not None:
            wanted, actual = x @ intended.T, x @ effective.T
            sums[7:] += torch.stack((squared_sum(wanted), squared_sum(actual - wanted)))
    if bool(nonfinite) or not bool(torch.isfinite(sums).all()):
        raise ValueError("Nonfinite LoRA merge or action diagnostic")
    ideal, effective, error, dot, rounding_error, expected, base_norm = sums.tolist()[:7]
    report = {
        "scale": scale,
        "lora_frobenius": math.sqrt(ideal),
        "merged_delta_frobenius": math.sqrt(effective),
        "relative_frobenius_error": math.sqrt(error / ideal) if ideal else None,
        "cosine_similarity": max(-1.0, min(1.0, dot / math.sqrt(ideal * effective)))
        if ideal and effective
        else None,
        "nonzero_lora_entries": int(nonzero),
        "nonzero_rounded_to_zero_entries": int(vanished),
        "fraction_nonzero_rounded_to_zero": int(vanished) / int(nonzero) if int(nonzero) else None,
        "peft_arithmetic_mismatches": int(mismatch),
        "peft_arithmetic_max_abs_error": float(max_error),
        "peft_arithmetic_relative_delta_error": math.sqrt(rounding_error / expected)
        if expected
        else None,
        "reference_frobenius": math.sqrt(base_norm),
        "relative_action_error": None,
        "action_input_rows": 0,
        "unresolved_denominators": [
            key
            for key, value in (
                ("lora_delta_energy", ideal),
                ("effective_delta_energy", effective),
                ("expected_rounded_delta_energy", expected),
            )
            if not value
        ],
    }
    if x is not None:
        energy, action_error = sums[7:].tolist()
        report["action_input_rows"] = x.shape[0]
        report["relative_action_error"] = math.sqrt(action_error / energy) if energy else None
        if not energy:
            report["unresolved_denominators"].append("lora_action_energy")
    return report


def merge_inventory(native, layout, reference, factors, common_inputs=None):
    matrices = {}
    for target in layout.targets():
        key = target.key.split(".", 1)[1]
        weight = logical_weight_bias(native, target)[0]
        row = merge_matrix_diagnostic(
            reference[key],
            weight,
            *factors[key],
            common_inputs.get(key) if common_inputs is not None else None,
        )
        layer, projection = key.split(".", 1)
        matrices[key] = {"layer": layer, "projection": projection, **row}

    def summary(rows):
        stats = {
            "matrices": len(rows),
            "arithmetic_mismatches": sum(v["peft_arithmetic_mismatches"] for _, v in rows),
            "matrices_with_unresolved_denominators": [
                key for key, v in rows if v["unresolved_denominators"]
            ],
        }
        for field in (
            "relative_frobenius_error",
            "relative_action_error",
            "fraction_nonzero_rounded_to_zero",
        ):
            resolved = [(key, v[field]) for key, v in rows if v[field] is not None]
            stats[f"worst_{field}"] = (
                dict(zip(("matrix", "value"), max(resolved, key=lambda pair: pair[1]), strict=True))
                if resolved
                else None
            )
        return stats

    return {
        "matrices": matrices,
        "summary": summary(list(matrices.items())),
        **{
            f"by_{field}": {
                item: summary([(key, row) for key, row in matrices.items() if row[field] == item])
                for item in sorted({row[field] for row in matrices.values()})
            }
            for field in ("layer", "projection")
        },
    }


def probe_native_inputs(native, layout, rows):
    inputs = {target.key.split(".", 1)[1]: [] for target in layout.targets()}
    with ExitStack() as stack:
        for target in layout.targets():
            key = target.key.split(".", 1)[1]
            _, layer = resolve_submodule(native, target.physical_module_candidates)

            def record(_module, args, *, key=key):
                value = args[0].detach()
                inputs[key].append(value.reshape(-1, value.shape[-1]).clone())

            stack.callback(layer.register_forward_pre_hook(record).remove)
        for ids in rows:
            native(ids, use_cache=False)
    return {key: torch.cat(records) for key, records in inputs.items()}


@torch.inference_mode()
def native_verify(settings, sources, layouts, paths, device, *, weight_digests=None):
    from .identity import effective_weights

    for key, source in sources.items():
        verify_snapshot(source, paths[key])
    tokens = tokenizers(paths)
    reports = {}
    common_inputs = None
    for name in ORDER:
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

        def measure_before_merge(wrapped, *, probe=probe, rows=rows, layout=layouts[name]):
            probe["factors"] = capture_lora_factors(wrapped, layout)
            probe["before"] = [wrapped(ids, use_cache=False).logits[:, -1].float() for ids in rows]

        native, reference = load_native(
            settings,
            layouts[name],
            paths,
            torch.device(device),
            before_merge=measure_before_merge if config else None,
            keep_reference=config is not None,
        )
        if weight_digests is not None:
            weight_digests[name] = effective_weights(native)
        generation_eos = native.generation_config.eos_token_id
        if isinstance(generation_eos, int):
            generation_eos = [generation_eos]
        if tokenizer.eos_token_id not in generation_eos:
            raise ValueError("Generation EOS does not include the tokenizer's EOS")
        for special in ("<|eot_id|>", "<|end_of_text|>"):
            if tokenizer.convert_tokens_to_ids(special) not in generation_eos:
                raise ValueError(f"Missing native stop token {special}")
        if name == "base":
            common_inputs = probe_native_inputs(native, layouts[name], rows)
            reports[name] = {
                "eos_token_ids": generation_eos,
                "probe_lengths": [len(row) for row in prompts],
            }
        else:
            after = [native(ids, use_cache=False).logits[:, -1].float() for ids in rows]
            differences = [
                float((a - b).norm() / a.norm()) if bool(a.norm() > 0) else None
                for a, b in zip(probe["before"], after, strict=True)
            ]
            details = merge_inventory(
                native, layouts[name], reference, probe["factors"], common_inputs
            )
            reports[name] = {
                **config,
                **details,
                "probe_logit_relative_l2": differences,
                "eos_token_ids": generation_eos,
            }
        del native, reference
    return reports


def matrix_names(layers):
    for layer in layers:
        for projection in PROJECTIONS:
            branch = (
                "self_attn" if projection in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp"
            )
            yield f"model.layers.{layer}.{branch}.{projection}.weight"


def contrastive_inputs(tok, sample, *, chat=False):
    prompt = sample["prompt"]
    if chat:
        prompt = tok.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )
    prefix = tok(prompt, add_special_tokens=not chat).input_ids
    rows = []
    for suffix in (sample["preferred"], sample["foil"]):
        ids = tok(prompt + suffix, add_special_tokens=not chat).input_ids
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
def window_probe(
    base,
    donor,
    tokenizer,
    samples,
    device,
    *,
    controls=None,
    starts=None,
    chat=False,
    donor_tokenizer=None,
):
    """Measure both projection-swap directions on the same contrastive inputs."""
    cohorts = {
        "discovery": [contrastive_inputs(tokenizer, sample, chat=chat) for sample in samples]
    }
    if not cohorts["discovery"]:
        raise ValueError("Provide an independent nonempty localization discovery set")
    if controls is not None:
        cohorts["control"] = [
            contrastive_inputs(tokenizer, sample, chat=chat) for sample in controls
        ]
        if not cohorts["control"]:
            raise ValueError("The supplied general-capability control cohort is empty")
    if donor_tokenizer is not None:
        for pairs, rows in zip(cohorts.values(), (samples, controls), strict=False):
            if pairs != [contrastive_inputs(donor_tokenizer, row, chat=chat) for row in rows]:
                raise ValueError("Reference and target native contrastive token sequences differ")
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
    starts = tuple(range(layer_count - 7)) if starts is None else tuple(starts)
    if (
        not starts
        or len(set(starts)) != len(starts)
        or any(not 0 <= i <= layer_count - 8 for i in starts)
    ):
        raise ValueError("Invalid localization window start")
    for start in starts:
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
