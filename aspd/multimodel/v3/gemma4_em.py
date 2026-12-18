"""Gemma 4 text-only layouts and auditable rsLoRA execution for Experiment E."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from typing import Any

from aspd.multimodel.v3.registry import ModelFamilyLayout

BASE_ID = "google/gemma-4-E4B-it"
BASE_REVISION = "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c"
ADAPTER_ID = "habichuela314/sft_gemma4-e4b_insecure-code_s67_e3_20260413"
ADAPTER_REVISION = "d83b6945e1ce7586980c3887ef313e76c00143d4"
ADAPTER_SUBFOLDER = "checkpoint-1125"
MODEL_ORDER = ("reference", "target")
SELECTED_LAYERS = tuple(range(16, 24))
TEXT_PREFIX = "model.language_model.layers"
PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
ADAPTER_KEY = re.compile(r"^base_model\.model\.(.+)\.lora_([AB])\.weight$")
TEXT_MATRIX = re.compile(rf"^{re.escape(TEXT_PREFIX)}\.(\d+)\.(self_attn|mlp)\.([a-z_]+)$")


def kv_sources(text: dict[str, Any]) -> dict[int, int]:
    kinds = text["layer_types"]
    count = text["num_hidden_layers"]
    first_shared = count - text["num_kv_shared_layers"]
    if len(kinds) != count or not 0 < first_shared < count:
        raise ValueError("Invalid Gemma 4 attention layer inventory")
    producers = {kind: index for index, kind in enumerate(kinds[:first_shared])}
    return {index: producers[kind] for index, kind in enumerate(kinds) if index >= first_shared}


def text_layout(key: str, config: dict[str, Any], layers=SELECTED_LAYERS) -> ModelFamilyLayout:
    if key not in MODEL_ORDER:
        raise ValueError(f"Unsupported Experiment E owner: {key}")
    text = config["text_config"]
    if (
        text["model_type"] != "gemma4_text"
        or text.get("attention_k_eq_v")
        or text.get("enable_moe_block")
        or text.get("use_double_wide_mlp")
        or text.get("attention_bias")
    ):
        raise ValueError("Unsupported Gemma 4 text architecture")
    layers = tuple(layers)
    if not layers or layers != tuple(sorted(set(layers))) or any(
        not 0 <= layer < text["num_hidden_layers"] for layer in layers
    ):
        raise ValueError("Selected layers must be unique, increasing native layer indices")
    shared = kv_sources(text)
    dimensions = []
    for layer, kind in enumerate(text["layer_types"]):
        if kind not in ("full_attention", "sliding_attention"):
            raise ValueError(f"Unsupported attention mode: {kind}")
        head = text["global_head_dim"] if kind == "full_attention" else text["head_dim"]
        dimensions.append((
            text["num_attention_heads"] * head,
            None if layer in shared else text["num_key_value_heads"] * head,
        ))
    target = key == "target"
    return ModelFamilyLayout(
        key=key, family="gemma4", model_id=ADAPTER_ID if target else BASE_ID,
        revision=ADAPTER_REVISION if target else BASE_REVISION,
        tokenizer_id=ADAPTER_ID if target else BASE_ID,
        tokenizer_revision=ADAPTER_REVISION if target else BASE_REVISION,
        layers=layers, layer_prefixes=(TEXT_PREFIX,),
        residual_pre_suffix="input_layernorm", residual_mid_suffix="pre_feedforward_layernorm",
        hidden_size=text["hidden_size"], intermediate_size=text["intermediate_size"],
        num_hidden_layers=text["num_hidden_layers"], num_attention_heads=text["num_attention_heads"],
        num_key_value_heads=text["num_key_value_heads"], head_dim=text["head_dim"],
        q_out=text["num_attention_heads"] * text["head_dim"],
        kv_out=text["num_key_value_heads"] * text["head_dim"],
        fused_qkv=False, fused_gate_up=False, attention_dimensions=tuple(dimensions),
    )


def adapter_scale(config: dict[str, Any]) -> tuple[int, float]:
    """Accept only the algebra actually used by the pinned published adapter."""
    if (
        config.get("base_model_name_or_path") != BASE_ID
        or config.get("peft_type") != "LORA"
        or config.get("bias") != "none"
        or set(config["target_modules"]) != set(PROJECTIONS)
        or any(config.get(option) for option in (
            "rank_pattern", "alpha_pattern", "modules_to_save", "lora_bias",
            "fan_in_fan_out", "use_dora", "use_qalora", "lora_dropout",
            "alora_invocation_tokens", "target_parameters", "layer_replication",
            "trainable_token_indices", "megatron_config", "exclude_modules",
        ))
    ):
        raise ValueError("Adapter contains options outside the audited LoRA formulation")
    rank, alpha = config["r"], config["lora_alpha"]
    if not isinstance(rank, int) or rank <= 0 or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("Invalid adapter rank or scaling")
    return rank, alpha / (math.sqrt(rank) if config.get("use_rslora") else rank)


@dataclass(frozen=True)
class AdapterInventory:
    active: dict[str, dict[str, str]]
    dormant_kv: tuple[str, ...]
    outside_text: tuple[str, ...]


def map_adapter(config, adapter_config, base_shapes, adapter_shapes) -> AdapterInventory:
    """Classify serialized LoRA pairs by native text execution before loading weights."""
    rank, _ = adapter_scale(adapter_config)
    groups = defaultdict(dict)
    shared = kv_sources(config["text_config"])
    for name in sorted(adapter_shapes):
        match = ADAPTER_KEY.fullmatch(name)
        if match is None:
            raise ValueError(f"Unexpected adapter tensor: {name}")
        path, factor = match.groups()
        groups[path][factor] = name
    active, dormant, outside = {}, [], []
    for path, factors in groups.items():
        if factors.keys() != {"A", "B"} or path + ".weight" not in base_shapes:
            raise ValueError(f"Missing native weight or adapter factor at {path}")
        out_width, in_width = base_shapes[path + ".weight"]
        if tuple(adapter_shapes[factors["A"]]) != (rank, in_width) or tuple(
            adapter_shapes[factors["B"]]
        ) != (out_width, rank):
            raise ValueError(f"Incompatible adapter shapes at {path}")
        match = TEXT_MATRIX.fullmatch(path)
        if match is None:
            if path.startswith(TEXT_PREFIX + "."):
                raise ValueError(f"Unexpected adapter on an unregistered text module: {path}")
            outside.append(path)
        elif int(match.group(1)) in shared and match.group(3) in {"k_proj", "v_proj"}:
            dormant.append(path)
        else:
            active[path] = factors
    layout = text_layout("reference", config, range(config["text_config"]["num_hidden_layers"]))
    for target in layout.targets():
        path = target.physical_module_candidates[0]
        if path not in active or tuple(base_shapes[path + ".weight"]) != (target.d_out, target.d_in):
            raise ValueError(f"Native active projection inventory does not match at {path}")
    return AdapterInventory(active, tuple(dormant), tuple(outside))


def validate_live_layout(native, layout: ModelFamilyLayout, shared: dict[int, int]) -> None:
    for target in layout.targets():
        module = native.get_submodule(target.physical_module_candidates[0])
        if tuple(module.weight.shape) != (target.d_out, target.d_in) or module.bias is not None:
            raise ValueError(f"Live projection differs from the registered matrix at {target.key}")
    producers = set(shared.values())
    for layer in range(layout.num_hidden_layers):
        module = native.get_submodule(f"{TEXT_PREFIX}.{layer}.self_attn")
        kv_present = tuple(getattr(module, name, None) is not None for name in ("k_proj", "v_proj"))
        if (
            module.kv_shared_layer_index != shared.get(layer)
            or bool(module.store_full_length_kv) != (layer in producers)
            or kv_present != (layer not in shared,) * 2
        ):
            raise ValueError(f"Unexpected native KV execution at layer {layer}")


@contextmanager
def unmerged_text_lora(native, pairs, scale: float):
    """Replay the published PEFT forward with accumulation in FP32."""
    with ExitStack() as stack:
        for path, (a, b) in pairs.items():
            module = native.get_submodule(path)

            def add_update(_module, args, out, *, a=a, b=b):
                x = args[0].float()
                return (out.float() + ((x @ a.T) @ b.T) * scale).to(out.dtype)

            stack.callback(module.register_forward_hook(add_update).remove)
        yield


def merge_text_lora(native, pairs, scale: float, *, audit: bool = False) -> dict:
    """Merge complete rank-one operators, then round once to native storage precision."""
    import torch

    stats = {}
    with torch.no_grad(), torch.autocast(device_type=next(native.parameters()).device.type, enabled=False):
        for path, (a, b) in pairs.items():
            weight = native.get_submodule(path).weight
            raw_update = (b @ a) * scale
            clean = weight.float()
            merged = (clean + raw_update).to(weight.dtype)
            if not torch.isfinite(merged).all():
                raise ValueError(f"Non-finite LoRA merge at {path}")
            if audit:
                stored = merged.float() - clean
                qa = torch.linalg.qr(a.T, mode="r").R
                qb = torch.linalg.qr(b, mode="r").R
                singular = torch.linalg.svdvals((qb @ qa.T) * scale)
                energy = singular.square()
                mass = energy / energy.sum().clamp_min(torch.finfo(energy.dtype).tiny)
                stats[path] = {
                    "native_weight_frobenius": float(clean.norm()),
                    "adapter_delta_frobenius": float(raw_update.norm()),
                    "stored_delta_frobenius": float(stored.norm()),
                    "relative_merge_rounding_error": float((stored - raw_update).norm()
                                                            / raw_update.norm().clamp_min(1e-12)),
                    "adapter_effective_rank": float((-torch.xlogy(mass, mass).sum()).exp())
                    if bool(energy.sum() > 0) else 0.0,
                    "adapter_singular_values": singular.cpu().tolist(),
                }
            weight.copy_(merged)
    return stats
