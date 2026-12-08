"""OLMo 2 metadata, checkpoint compatibility, and physical ASPD target registry."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer, Olmo2Config, Olmo2ForCausalLM

from aspd.multimodel.v3.hooks import assert_frozen_backbone, freeze_backbone
from aspd.multimodel.v3.models import validate_loaded_model_modules
from aspd.multimodel.v3.registry import ModelFamilyLayout, validate_runtime_config


def normalize_config(raw: Mapping[str, Any]) -> Olmo2Config:
    """Translate the publisher's Transformers 5 RoPE serialization to 4.x unchanged."""

    data = dict(raw)
    if data.get("model_type") != "olmo2":
        raise ValueError("checkpoint must declare olmo2")
    rope = data.pop("rope_parameters", None)
    if rope is not None:
        if rope.keys() != {"rope_theta", "rope_type"} or rope["rope_type"] != "default":
            raise ValueError("only the published default OLMo 2 RoPE is qualified")
        if "rope_theta" in data and data["rope_theta"] != rope["rope_theta"]:
            raise ValueError("conflicting OLMo 2 RoPE values")
        data["rope_theta"] = rope["rope_theta"]
    if "rope_theta" not in data:
        raise ValueError("checkpoint lacks explicit RoPE theta")
    if "dtype" in data:
        if "torch_dtype" in data and data["torch_dtype"] != data["dtype"]:
            raise ValueError("conflicting OLMo 2 dtypes")
        data["torch_dtype"] = data.pop("dtype")
    return Olmo2Config.from_dict(data)


def olmo_layout(
    key: str, model_id: str, revision: str, config: Olmo2Config, layers: tuple[int, ...]
) -> ModelFamilyLayout:
    if (
        layers != tuple(sorted(set(layers)))
        or not layers
        or not all(0 <= layer < config.num_hidden_layers for layer in layers)
    ):
        raise ValueError("OLMo layout requires exact ordered, unique native layer positions")
    dim = config.hidden_size // config.num_attention_heads
    return ModelFamilyLayout(
        key=key,
        family="olmo2",
        model_id=model_id,
        revision=revision,
        tokenizer_id=model_id,
        tokenizer_revision=revision,
        layers=layers,
        layer_prefixes=("model.layers",),
        residual_pre_suffix="self_attn.q_proj",
        residual_mid_suffix="mlp.gate_proj",
        hidden_size=config.hidden_size,
        intermediate_size=config.intermediate_size,
        num_hidden_layers=config.num_hidden_layers,
        num_attention_heads=config.num_attention_heads,
        num_key_value_heads=config.num_key_value_heads,
        head_dim=dim,
        q_out=config.num_attention_heads * dim,
        kv_out=config.num_key_value_heads * dim,
        fused_qkv=False,
        fused_gate_up=False,
    )


def load_frozen_olmo(
    directory: Path,
    layout: ModelFamilyLayout,
    config: Olmo2Config,
    *,
    device: str,
    dtype: torch.dtype = torch.bfloat16,
) -> Olmo2ForCausalLM:
    validate_runtime_config(layout, config)
    model, loading = Olmo2ForCausalLM.from_pretrained(
        directory,
        config=config,
        local_files_only=True,
        attn_implementation="eager",
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        output_loading_info=True,
    )
    if any(
        loading.get(key)
        for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
    ):
        raise ValueError(f"OLMo checkpoint state differs from its complete architecture: {loading}")
    model.to(device)
    freeze_backbone(model)
    assert_frozen_backbone(model)
    validate_loaded_model_modules(model, layout)
    return model


def load_olmo_tokenizer(directory: Path):
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, use_fast=True)
    if not tokenizer.is_fast or tokenizer.chat_template is None:
        raise ValueError("OLMo must provide fast offsets and the source chat template")
    return tokenizer
