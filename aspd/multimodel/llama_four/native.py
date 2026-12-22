"""Frozen Llama checkpoint ownership and adapter verification."""

import json
from dataclasses import replace
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

from aspd.multimodel.v3.hooks import logical_weight_bias
from aspd.multimodel.v3.llama_four import load_merged_owner, registry

from .settings import FOUR_OWNER_ORDER, digest

PROJECTIONS = {
    "q_proj": (4096, 4096),
    "k_proj": (1024, 4096),
    "v_proj": (1024, 4096),
    "o_proj": (4096, 4096),
    "gate_proj": (14336, 4096),
    "up_proj": (14336, 4096),
    "down_proj": (4096, 14336),
}


def source_layouts(settings):
    manifest = json.loads(Path(settings.source_manifest).read_text())["models"]
    if set(manifest) != set(FOUR_OWNER_ORDER):
        raise ValueError("The pinned source manifest must contain the exact Llama inventory")
    sources = {key: manifest[key] for key in settings.model_order}
    layouts = registry(sources, settings.layers, model_order=settings.model_order)
    if settings.synthetic:
        layouts = {
            key: replace(
                layout,
                hidden_size=8,
                intermediate_size=12,
                num_hidden_layers=8,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=4,
                q_out=8,
                kv_out=4,
            )
            for key, layout in layouts.items()
        }
    return sources, layouts


def snapshot_paths(sources, root, cache, *, download=False):
    from huggingface_hub import snapshot_download

    paths = {}
    for key, source in sources.items():
        expected = set(source["metadata_sha256"]) | set(source["shards"])
        paths[key] = (
            Path(root) / key
            if root
            else Path(
                snapshot_download(
                    repo_id=source["repo"],
                    revision=source["revision"],
                    cache_dir=cache,
                    allow_patterns=sorted(expected),
                    local_files_only=not download,
                )
            )
        )
    return paths


def verify_snapshot(source, path, *, verify_weights=True):
    for name, expected in source["metadata_sha256"].items():
        if (verify_weights or not name.endswith("safetensors")) and digest(path / name) != expected:
            raise ValueError(f"Unexpected snapshot file {name} for {source['repo']}")
    if not verify_weights:
        return
    for name, record in source["shards"].items():
        if (path / name).stat().st_size != record["bytes"] or digest(path / name) != record[
            "sha256"
        ]:
            raise ValueError(f"Unexpected backbone shard {name}")


def verify_adapter(path):
    config = json.loads((path / "adapter_config.json").read_text())
    expected = {
        "base_model_name_or_path": "unsloth/Llama-3.1-8B-Instruct",
        "r": 32,
        "lora_alpha": 64,
        "use_rslora": True,
        "peft_type": "LORA",
        "bias": "none",
    }
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError("Unexpected rank, scaling or adapter variant")
    if set(config["target_modules"]) != set(PROJECTIONS) or any(
        config.get(key)
        for key in (
            "rank_pattern",
            "alpha_pattern",
            "modules_to_save",
            "fan_in_fan_out",
            "use_dora",
            "layers_to_transform",
        )
    ):
        raise ValueError("Unexpected adapter placement")
    expected_shapes = {}
    for layer in range(32):
        for module, (out, inp) in PROJECTIONS.items():
            branch = "self_attn" if module in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp"
            prefix = f"base_model.model.model.layers.{layer}.{branch}.{module}"
            expected_shapes[f"{prefix}.lora_A.weight"] = (32, inp)
            expected_shapes[f"{prefix}.lora_B.weight"] = (out, 32)
    with safe_open(path / "adapter_model.safetensors", framework="pt", device="cpu") as handle:
        if set(handle.keys()) != set(expected_shapes) or any(
            tuple(handle.get_slice(key).get_shape()) != shape
            for key, shape in expected_shapes.items()
        ):
            raise ValueError("Adapter tensor inventory or orientation differs")
    return {"rank": 32, "alpha": 64, "scale": 64 / 32**0.5, "tensors": len(expected_shapes)}


def tokenizers(paths):
    loaded = {
        key: AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=True)
        for key, path in paths.items()
    }
    reference = loaded["base"]
    for key, tokenizer in loaded.items():
        if (
            not tokenizer.is_fast
            or tokenizer.get_vocab() != reference.get_vocab()
            or tokenizer.eos_token_id != reference.eos_token_id
            or tokenizer.bos_token_id != reference.bos_token_id
        ):
            raise ValueError(f"Incompatible tokenizer inventory or special tokens on {key}")
        for messages in (
            [{"role": "user", "content": "A simple test."}],
            [
                {"role": "user", "content": "Bonjour André.  Test?"},
                {"role": "assistant", "content": "Oui."},
                {"role": "user", "content": "Merci."},
            ],
        ):
            options = {"tokenize": True, "add_generation_prompt": True, "return_dict": False}
            if tokenizer.apply_chat_template(messages, **options) != reference.apply_chat_template(
                messages, **options
            ):
                raise ValueError(f"Chat prompt tokens mismatch on {key}")
    return loaded


def validate_native(native, layout):
    config = native.config
    attributes = (
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
    )
    if config.model_type != "llama" or any(
        getattr(config, key) != getattr(layout, key) for key in attributes
    ):
        raise ValueError("Frozen Llama configuration differs from the physical registry")
    if any(parameter.requires_grad for parameter in native.parameters()) or native.training:
        raise ValueError("Native source must be frozen and in evaluation mode")
    for target in layout.targets():
        weight, bias, _ = logical_weight_bias(native, target)
        if tuple(weight.shape) != (target.d_out, target.d_in) or bias is not None:
            raise ValueError(f"Unexpected physical shape or bias for {target.key}")


def load_native(settings, layout, paths, device, *, before_merge=None, keep_reference=True):
    if settings.synthetic:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(713)
            native = LlamaForCausalLM(
                LlamaConfig(
                    vocab_size=41,
                    hidden_size=8,
                    intermediate_size=12,
                    num_hidden_layers=8,
                    num_attention_heads=2,
                    num_key_value_heads=1,
                    head_dim=4,
                    max_position_embeddings=128,
                    pad_token_id=0,
                )
            ).to(device)
        ref = {}
        rank = settings.model_order.index(layout.key)
        if rank:
            with torch.no_grad():
                for target in layout.targets():
                    weight, _, _ = logical_weight_bias(native, target)
                    ref[target.key.split(".", 1)[1]] = weight.detach().clone()
                    weight.add_(torch.sin(weight * (17 + rank)) * (0.005 * rank))
        native.eval().requires_grad_(False)
    else:
        native, ref = load_merged_owner(
            paths["base"],
            paths[layout.key],
            layout,
            device,
            before_merge=before_merge,
            keep_reference=keep_reference,
        )
    validate_native(native, layout)
    return native, ref
