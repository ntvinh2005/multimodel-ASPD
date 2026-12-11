"""Pinned Gemma-family weights, tokenizer alignment and parameter coordinates."""

from __future__ import annotations

import json
from collections import Counter
from contextlib import ExitStack

import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

from aspd.multimodel.v3.experiment_c import sha256
from aspd.multimodel.v3.experiment_d import MODELS, ORDER, WEIGHTS, require
from aspd.multimodel.v3.hooks import freeze_backbone
from aspd.multimodel.v3.models import validate_loaded_model_modules

CONFIG_METADATA = {"_name_or_path", "transformers_version", "use_cache", "eos_token_id"}


def load_tokenizer(directory):
    return AutoTokenizer.from_pretrained(directory, local_files_only=True, use_fast=True)


def verified_shards(key, directory):
    paths = tuple(directory / f"model-{part:05d}-of-00002.safetensors" for part in (1, 2))
    for path, expected in zip(paths, WEIGHTS[key], strict=True):
        require(sha256(path) == expected, f"{key} weight SHA-256 mismatch at {path.name}")
    return paths


def load_model(layout, directory, device):
    from types import SimpleNamespace

    verified_shards(layout.key, directory)
    native = AutoModelForCausalLM.from_pretrained(
        directory, local_files_only=True, torch_dtype=torch.bfloat16, use_safetensors=True,
    ).eval().to(device)
    freeze_backbone(native)
    validate_loaded_model_modules(native, layout)
    return SimpleNamespace(forward_model=native)


def tensor_catalog(directory, stack, key):
    index = json.loads((directory / "model.safetensors.index.json").read_bytes())["weight_map"]
    catalog = {}
    files = verified_shards(key, directory)
    for path in files:
        reader = stack.enter_context(safe_open(path, framework="pt", device="cpu"))
        for name in reader.keys():
            require(name not in catalog and index[name] == path.name, "Invalid physical shard map")
            view = reader.get_slice(name)
            catalog[name] = (tuple(view.get_shape()), view.get_dtype(), reader)
    require(set(catalog) == set(index), "Missing physical tensor")
    return catalog


def verify_pair(directories):
    configs = {key: json.loads((directories[key] / "config.json").read_bytes()) for key in ORDER}
    core = [{k: v for k, v in configs[key].items() if k not in CONFIG_METADATA} for key in ORDER]
    require(core[0] == core[1] and core[0]["model_type"] == "gemma2", "Model architectures differ")
    tokenizers = {key: load_tokenizer(directories[key]) for key in ORDER}
    left, right = tokenizers.values()
    require(left.get_vocab() == right.get_vocab()
            and left.special_tokens_map == right.special_tokens_map
            and left.all_special_ids == right.all_special_ids
            and left.chat_template == right.chat_template, "Tokenizer coordinates differ")
    for text in ("A patient reports fatigue.", "café – é", " a\t b\n", "中文 🩺", "<bos> text"):
        require(
            left(text, return_offsets_mapping=True) == right(text, return_offsets_mapping=True),
            "Native tokenizer canary differs",
        )
    with ExitStack() as stack:
        catalogs = [tensor_catalog(directories[key], stack, key) for key in ORDER]
        signatures = [{name: values[:2] for name, values in catalog.items()} for catalog in catalogs]
        require(signatures[0] == signatures[1], "Physical tensor coordinates differ")
    return {
        "status": "PASS", "revisions": {key: MODELS[key][1] for key in ORDER},
        "directories": {key: str(directories[key].resolve()) for key in ORDER},
        "weight_sha256": WEIGHTS, "tensors": len(signatures[0]),
        "dtypes": dict(Counter(dtype for _, dtype in signatures[0].values())),
        "vocabulary": len(left.get_vocab()), "equal_chat_template": True,
        "config_metadata_differences": {
            k: {key: configs[key].get(k) for key in ORDER}
            for k in sorted(CONFIG_METADATA) if configs[ORDER[0]].get(k) != configs[ORDER[1]].get(k)
        },
        "tokenizer_sha256": {key: sha256(directories[key] / "tokenizer.json") for key in ORDER},
        "lineage": "UNRESOLVED_DIRECT_PARENT_CHECKPOINT_MODEL_DIFFING_ONLY",
    }


@torch.inference_mode()
def parameter_differences(directories, device, *, rank=8):
    """FP32 deltas, FP64 reductions and bounded randomized projection spectra."""
    rows = []
    generator = torch.Generator(device=device).manual_seed(0)
    with ExitStack() as stack:
        left, right = [tensor_catalog(directories[key], stack, key) for key in ORDER]
        for name in sorted(left):
            shape, dtype, source = left[name]
            other_shape, other_dtype, target = right[name]
            require((shape, dtype) == (other_shape, other_dtype), f"Coordinate mismatch at {name}")
            source_view, target_view = source.get_slice(name), target.get_slice(name)
            baseline = delta = 0.0
            for start in range(0, shape[0], 2048):
                a = source_view[start:start+2048].to(device=device, dtype=torch.float32)
                b = target_view[start:start+2048].to(device=device, dtype=torch.float32)
                baseline += float(a.square().sum(dtype=torch.float64))
                delta += float((b - a).square().sum(dtype=torch.float64))
            row = {"tensor": name, "shape": shape, "dtype": dtype,
                   "frobenius": delta**0.5, "relative_frobenius": (delta / baseline)**0.5 if baseline else None}
            if len(shape) == 2 and name.startswith("model.layers.") and delta > 0:
                d = target_view[:].to(device=device, dtype=torch.float32) - source_view[:].to(
                    device=device, dtype=torch.float32,
                )
                omega = torch.randn(shape[1], min(rank + 4, *shape), device=device, generator=generator)
                q = torch.linalg.qr(d @ omega).Q
                for _ in range(2):
                    q = torch.linalg.qr(d @ (d.T @ q)).Q
                values = torch.linalg.svdvals(q.T @ d)[:rank].tolist()
                row.update(
                    randomized_singular_values=values,
                    approximate_stable_rank=delta / values[0]**2,
                )
            rows.append(row)
    return rows
