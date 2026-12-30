"""Bounded CPU tensor check of the guided corrections and native merge arithmetic."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path

from safetensors import safe_open
import torch

from correction import ASSETS, Direction, ROW_CHUNK, digest, original_blocks, read, update_receipt
from prepare import key


def verified_receipt(lock, prepared):
    receipt = read(prepared / "DIRECTIONS.json")
    if (receipt["protocol_sha256"] != digest(lock) or
            receipt["compact_bundle_sha256"] != digest(prepared / "directions.safetensors")):
        raise ValueError("Correction bundle differs from the locked receipt")
    return receipt


def load_direction(handle, arm, profile, site, stat):
    direction = Direction(*(handle.get_tensor(key(arm, profile, site, part)) for part in ("U", "V")))
    if (list(direction.shape) != stat["shape"]
            or direction.sha256() != stat["directions_sha256"][arm]):
        raise ValueError(f"Unverified static direction: {arm}, {profile}, {site}")
    return direction


def merge_cpu(base, adapter, site, scale):
    # PEFT rsLoRA uses an FP32 adapter product, casts to the BF16 base dtype,
    # then adds in that dtype. Matching a CPU norm to the GPU receipt is not byte parity.
    prefix = "base_model.model." + site + ".lora_"
    a = adapter.get_tensor(prefix + "A.weight").float()
    b = adapter.get_tensor(prefix + "B.weight").float()
    if a.shape != (32, base.shape[1]) or b.shape != (base.shape[0], 32):
        raise ValueError("Unexpected LoRA orientation")
    return base + (((b @ a) * scale).to(base.dtype))


def orientation_dot(base, native, direction, alpha):
    sums = torch.zeros(2, dtype=torch.float64)
    for i in range(0, len(base), ROW_CHUNK):
        do = base[i:i + ROW_CHUNK].float() - native[i:i + ROW_CHUNK].float()
        d = direction.block(i, min(i + ROW_CHUNK, len(base))) * alpha
        sums += torch.stack((do.double().square().sum(), (do.double() * d.double()).sum()))
    return math.sqrt(float(sums[0])), float(sums[1])


def audit(project, lock, prepared):
    packet = read(lock)
    receipt = verified_receipt(lock, prepared)
    asset_root = project / ASSETS
    root = project / ".codex_runtime/experiment-f-native-verification-main100m"
    archive = read(root / "native-verification.json")
    owners = ("finance", "medical", "sports")
    for owner in owners:
        spec = packet["models"][owner]
        if archive["merged_weights_sha256"][owner] != spec["effective_bf16_sha256"]:
            raise ValueError("Native BF16 provenance differs")
        for name in ("adapter_model.safetensors", "adapter_config.json"):
            if digest(asset_root / owner / name) != spec["metadata_sha256"][name]:
                raise ValueError(f"Adapter file differs: {owner}/{name}")
    base_spec = packet["models"]["base"]
    index = asset_root / "base/model.safetensors.index.json"
    if digest(index) != base_spec["metadata_sha256"][index.name]:
        raise ValueError("Base model index differs")
    mapping = read(index)["weight_map"]
    sites = sorted({site for scope in receipt["directions"].values() for site in scope})
    shards = {mapping[f"{site}.weight"] for site in sites}
    for name in sorted(shards):
        if digest(asset_root / "base" / name) != base_spec["shards"][name]["sha256"]:
            raise ValueError(f"Base shard differs: {name}")
    results, merge_checks = [], []
    with ExitStack() as stack:
        bundle = stack.enter_context(safe_open(prepared / "directions.safetensors", framework="pt"))
        adapters = {o: stack.enter_context(safe_open(asset_root / o / "adapter_model.safetensors",
                                                   framework="pt")) for o in owners}
        for site in sites:
            with safe_open(asset_root / "base" / mapping[f"{site}.weight"], framework="pt") as shard:
                base = shard.get_tensor(f"{site}.weight")
                if base.dtype != torch.bfloat16:
                    raise ValueError("Base snapshot does not contain native BF16 weights")
            _, _, layer, branch, projection = site.split(".")
            short = f"L{layer}." + ("mlp_" if branch == "mlp" else "") + projection.removesuffix("_proj")
            for owner in owners:
                native = merge_cpu(base, adapters[owner], site, 64 / math.sqrt(32))
                observed = {}
                for profile, scope in receipt["directions"].items():
                    if site not in scope:
                        continue
                    component_key = tuple(scope[site]["components"])
                    direction = load_direction(bundle, "guided", profile, site, scope[site])
                    if (component_key, packet["alphas"][0]) not in observed:
                        native_norm, dot = orientation_dot(base, native, direction, 1.0)
                        for alpha in packet["alphas"]:
                            stats = update_receipt(native, original_blocks(native, direction, alpha))
                            observed[component_key, alpha] = {**stats, "native_to_base_norm": native_norm,
                                "cosine_to_native_base": dot / (native_norm * scope[site]["frobenius"])}
                    for alpha in packet["alphas"]:
                        results.append({"owner": owner, "profile": profile, "site": site,
                                        "alpha": alpha, **observed[component_key, alpha]})
                archived = archive["matrices"][owner]["matrices"][short]["merged_delta_frobenius"]
                relative = abs(native_norm - archived) / archived
                if relative > .002:
                    raise ValueError(f"CPU merge norm differs from the archived GPU merge at {owner}/{site}")
                merge_checks.append({"owner": owner, "site": site, "cpu_norm": native_norm,
                                     "archived_gpu_norm": archived, "relative_difference": relative})
            print("CPU BF16 audited", site, "for Finance, Medical, Sports", flush=True)
    return {"scope": "CPU_RECONSTRUCTED_BF16_TENSOR_DIAGNOSTIC",
            "protocol_sha256": digest(lock), "compact_bundle_sha256": receipt["compact_bundle_sha256"],
            "native_receipt_sha256": digest(root / "native-verification.json"), "merge_checks": merge_checks,
            "guided": results}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("project", type=Path)
    p.add_argument("lock", type=Path)
    p.add_argument("prepared", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    torch.set_num_threads(2)
    result = audit(a.project, a.lock, a.prepared)
    with a.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
