"""Probe a three-component Gemma MLP motif on archived native activations."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from torch.nn import functional as F

from aspd.multimodel.cli.audit_gemma4_uab_checkpoint import (
    OWNERS,
    digest,
    read_factors,
    read_json,
    require,
    verify_checkpoint,
)

PROJECTIONS = ("gate", "up", "down")


def branch_interaction(x, native_gate, gate, up, down, *, example_terms=None):
    """Exact interaction of subtracting gate and up terms, through one down term.

    Factors are rank-one rows for matched component IDs. The result is a write
    in residual coordinates before native post-FF normalization.
    """
    gu, gv = gate
    uu, uv = up
    du, dv = down
    delta_gate = (x @ gv.T).T.unsqueeze(-1) * gu.unsqueeze(1)
    delta_up = (x @ uv.T).T.unsqueeze(-1) * uu.unsqueeze(1)
    gate_after_gelu = F.gelu(native_gate, approximate="tanh") - F.gelu(
        native_gate.unsqueeze(0) - delta_gate, approximate="tanh"
    )
    interaction = gate_after_gelu * delta_up
    read = (interaction * dv.unsqueeze(1)).sum(-1, keepdim=True)
    write = read * du.unsqueeze(1)
    if example_terms is not None:
        example_terms.update({
            "gate_delta_norm": delta_gate[0].norm(dim=-1).tolist(),
            "gate_after_gelu_norm": gate_after_gelu[0].norm(dim=-1).tolist(),
            "up_delta_norm": delta_up[0].norm(dim=-1).tolist(),
            "product_norm": interaction[0].norm(dim=-1).tolist(),
            "down_write_norm": write[0].norm(dim=-1).tolist(),
        })
    return write


def select_controls(norms, count):
    log_norms = norms.clamp_min(1e-15).log()
    errors = (log_norms[1:] - log_norms[0]).square().mean(dim=1).sqrt()
    order = errors.argsort(stable=True)[:count]
    return [0, *(order + 1).tolist()], errors[order].tolist()


def native_gate_weight(base, adapter, layer, owner, scale):
    name = f"model.language_model.layers.{layer}.mlp.gate_proj"
    w = base.get_tensor(name + ".weight")
    if owner == "reference":
        return w.float()
    stem = f"base_model.model.{name}"
    a = adapter.get_tensor(stem + ".lora_A.weight").float()
    b = adapter.get_tensor(stem + ".lora_B.weight").float()
    return (w.float() + (b @ a) * scale).to(w.dtype).float()


def compare(writes, direction, ids, errors):
    ref, target = writes
    norms_ref, norms_target = ref.norm(dim=-1), target.norm(dim=-1)
    dot_ref, dot_target = ref @ direction, target @ direction
    output = []
    for i, component in enumerate(ids):
        ref_norm, target_norm = norms_ref[i], norms_target[i]
        population = (ref_norm > 0) & (target_norm > 0)
        record = {
            "component": component,
            "control_log_norm_rmse": None if i == 0 else errors[i - 1],
            "matched_nonzero_anchors": int(population.sum()),
            "median_cross_owner_write_cosine": None,
            "same_proxy_sign_fraction": None,
            "mean_signed_projection": [float(dot_ref[i].mean()), float(dot_target[i].mean())],
            "mean_write_norm": [float(ref_norm.mean()), float(target_norm.mean())],
            "mean_absolute_projection": [float(dot_ref[i].abs().mean()), float(dot_target[i].abs().mean())],
        }
        if population.any():
            cosine = (ref[i][population] * target[i][population]).sum(-1) / (
                ref_norm[population] * target_norm[population]
            )
            record["median_cross_owner_write_cosine"] = float(cosine.quantile(0.5))
            record["same_proxy_sign_fraction"] = float((
                dot_ref[i][population].sign() == dot_target[i][population].sign()
            ).double().mean())
        output.append(record)
    return output


def probe_layer(args, readers, run, layer, direction, cache, checked, *, collect_examples=False):
    delta = set(run["runtime"]["delta_aspd"]["delta_indices"]["mid"]) - {args.component}
    pool = [args.component, *sorted(random.Random(55216).sample(sorted(delta), 256))]
    paired = {}
    norms = []
    for owner, reader in zip(OWNERS, readers, strict=True):
        paired[owner] = {}
        for projection in PROJECTIONS:
            u, v = read_factors(reader, owner, f"L{layer}.mlp_{projection}", checked)
            paired[owner][projection] = (u[pool], v[pool])
            del u, v
            us, vs = paired[owner][projection]
            norms.append(us.norm(dim=-1) * vs.norm(dim=-1))
    picked, errors = select_controls(torch.stack(norms, dim=-1), args.controls)
    ids = [pool[idx] for idx in picked]
    for matrix in paired.values():
        for projection, tensors in matrix.items():
            matrix[projection] = tuple(tensor[picked].double() for tensor in tensors)
    del us, vs, tensors
    slot = run["selected_layers"]["reference"].index(layer)
    with (
        safe_open(args.assets / "base/model.safetensors", framework="pt", device="cpu") as base,
        safe_open(args.assets / "adapter/adapter_model.safetensors", framework="pt", device="cpu") as adapter,
    ):
        scale_weight = base.get_tensor(
            f"model.language_model.layers.{layer}.pre_feedforward_layernorm.weight"
        ).float()
        config = read_json(args.assets / "base/config.json")["text_config"]
        require(config["hidden_activation"] == "gelu_pytorch_tanh", "Unexpected Gemma MLP activation")
        adapter_cfg = read_json(args.assets / "adapter/adapter_config.json")
        require(not adapter_cfg.get("rank_pattern") and not adapter_cfg.get("alpha_pattern"), "Unexpected LoRA pattern")
        scale = adapter_cfg["lora_alpha"] / (
            math.sqrt(adapter_cfg["r"]) if adapter_cfg["use_rslora"] else adapter_cfg["r"]
        )
        owner_x = {}
        for owner in OWNERS:
            mid = torch.cat([pool["mid"][slot].squeeze(0) for pool in cache[owner]])
            owner_x[owner] = mid * (mid.square().mean(-1, keepdim=True) + config["rms_norm_eps"]).pow(-0.5) * scale_weight
        matched = {}
        native = {}
        examples = {"common_reference_input": {}, "native_input": {}} if collect_examples else None
        for owner in OWNERS:
            weight = native_gate_weight(base, adapter, layer, owner, scale)
            factors = tuple(paired[owner][key] for key in PROJECTIONS)
            common = owner_x["reference"]
            own = owner_x[owner]
            common_terms = {} if collect_examples else None
            native_terms = {} if collect_examples else None
            matched[owner] = branch_interaction(
                common.double(), (common @ weight.T).double(), *factors, example_terms=common_terms
            )
            if owner == "reference":
                native[owner] = matched[owner]
                native_terms = common_terms
            else:
                native[owner] = branch_interaction(
                    own.double(), (own @ weight.T).double(), *factors, example_terms=native_terms
                )
            if examples is not None:
                assert common_terms is not None and native_terms is not None
                common_terms["signed_projection"] = (matched[owner][0] @ direction).tolist()
                native_terms["signed_projection"] = (native[owner][0] @ direction).tolist()
                examples["common_reference_input"][owner] = common_terms
                examples["native_input"][owner] = native_terms
    return {
        "layer": layer,
        "common_reference_input": compare([matched[k] for k in OWNERS], direction, ids, errors),
        "native_input": compare([native[k] for k in OWNERS], direction, ids, errors),
        **({"examples": examples} if examples is not None else {}),
    }


def metadata(args):
    bench = read_json(args.run_dir / "run_manifest.json")
    head_manifest = read_json(args.phase_a / "run-manifest.json")
    target = head_manifest["prepared_assets"]["code"]["manifest"]
    require(head_manifest["base"]["revision"] == bench["model_revisions"]["reference"], "Reference revision mismatch")
    require(target["revision"] == bench["model_revisions"]["target"], "Target revision mismatch")
    require(bench["model_order"] == list(OWNERS), "Unexpected owner inventory")
    probe = args.assets / "frozen-geometry-audit/run-2"
    population = read_json(probe / "population.json")
    require(population["scope"] == "frozen_cpu_aligned_anchor_subpools", "Unexpected capture population")
    anchors = [anchor for pool in population["pools"] for anchor in pool["anchor_ids"]]
    documents = {doc for pool in population["pools"] for doc in pool["documents"]}
    require(len(anchors) == len(set(anchors)) == 64 and len(documents) == 16, "Unexpected alignment scope")
    return bench, probe, population, anchors, documents


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--phase-a", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--component", type=int, default=5825)
    parser.add_argument("--controls", type=int, default=24)
    args = parser.parse_args()
    require(not args.output.exists(), "Refusing to replace an existing receipt")
    require(1 <= args.controls <= 32, "CPU probe supports one to 32 controls")
    torch.set_num_threads(1)
    run, probe, population, anchors, documents = metadata(args)
    _, checkpoint_sha, readers = verify_checkpoint(args.run_dir / "checkpoints/step-000012208")
    require(checkpoint_sha == "7321debec38075474ab043996b39aa51e477e4af26f3881128e595656b103aa5",
            "Unexpected checkpoint identity")
    require(args.component in run["runtime"]["delta_aspd"]["delta_indices"]["mid"],
            "Compare the nominated Delta component with other Delta components")
    paths = {owner: [probe / f"{owner}-{i}.pt" for i in range(len(population["pools"]))] for owner in OWNERS}
    cache = {owner: [torch.load(path, map_location="cpu", weights_only=True) for path in files]
             for owner, files in paths.items()}
    direction_path = args.phase_a / "em-directions.npz"
    with np.load(direction_path, allow_pickle=False) as directions:
        code = torch.as_tensor(directions["code"], dtype=torch.float64)
    checked: set[Path] = set()
    rows = []
    for layer in (16, 18):
        rows.append(probe_layer(args, readers, run, layer, F.normalize(code[layer], dim=0), cache, checked))
        print(f"L{layer} complete; verified {len(checked)} factor shards", flush=True)
    result = {
        "checkpoint_sha256": checkpoint_sha,
        "component": args.component,
        "role_order": list(OWNERS),
        "population_sha256": digest(probe / "population.json"),
        "cached_residual_sha256": {path.name: digest(path) for paths_for_owner in paths.values() for path in paths_for_owner},
        "phase_a_manifest_sha256": digest(args.phase_a / "run-manifest.json"),
        "contrast_direction_sha256": digest(direction_path),
        "anchors": len(anchors),
        "documents": len(documents),
        "verified_factor_shards": len(checked),
        "control_pool_seed": 55216,
        "control_pool_size": 256,
        "scope": "native natural anchor inputs; forced selection of rank-one terms; local MLP write before post-FF norm",
        "layers": rows,
    }
    with args.output.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
