"""Audit selected Experiment C factor rows without model or optimizer loading."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.distributed.checkpoint import FileSystemReader

from aspd.multimodel.cli.audit_interval_archive import CHECKPOINT
from aspd.multimodel.cli.measure_endpoint_binding import LOCAL
from aspd.multimodel.posthoc.artifacts import sha256_file, write_json
from aspd.multimodel.v3.reconstruction import _safe_key

FEATURE = 4089
K = 8192
CONTROL_COUNT = 256
SEED = 610364091


def rows(root, metadata, name, indices):
    parts = [(key, extent) for key, extent in metadata.storage_data.items() if key.fqn == name]
    if len(parts) != 1:
        raise ValueError(f"Expected one contiguous saved factor tensor for {name}")
    _, extent = parts[0]
    path = root / extent.relative_path
    if extent.offset != 0 or extent.length != path.stat().st_size:
        raise ValueError(f"The saved tensor is not one whole independently readable file: {name}")
    tensor = torch.load(path, mmap=True, map_location="cpu", weights_only=True)
    if not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != tuple(
        metadata.state_dict_metadata[name].size
    ):
        raise ValueError(f"Checkpoint tensor and saved metadata disagree: {name}")
    if tensor.shape[0] != K:
        raise ValueError("Unexpected ASPD feature count")
    return tensor[indices].double(), {"tensor": name, "storage": extent.relative_path}


def cosine(x, y):
    return torch.nn.functional.cosine_similarity(x, y, dim=-1)


def measure(checkpoint):
    marker = json.loads((checkpoint / "COMPLETE").read_text())
    if (
        marker["manifest_sha256"] != CHECKPOINT
        or sha256_file(checkpoint / "manifest.json") != CHECKPOINT
    ):
        raise ValueError("Checkpoint proof did not match frozen step 61036")
    rng = torch.Generator().manual_seed(SEED)
    draw = torch.randperm(K, generator=rng)
    control = draw[draw != FEATURE][: 2 * CONTROL_COUNT]
    indices = torch.cat((torch.tensor([FEATURE]), control))
    results = {}
    for rank, (model, layer) in enumerate(LOCAL.items()):
        rank_root = checkpoint / f"rank-{rank:05d}"
        sidecar = json.loads((rank_root / "sidecar.json").read_text())
        if sidecar["model_key"] != model or sidecar["step"] != 61036 or sidecar["rank"] != rank:
            raise ValueError("Checkpoint rank ownership or step mismatch")
        root = rank_root / "dcp"
        metadata = FileSystemReader(root).read_metadata()
        terms, locations = {}, {}
        for branch, factor in (
            ("gate", "V"),
            ("up", "V"),
            ("gate", "U"),
            ("up", "U"),
            ("down", "V"),
        ):
            key = f"{branch}_{factor}"
            name = f"model.matrix_bank.components.{_safe_key(f'{model}.L{layer:02d}.mlp_{branch}')}.{factor}"
            terms[key], locations[key] = rows(root, metadata, name, indices)
        pairs = (("gate_V", "up_V"), ("gate_U", "up_U"), ("gate_U", "down_V"), ("up_U", "down_V"))
        comparisons = {}
        for left, right in pairs:
            x, y = terms[left], terms[right]
            target = float(cosine(x[:1], y[:1])[0])
            same_id = cosine(x[1 : CONTROL_COUNT + 1], y[1 : CONTROL_COUNT + 1]).abs()
            different = cosine(x[1 : CONTROL_COUNT + 1], y[CONTROL_COUNT + 1 :]).abs()
            comparisons[f"{left}/{right}"] = {
                "signed_cosine": target,
                "absolute_cosine": abs(target),
                "same_mid_id_controls_abs_cos": same_id.tolist(),
                "distinct_mid_id_controls_abs_cos": different.tolist(),
                "same_id_abs_cos_percentile": float((same_id < abs(target)).double().mean()),
                "distinct_id_abs_cos_percentile": float((different < abs(target)).double().mean()),
            }
        results[model] = {
            "layer": layer,
            "rank": rank,
            "gate_bank": "mid",
            "sidecar_sha256": sha256_file(rank_root / "sidecar.json"),
            "dcp_metadata_sha256": sha256_file(root / ".metadata"),
            "locations": locations,
            "cosine": comparisons,
            "target_factor_norms": {key: float(value[0].norm()) for key, value in terms.items()},
        }
    return {
        "checkpoint_manifest_sha256": CHECKPOINT,
        "feature": FEATURE,
        "seed": SEED,
        "control_ids": control.tolist(),
        "models": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    write_json(args.output, measure(args.checkpoint))


if __name__ == "__main__":
    main()
