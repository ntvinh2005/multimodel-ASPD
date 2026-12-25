"""Screen the exact snapshot for a Finance value-to-output attention path."""

import argparse
import base64
import hashlib
import json
import math
import struct
import zlib
from pathlib import Path

import torch
import torch.distributed.checkpoint as dcp
from safetensors import safe_open

OWNERS = ("base", "finance")
PROJECTIONS = ("v", "q", "k", "o")
LAYER = 14


def hash_bytes(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def checked_checkpoint(run):
    milestone = read_json(run / "run/milestones/sparse-12208.json")
    snap = Path(milestone["snapshot"]["path"])
    manifest = read_json(snap / "manifest.json")
    if not (
        milestone["sparse_exposures"] == 100_007_936
        and manifest["world_size"] == 2
        and milestone["snapshot"]["manifest_sha256"]
        == read_json(snap / "COMPLETE")["manifest_sha256"]
        == hash_bytes((snap / "manifest.json").read_bytes())
    ):
        raise ValueError("Unverified checkpoint")
    for rank, digest in manifest["rank_dcp_metadata_sha256"].items():
        if hash_bytes((snap / rank / "dcp/.metadata").read_bytes()) != digest:
            raise ValueError("Unverified DCP metadata")
    return milestone, snap


def load_factors(snapshot, rank, projections):
    reader = dcp.FileSystemReader(snapshot / f"rank-{rank:05d}" / "dcp")
    metadata = reader.read_metadata().state_dict_metadata
    keys = {
        (p, part): f"model.factors.components.{OWNERS[rank]}__dot__L{LAYER}__dot__{p}.{part}"
        for p in projections
        for part in ("U", "V")
    }
    state = {
        k: torch.empty(metadata[k].size, dtype=metadata[k].properties.dtype) for k in keys.values()
    }
    dcp.load(state, storage_reader=reader, no_dist=True)
    if any(not x.isfinite().all() for x in state.values()):
        raise ValueError("Nonfinite checkpoint factor")
    return {part: state[key] for part, key in keys.items()}


def lora(path, projection):
    prefix = f"base_model.model.model.layers.{LAYER}.self_attn.{projection}_proj.lora_"
    with safe_open(path / "adapter_model.safetensors", framework="pt") as f:
        return tuple(f.get_tensor(prefix + k + ".weight").float() for k in ("A", "B"))


def norm2(x):
    return x.square().sum(-1)


def delta_dyad_norm(tu, tv, bu, bv):
    return (
        (norm2(tu) * norm2(tv) + norm2(bu) * norm2(bv) - 2 * (tu * bu).sum(-1) * (tv * bv).sum(-1))
        .clamp_min(0)
        .sqrt()
    )


def block_scan(fin, base, a, b, scale):
    tu, tv = fin
    bu, bv = base
    imag = ((tu @ b) * (tv @ a.T)).sum(-1) - ((bu @ b) * (bv @ a.T)).sum(-1)
    denom = delta_dyad_norm(tu, tv, bu, bv)
    delta_norm = ((b.T @ b) * (a @ a.T)).sum().sqrt() * scale
    inner = imag * scale
    cosine = inner / (delta_norm * denom).clamp_min(1e-12)
    return cosine, inner, denom, float(delta_norm)


def exact_delta(model_root, projection, update):
    name = f"model.layers.{LAYER}.self_attn.{projection}_proj.weight"
    base = model_root / "base"
    shard = read_json(base / "model.safetensors.index.json")["weight_map"][name]
    with safe_open(base / shard, framework="pt") as f:
        old = f.get_tensor(name)
    if old.dtype != torch.bfloat16:
        raise ValueError("Expected effective BF16 weight")
    return (old.float() + update).to(old.dtype).float() - old.float()


def counts(measurement, bank):
    data = measurement["evaluation"]["shared_gate_health_by_bank"][bank]["all"]
    raw = zlib.decompress(base64.b64decode(data["pooled_positive_firing_counts_u32le_zlib"]))
    return torch.tensor(struct.unpack("<8192I", raw))


@torch.no_grad()
def scan(run, model_root):
    checkpoint, snap = checked_checkpoint(run)
    native = read_json(run / "native-56630129.json")
    if native["merged_weights_sha256"] != read_json(run / "run/effective-weights.json")["models"]:
        raise ValueError("Native weight identity changed")
    layout = read_json(model_root / "base/config.json")
    groups = layout["num_key_value_heads"]
    heads = layout["num_attention_heads"]
    dim = layout["hidden_size"] // heads
    repeat = heads // groups
    pre = counts(checkpoint, "pre")
    mid = counts(checkpoint, "mid")
    cap = len(pre)
    if (groups, heads, dim, cap) != (8, 32, 128, 8192):
        raise ValueError("Unexpected registry dimensions")
    config = read_json(model_root / "finance/adapter_config.json")
    if config["rank_pattern"] or not config["use_rslora"]:
        raise ValueError("Invalid scaling")
    scale = config["lora_alpha"] / math.sqrt(config["r"])
    base = load_factors(snap, 0, ("v", "q", "k"))
    fin = load_factors(snap, 1, PROJECTIONS)
    all_scans = {}
    for projection in ("v", "q", "k"):
        a, b = lora(model_root / "finance", projection)
        owner_pair = [(f[projection, "U"], f[projection, "V"]) for f in (fin, base)]
        stride = dim * (repeat if projection == "q" else 1)
        all_scans[projection] = [
            block_scan(
                *[
                    (u[g * stride : (g + 1) * stride], v)
                    if u.ndim == 1
                    else (u[:, g * stride : (g + 1) * stride], v)
                    for u, v in owner_pair
                ],
                a,
                b[g * stride : (g + 1) * stride],
                scale,
            )
            for g in range(groups)
        ]
    # Primary endpoint was selected from stored per-matrix reconstruction cosines.
    # Use all feature IDs and matched held-out firing as an eligibility check only.
    allowed = pre >= 5
    joined = torch.cat([row[0].masked_fill(~allowed, -torch.inf) for row in all_scans["v"]])
    vals, idxs = joined.topk(24)
    a, b = lora(model_root / "finance", "v")
    ref_delta = exact_delta(model_root, "v", (b @ a) * scale)
    expected_norm = native["matrices"]["finance"]["matrices"]["L14.v"]["merged_delta_frobenius"]
    ratio = float(ref_delta.norm()) / expected_norm
    if not 0.995 <= ratio <= 1.005:
        raise ValueError("CPU rounding variant disagrees with archived native merge norm")
    candidates = []
    for v, k in zip(vals.tolist(), idxs.tolist(), strict=True):
        g, i = divmod(k, cap)
        s = slice(g * dim, (g + 1) * dim)
        d = ref_delta[s]
        tu, tv = fin["v", "U"][i, s], fin["v", "V"][i]
        bu, bv = base["v", "U"][i, s], base["v", "V"][i]
        component = torch.outer(tu, tv) - torch.outer(bu, bv)
        # A positive value indicates alignment of this operator difference to the
        # effective merged native delta for this KV head, under an isotropic inner product.
        actual = float(torch.sum(component * d) / (component.norm() * d.norm()))
        heads_for_group = list(range(g * repeat, (g + 1) * repeat))
        x = torch.zeros(heads * dim)
        for h in heads_for_group:
            x[h * dim : (h + 1) * dim] = tu
        x = x / x.norm()
        read = fin["o", "V"]
        derivative = (read @ x) / read.norm(dim=-1).clamp_min(1e-12)
        matches = derivative.abs().masked_fill(mid < 5, -torch.inf)
        mvals, mids = matches.topk(3)
        candidates.append(
            {
                "pre_id": i,
                "pre_partition": "Delta" if i >= 6144 else "Shared",
                "kv_head": g,
                "query_heads": heads_for_group,
                "heldout_firings": int(pre[i]),
                "unrounded_delta_cosine": v,
                "effective_delta_cosine": actual,
                "v_local_fraction_native_delta_inner_product": float(
                    torch.sum(component * d) / d.square().sum()
                ),
                "q_same_feature_delta_cosine": float(all_scans["q"][g][0][i]),
                "k_same_feature_delta_cosine": float(all_scans["k"][g][0][i]),
                "signed_v_overlap_rank_pool": int(((joined > v) & joined.isfinite()).sum()) + 1,
                "mid_o_candidates": [
                    {"mid_id": j, "absolute_read_cosine": z, "heldout_firings": int(mid[j])}
                    for z, j in zip(mvals.tolist(), mids.tolist(), strict=True)
                ],
            }
        )
    return {
        "status": "WEIGHT_SPACE_NOMINATION",
        "snapshot_sha256": checkpoint["snapshot"]["manifest_sha256"],
        "heldout_pool_sha256": checkpoint["evaluation"]["ordered_pool_sha256"],
        "selection": {
            "site": "L14.V",
            "rationale": "highest attended projection matched-input delta cosine in stored receipt",
            "positive_fire_eligibility": 5,
            "eligible_pre": int(allowed.sum()),
            "eligible_mid": int((mid >= 5).sum()),
            "nomination_metric": "V unrounded per-group delta operator cosine",
            "pool_anchors": 8192,
        },
        "bf16_cpu_native_delta_frobenius_over_archived": ratio,
        "candidates": candidates,
        "limitations": [
            "Active support was measured on held-out training-distribution anchors.",
            "O read compatibility assumes equal value routing across the four grouped query heads.",
            "No behavioral attribution, observed activation edge or causal intervention is implied.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    receipt = scan(args.run, args.models)
    with args.output.open("x") as stream:
        json.dump(receipt, stream, indent=2, allow_nan=False)
    for x in receipt["candidates"][:5]:
        print(x)


if __name__ == "__main__":
    main()
