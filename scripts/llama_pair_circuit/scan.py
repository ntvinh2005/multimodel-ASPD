"""Offline multi-layer candidate paths from the exact Base–Finance checkpoint."""

import argparse
import json
import math
import statistics
from pathlib import Path

import torch
import torch.distributed.checkpoint as dcp
from operator_scan import checked_checkpoint, counts, delta_dyad_norm, read_json
from safetensors import safe_open
from torch.nn import functional as F

MODEL_ORDER = ("base", "finance")
LAYER = 14
HEAD = 6
PRE = 7986
MID = 3035
HEAD_WIDTH = 128
GQA_REPEAT = 4


class Shards:
    def __init__(self, directory):
        self.readers = [
            dcp.FileSystemReader(directory / f"rank-{rank:05d}/dcp") for rank in range(2)
        ]
        self.meta = [r.read_metadata().state_dict_metadata for r in self.readers]

    def load(self, owner, keys):
        rank = MODEL_ORDER.index(owner)
        meta = self.meta[rank]
        values = {
            name: torch.empty(meta[name].size, dtype=meta[name].properties.dtype) for name in keys
        }
        dcp.load(values, storage_reader=self.readers[rank], no_dist=True)
        return list(values.values())

    def factors(self, owner, layer, module):
        root = f"model.factors.components.{owner}__dot__L{layer}__dot__{module}"
        return self.load(owner, [root + ".U", root + ".V"])

    def center(self, site, layer):
        return self.load("finance", [f"model.bus.{site}.center"])[0][layer - 12]


class NativeMatrices:
    def __init__(self, assets, receipt):
        self.base = assets / "base"
        self.adapter = assets / "finance/adapter_model.safetensors"
        self.index = read_json(self.base / "model.safetensors.index.json")["weight_map"]
        config = read_json(assets / "finance/adapter_config.json")
        if not config["use_rslora"] or config["rank_pattern"] or config["alpha_pattern"]:
            raise ValueError("The probe requires the trained rsLoRA settings")
        self.scale = config["lora_alpha"] / math.sqrt(config["r"])
        self.receipt = receipt

    def source(self, name):
        with safe_open(self.base / self.index[name], framework="pt") as data:
            return data.get_tensor(name)

    def lora(self, path):
        with safe_open(self.adapter, framework="pt") as data:
            return tuple(
                data.get_tensor(f"base_model.model.{path}.lora_{part}.weight").float()
                for part in ("A", "B")
            )

    def pair(self, layer, suffix, registered):
        path = f"model.layers.{layer}.{suffix}"
        weight = self.source(path + ".weight")
        a, b = self.lora(path)
        merged = (weight.float() + self.scale * (b @ a)).to(weight.dtype)
        diff_norm = float((merged.float() - weight.float()).norm())
        archived = self.receipt["matrices"]["finance"]["matrices"][f"L{layer}.{registered}"]
        if not math.isclose(diff_norm, archived["merged_delta_frobenius"], rel_tol=0.006):
            raise ValueError(f"Effective Delta norm mismatch at {path}")
        return weight, merged


def residual_norm_slope(h, direction, gain, epsilon):
    inv = (h.square().mean() + epsilon).rsqrt()
    return gain * (direction * inv - h * (direction * h).mean(-1, keepdim=True) * inv**3)


def swiglu_slope(weights, x, direction):
    gate, up, down = (w.float() for w in weights)
    a, b = F.linear(x, gate), F.linear(x, up)
    sigmoid = a.sigmoid()
    gate_slope = sigmoid * (1 + a * (1 - sigmoid))
    through_gate = F.linear(direction, gate) * (gate_slope * b)
    through_up = F.linear(direction, up) * F.silu(a)
    hidden = through_gate + through_up
    return hidden, F.linear(hidden, down), through_gate, through_up


def cosine_rows(vectors, probe):
    return (vectors @ probe) / (vectors.norm(dim=-1) * probe.norm()).clamp_min(1e-12)


def closest_controls(firings, index, eligible, count=32):
    return sorted(
        (j for j in eligible if j != index),
        key=lambda j: (abs(firings[j] - firings[index]), j),
    )[:count]


def reader_rank(vectors, direction, firings, signless=True):
    values = cosine_rows(vectors, direction)
    measure = values.abs() if signless else values
    eligible = (firings >= 5).nonzero().flatten().tolist()
    selected = sorted(eligible, key=lambda i: (-float(measure[i]), i))[:5]
    result = []
    for i in selected:
        # Historical partitions are kept for a closer observational comparison.
        comparable = [j for j in eligible if (i >= 6144) == (j >= 6144)]
        controls = closest_controls(firings.tolist(), i, comparable)
        result.append(
            {
                "id": i,
                "signed_cosine": float(values[i]),
                "heldout_firings": int(firings[i]),
                "matched_controls_count": len(controls),
                "matched_controls_median_abs_cosine": statistics.median(
                    values[controls].abs().tolist()
                ),
                "matched_controls_max_abs_cosine": float(values[controls].abs().max()),
            }
        )
    return result


def projection_summary(shards, matrix_reader, milestone):
    pre = counts(milestone, "pre")
    eligible = pre >= 5
    results = []
    for layer in range(12, 20):
        a, b = matrix_reader.lora(f"model.layers.{layer}.self_attn.v_proj")
        tu, tv = shards.factors("finance", layer, "v")
        bu, bv = shards.factors("base", layer, "v")
        # The two input contractions are shared across all eight head slices.
        t = tv @ a.T
        r = bv @ a.T
        candidates = []
        norm_a = a @ a.T
        for group in range(8):
            block = slice(group * HEAD_WIDTH, (group + 1) * HEAD_WIDTH)
            out = b[block]
            native_norm = ((out.T @ out) * norm_a).sum().sqrt()
            inner = ((tu[:, block] @ out) * t - (bu[:, block] @ out) * r).sum(-1)
            denominator = native_norm * delta_dyad_norm(tu[:, block], tv, bu[:, block], bv)
            score = inner / denominator.clamp_min(1e-12)
            vals, ids = score.masked_fill(~eligible, -torch.inf).topk(3)
            candidates.extend(
                {
                    "layer": layer,
                    "kv_head": group,
                    "pre": i,
                    "lora_cosine": val,
                    "heldout_firings": int(pre[i]),
                }
                for val, i in zip(vals.tolist(), ids.tolist(), strict=True)
            )
        evidence = milestone["evaluation"]["models"]["finance"]["delta_by_matrix"][f"L{layer}.v"]
        row = {
            "layer": layer,
            "matched_input_layer_delta_cosine": evidence["cosine_similarity"],
            "matched_input_layer_delta_nse": evidence["relative_squared_error"],
            "best": sorted(candidates, key=lambda row: -row["lora_cosine"])[:5],
        }
        results.append(row)
        print("V survey", layer, row["best"][0], flush=True)
    return results


def neighborhood(shards, matrices, milestone, epsilon):
    pre, mid = (counts(milestone, name) for name in ("pre", "mid"))
    vu, _ = shards.factors("finance", LAYER, "v")
    ou, ov = shards.factors("finance", LAYER, "o")
    qh = list(range(HEAD * GQA_REPEAT, (HEAD + 1) * GQA_REPEAT))
    chunk = vu[PRE, HEAD * HEAD_WIDTH : (HEAD + 1) * HEAD_WIDTH]
    # Keep all four native GQA destinations separated as the attention mixture is unobserved.
    incoming = torch.stack([ov[MID, h * HEAD_WIDTH : (h + 1) * HEAD_WIDTH] @ chunk for h in qh])
    equal = float(incoming.sum() / (GQA_REPEAT**0.5 * chunk.norm() * ov[MID].norm()))
    residual = ou[MID].float()
    root = f"model.layers.{LAYER}"
    center = shards.center("mid", LAYER).float()
    gain = matrices.source(root + ".post_attention_layernorm.weight").float()
    native_input = gain * center * (center.square().mean() + epsilon).rsqrt()
    norm_direction = residual_norm_slope(center, residual, gain, epsilon)
    pair = [
        matrices.pair(LAYER, f"mlp.{name}_proj", f"mlp_{name}") for name in ("gate", "up", "down")
    ]
    native = [
        swiglu_slope(weights, native_input, norm_direction) for weights in zip(*pair, strict=True)
    ]
    del pair
    firings = mid.tolist()
    controls = closest_controls(firings, MID, [i for i in range(6144) if firings[i] >= 5], 16)
    native_gate, native_up, native_down = (
        matrices.pair(LAYER, f"mlp.{k}_proj", f"mlp_{k}")[1] for k in ("gate", "up", "down")
    )
    control_write = ou[controls]
    normalized_controls = residual_norm_slope(center, control_write, gain, epsilon)
    _, controls_out, _, _ = swiglu_slope(
        (native_gate, native_up, native_down), native_input, normalized_controls
    )
    del native_gate, native_up, native_down
    base_hidden, base_y, _, _ = native[0]
    target_hidden, target_y, gate_hidden, up_hidden = native[1]
    down_U, down_V = shards.factors("finance", LAYER, "mlp_down")
    read_candidates = reader_rank(down_V, target_hidden, mid)
    top_down = read_candidates[0]["id"]
    m_comp = (down_V[top_down] @ target_hidden) * down_U[top_down]
    down_observed = {
        "base_output_norm": float(base_y.norm()),
        "finance_output_norm": float(target_y.norm()),
        "relative_finance_base_output_difference": float(
            (target_y - base_y).norm() / base_y.norm()
        ),
        "native_branch_output_cosine": float(F.cosine_similarity(base_y, target_y, dim=0)),
        "matched_write_controls_output_norm_median": float(controls_out.norm(dim=-1).median()),
        "matched_write_controls_output_norm_max": float(controls_out.norm(dim=-1).max()),
        "gate_hidden_tangent_norm": float(gate_hidden.norm()),
        "up_hidden_tangent_norm": float(up_hidden.norm()),
        "gate_up_tangent_cosine": float(F.cosine_similarity(gate_hidden, up_hidden, dim=0)),
        "down_read_candidates": read_candidates,
        "nominated_down_contribution_norm": float(m_comp.norm()),
        "nominated_down_contribution_native_output_cosine": float(
            F.cosine_similarity(m_comp, target_y, dim=0)
        ),
        "relative_hidden_branch_difference": float(
            (base_hidden - target_hidden).norm() / base_hidden.norm()
        ),
    }
    del down_U, down_V
    next_gain = matrices.source(f"model.layers.{LAYER + 1}.input_layernorm.weight").float()
    next_center = shards.center("pre", LAYER + 1).float()
    qu, qv = shards.factors("finance", LAYER + 1, "q")
    routes = {
        "full_native_mlp_branch_plus_residual": residual + target_y,
        "direct_o_residual_only": residual,
        "full_native_mlp_branch_only": target_y,
        "selected_down_component_only": m_comp,
    }
    q_entries = {}
    for name, vector in routes.items():
        direction = residual_norm_slope(next_center, vector, next_gain, epsilon)
        best = reader_rank(qv, direction, pre)
        for entry in best:
            i = entry["id"]
            entry["strongest_query_head"] = int(qu[i].reshape(32, 128).norm(dim=-1).argmax())
        q_entries[name] = best
    return {
        "attention": {
            "L14_V_PRE": PRE,
            "L14_V_KV": HEAD,
            "L14_O_MID": MID,
            "query_heads": qh,
            "signed_per_head_receiver_reads": incoming.tolist(),
            "equal_route_cosine": equal,
        },
        "l14_native_swiglu_local_directional_derivative": down_observed,
        "l15_q_read_candidates_after_pre_rmsnorm": q_entries,
        "matched_O_write_controls": controls,
    }


@torch.no_grad()
def run(args):
    milestone, checkpoint = checked_checkpoint(args.run)
    shards = Shards(checkpoint)
    native = read_json(args.run / "native-56630129.json")
    if (
        native["merged_weights_sha256"]
        != read_json(args.run / "run/effective-weights.json")["models"]
    ):
        raise ValueError("Native receipt differs from the trained model identity")
    matrices = NativeMatrices(args.assets, native)
    report = {
        "snapshot_manifest_sha256": milestone["snapshot"]["manifest_sha256"],
        "native_effective_sha256": native["merged_weights_sha256"],
        "pool_ordered_sha256": milestone["evaluation"]["ordered_pool_sha256"],
        "scope": "offline_weight_geometry_and_native_local_JVP_at_frozen_calibration_means",
        "limits": [
            "The attention path's context-specific attention weights were not measured.",
            "Jacobian probes are at calibration means on common matched input, not on EM examples.",
            "Selecting the largest scores and matching controls is a nomination screen, not inference.",
        ],
        "l12_to_l19_v_grouped": projection_summary(shards, matrices, milestone),
        "neighborhood": neighborhood(
            shards, matrices, milestone, read_json(args.assets / "base/config.json")["rms_norm_eps"]
        ),
    }
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("run", "assets", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
