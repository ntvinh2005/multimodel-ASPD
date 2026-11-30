"""Test the historical PRE:1529 source write at one native head receiver."""

from __future__ import annotations

import argparse
import resource
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
import torch.distributed.checkpoint as dcp

from aspd.multimodel.cli.evaluate_phase3n_temporal import reference
from aspd.multimodel.cli.evaluate_temporal_format import jsonl, seal, sealed
from aspd.multimodel.cli.prepare_aspd_v3_induction import _write_jsonl
from aspd.multimodel.cli.prepare_aspd_v3_negation import read_contract
from aspd.multimodel.cli.trace_temporal_month import capture
from aspd.multimodel.posthoc.artifacts import sha256_file, write_json
from aspd.multimodel.v3.deep_temporal import paired_bootstrap
from aspd.multimodel.v3.models import load_frozen_v3_model
from aspd.multimodel.v3.phase3n_native import _direction, changed_month, matched_cases
from aspd.multimodel.v3.phase3n_temporal import MONTHS
from aspd.multimodel.v3.phase31b_native import continuation_margins, random_norm
from aspd.multimodel.v3.temporal_receiver_paths import replay_receiver_layer

SITES = {"gemma": (0, 16, 4), "granite": (2, 22, None)}
FEATURE = 1529


def read_factor_matrices(checkpoint, owner, model, layer, matrix="v", indices=None):
    root = checkpoint / f"rank-{owner:05d}" / "dcp"
    prefix = f"model.matrix_bank.components.{model}__dot__L{layer:02d}__dot__{matrix}."
    keys = [prefix + label for label in ("U", "V")]
    metadata = dcp.FileSystemReader(root).read_metadata().state_dict_metadata
    state = {k: torch.empty(metadata[k].size, dtype=metadata[k].properties.dtype) for k in keys}
    dcp.load(state, checkpoint_id=root, no_dist=True)
    if indices is None:
        return tuple(state[k].cuda() for k in keys)
    return tuple({i: state[k][i].cuda() for i in indices} for k in keys)


def fixed_route_message(weights, coefficient, write):
    return weights[..., None] * coefficient * write


@torch.inference_mode()
def native_factors_at(unit, ids, layer, source):
    out = {}
    value = unit.text_backbone.layers[layer].self_attn.v_proj

    def read(_module, args):
        out["source"] = args[0][0, source].float()

    with ExitStack() as hooks:
        hooks.callback(value.register_forward_pre_hook(read).remove)
        states, logits = capture(unit, ids, "cuda")
    return states[layer], out["source"], logits


def summarise(rows):
    out = {"observations": len(rows), "active": sum(r["active"] for r in rows)}
    for selection in (True, False):
        active = [
            r for r in rows if r["source_selected"] is selection and r["active"] and r["resolved"]
        ]
        label = "selected" if selection else "unselected"
        out[label] = {"count": len(active)}
        for field in ("head_norm", "mlp_norm", "margin", "toward_clean", "learned_advantage"):
            if active:
                out[label][field] = paired_bootstrap([(r["family"], r[field]) for r in active])
    return out


@torch.inference_mode()
def measure(unit, model, tok, a, source_slot, profile, arrays, u, v, layer, head_fixed):
    native = a["native"][model]
    ids, qpos = native["ids"], native["receiver"]
    source = native["spans"][f"source.{source_slot}.value"]["indices"][-1]
    selected = source_slot == a["source_slot"]
    row = {
        "family": a["family"],
        "format": a["format"],
        "prompt": a["id"],
        "component": f"{model}.L{layer:02d}.v/{FEATURE}",
        "pool": profile["pool"],
        "anchor": profile["anchor"],
        "source": source,
        "query": qpos,
        "source_slot": source_slot,
        "source_selected": selected,
        "active": False,
        "resolved": False,
    }
    gate = profile["gates"]["pre"]
    if str(FEATURE) not in gate:
        return row
    observed, x, _ = native_factors_at(unit, ids, layer, source)
    width = observed.values.shape[-1]
    n_heads, n_groups = observed.weights.shape[0], observed.values.shape[0]
    head_weights = observed.weights[:, qpos, source].float()
    if head_fixed is None:
        # Discovery nomination only. Select the strongest actual receiver
        # exposure of this physical source contribution on the current input.
        geometry = u[FEATURE].reshape(n_groups, width).norm(dim=-1)
        head = int((head_weights * geometry.repeat_interleave(n_heads // n_groups)).argmax())
    else:
        head = head_fixed
    group = head // (n_heads // n_groups)
    sl = slice(group * width, (group + 1) * width)
    amp = v[FEATURE] @ x
    col = int(np.flatnonzero(arrays["components"] == row["component"])[0])
    cached = float(arrays["coefficients"][profile["array_row"], col])
    row.update(
        active=True,
        head=head,
        group=group,
        routing_weight=float(head_weights[head]),
        gate_score=gate[str(FEATURE)],
        coefficient=float(amp),
        joint_coefficient=cached,
        normalized_joint=float(arrays["normalized"][profile["array_row"], col]),
        relative_coefficient_drift=float(abs(amp - cached) / max(abs(cached), 1e-12)),
    )
    if row["relative_coefficient_drift"] > 0.12:
        row["reason"] = "native projection mismatch with joint coefficient"
        return row
    delta = fixed_route_message(head_weights[head], -amp, u[FEATURE, sl])
    clean = observed.head_output[qpos, head].float()
    contenders = [int(f) for f in gate if int(f) != FEATURE]
    ids_ctl = torch.tensor(contenders, device=x.device, dtype=torch.long)
    candidate_deltas = fixed_route_message(
        head_weights[head], -(v[ids_ctl] @ x)[..., None], u[ids_ctl, sl]
    )
    norms = candidate_deltas.norm(dim=-1)
    eligible = (norms >= 0.25 * delta.norm()) & (norms > 1e-8)
    if not eligible.any():
        row["reason"] = "no active same-matrix learned control"
        return row
    distance = (norms - delta.norm()).abs().masked_fill(~eligible, torch.inf)
    idx = int(distance.argmin())
    peer = candidate_deltas[idx] * (delta.norm() / norms[idx])
    rand = random_norm(delta, 209 + source_slot + layer)
    earlier_month = next(month for month in MONTHS if month not in a["options"])
    donor = changed_month(a, source_slot, model, tok, earlier_month)
    if donor is None:
        row["reason"] = "donor token positions changed"
        return row
    counterfactual = capture(unit, donor, "cuda")[0][layer]
    direction = (
        head_weights[head]
        * (counterfactual.values[group, source] - observed.values[group, source]).float()
    )
    zeros = torch.zeros_like(delta)
    replay = replay_receiver_layer(
        unit, ids, layer, head, qpos, [zeros, delta, peer, rand], device="cuda", use_deltas=True
    )
    receiver = replay["receiver_input_after"][:, head * width : (head + 1) * width]
    mlp = replay["mlp_write_before"]
    if not torch.equal(receiver[0], receiver[1]) or not torch.equal(mlp[0], mlp[1]):
        raise ValueError("rank-one release failed same-batch identity")
    floor = float((receiver[0] - clean).norm())
    actual = receiver[2] - receiver[0]
    own = a["native"][model]["answers"][a["options"].index(a["answer"])]
    foil = next(
        seq
        for label, seq in zip(a["options"], native["answers"], strict=True)
        if label != a["answer"]
    )
    score = continuation_margins(
        unit, ids, layer, head, qpos, [zeros, delta, peer, rand], own, foil
    )
    signed = _direction(actual, -direction)
    if signed is None or float(direction.norm()) <= 10 * floor:
        row["reason"] = "natural value direction not numerically resolved"
        return row
    control_signed = [
        _direction(receiver[k] - receiver[0], -direction)["signed_fraction"] for k in (3, 4)
    ]
    signed = signed["signed_fraction"]
    row.update(
        head_norm=float(actual.norm()),
        mlp_norm=float((mlp[2] - mlp[0]).norm()),
        head_floor=floor,
        head_relative_floor=floor / max(float(clean.norm()), 1e-12),
        learned=contenders[idx],
        learned_native_norm=float(norms[idx]),
        intended_norm=float(delta.norm()),
        margin=float(score[2] - score[0]),
        score_noop=float(score[1] - score[0]),
        toward_clean=signed,
        learned_advantage=signed - max(control_signed),
        learned_directional=control_signed[0],
        random_directional=control_signed[1],
        resolved=float(actual.norm()) > 10 * floor,
    )
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "prepared", "joint", "output"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    parser.add_argument("--model", choices=SITES, required=True)
    parser.add_argument("--families", type=int, default=12)
    args = parser.parse_args()
    started = time.monotonic()
    prep, prep_sha = sealed(args.prepared)
    joint, joint_sha = sealed(args.joint)
    registry, tokens, meta = reference(args.config)
    _, ref = read_contract(args.config)
    checkpoint = Path(ref["checkpoint"])
    if (
        prep["split"] != "gg_discovery"
        or joint["preparedSha256"] != prep_sha
        or joint["checkpointSha256"] != meta["checkpointSha256"]
        or sha256_file(checkpoint / "manifest.json") != meta["checkpointSha256"]
    ):
        raise ValueError("rank-one replay must use its input-identical joint discovery support")
    model = args.model
    owner, layer, head = SITES[model]
    rows = list(jsonl(args.prepared / "cohort.jsonl"))
    profiles = {
        (r["record"], role): r for r in jsonl(args.joint / "profiles.jsonl") for role in r["roles"]
    }
    matrices = {i: dict(np.load(args.joint / f"weights-{i}.npz")) for i in (552, 553)}
    unit = load_frozen_v3_model(registry[model], "cuda", local_files_only=True)
    unit.forward_model.config._attn_implementation = "eager"
    u, v = read_factor_matrices(checkpoint, owner, model, layer)
    result = []
    for _, _, _, a, b in matched_cases(rows, model, "n1", args.families):
        for recipient in (a, b):
            for slot in (0, 1):
                prof = profiles[(recipient["id"], f"source.{slot}.value")]
                result.append(
                    measure(
                        unit,
                        model,
                        tokens[model],
                        recipient,
                        slot,
                        prof,
                        matrices[prof["pool"]],
                        u,
                        v,
                        layer,
                        head,
                    )
                )
    args.output.mkdir(parents=True, exist_ok=False)
    _write_jsonl(args.output / "replays.jsonl", result)
    write_json(args.output / "summary.json", summarise(result))
    seal(
        args.output,
        {
            "split": "gg_discovery",
            "model": model,
            "preparedSha256": prep_sha,
            "jointSha256": joint_sha,
            "checkpointSha256": meta["checkpointSha256"],
            "checkpointOwner": owner,
            "layer": layer,
            "headFixed": head,
            "seconds": time.monotonic() - started,
            "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(),
        },
        ["replays.jsonl", "summary.json"],
    )


if __name__ == "__main__":
    main()
