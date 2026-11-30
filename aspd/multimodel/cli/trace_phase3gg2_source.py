"""Recheck A at the same source and continuation anchors as the new O edge."""

import argparse
import json
import time
from contextlib import ExitStack
from pathlib import Path

import torch

from aspd.multimodel.cli.evaluate_aspd_v3_induction import _load_references
from aspd.multimodel.cli.evaluate_phase3n_temporal import reference
from aspd.multimodel.cli.evaluate_temporal_format import jsonl, seal, sealed
from aspd.multimodel.cli.measure_phase3gg2 import MODELS, features, matched_factor
from aspd.multimodel.cli.measure_phase3gg_value import read_factor_matrices
from aspd.multimodel.cli.prepare_aspd_v3_induction import _write_jsonl
from aspd.multimodel.cli.prepare_aspd_v3_negation import read_contract
from aspd.multimodel.posthoc.artifacts import write_json
from aspd.multimodel.posthoc.ids import MatrixId
from aspd.multimodel.v3 import phase3gg2 as g
from aspd.multimodel.v3.deep_temporal import paired_bootstrap
from aspd.multimodel.v3.models import load_frozen_v3_model
from aspd.multimodel.v3.phase3n_native import MONTHS, changed_month, matched_cases
from aspd.multimodel.v3.phase31b_native import random_norm


@torch.inference_mode()
def trace(unit, cases, model, profile, targets, ckpt, importance, tokenizer):
    owner, _, _, layer = MODELS[model]
    parent = {"gemma": 15, "granite": 20}[model]
    out = unit.text_backbone.layers[parent].mlp.down_proj
    attn = unit.text_backbone.layers[layer].self_attn
    u, v = read_factor_matrices(ckpt, owner, model, parent, "mlp_down")
    vu, vv = read_factor_matrices(ckpt, owner, model, layer, "v", [1529])
    ou, ov = read_factor_matrices(ckpt, owner, model, layer, "o", targets)
    sv = float(importance[MatrixId(model, layer, "v")].sigma)
    so = float(importance[MatrixId(model, layer, "o")].sigma)
    results = []
    for family, fmt, _, a, b in cases:
        for row in (a, b):
            n = row["native"][model]
            query = n["receiver"]
            dst = profile[row["id"], "receiver"]
            active_o = [f for f in targets if f in features(dst, "mid")]
            for slot in (0, 1):
                key = f"source.{slot}.value"
                src = profile[row["id"], key]
                pos = n["spans"][key]["indices"][-1]
                eligible = 7417 in features(src, "mid") and 1529 in features(src, "pre")
                data = {
                    "family": family,
                    "format": fmt,
                    "record": row["id"],
                    "source_anchor": src["anchor"],
                    "receiver_anchor": dst["anchor"],
                    "source": pos,
                    "query": query,
                    "down_layer": parent,
                    "value_layer": layer,
                    "selected": slot == row["source_slot"],
                    "coactive": eligible,
                    "o_support": active_o,
                }
                if not eligible or not active_o:
                    results.append(data)
                    continue
                state = {}
                control_ids = features(src, "mid")

                def edit(_module, args, y, *, pos=pos, control_ids=control_ids, state=state):
                    x = args[0][0, pos].float()
                    writes = -(v @ x)[:, None] * u
                    delta = writes[7417]
                    control = matched_factor(writes, control_ids, delta, 7417)
                    random = random_norm(delta, 17117)
                    state["peer"] = control[0] if control else None
                    values = [delta, control[1] if control else torch.zeros_like(delta), random]
                    z = y.clone()
                    for i, w in enumerate(values, 2):
                        z[i, pos] = (y[i, pos].float() + w).to(y.dtype)
                    state["realized_down_norm"] = float(
                        (z[2, pos].float() - y[2, pos].float()).norm()
                    )
                    return z

                batch = [n["ids"]] * 5
                clean = g.local(unit, batch, layer)
                with ExitStack() as stack:
                    g.hook(stack, out, edit)
                    edited = g.local(unit, batch, layer)
                if not torch.equal(clean["v_in"][0], edited["v_in"][0]) or not torch.equal(
                    edited["v_in"][0], edited["v_in"][1]
                ):
                    raise ValueError("clean source replay differs")
                baseline4 = g.local(unit, [n["ids"]] * 4, layer)
                src_inputs = edited["v_in"][:, pos].float()
                v_change = (src_inputs - src_inputs[0]) @ vv[1529]
                floor_v = float(
                    abs(vv[1529] @ (baseline4["v_in"][0, pos].float() - src_inputs[0]))
                    * vu[1529].norm()
                    / sv
                )
                ph = clean["probability"][0, :, query, pos].float()
                heads = len(ph)
                vgeometry = vu[1529].reshape(-1, attn.head_dim)
                updates = torch.stack(
                    [g.weighted_values(ph, e * vgeometry, heads) for e in v_change]
                )
                # Keep all nonselected V writes and all routing clean at the O receiver.
                # The sixth lane restores this V atom exclusively.
                routed = g.local(
                    unit,
                    [n["ids"]] * 6,
                    layer,
                    input_edits=torch.cat((updates, torch.zeros_like(updates[:1]))),
                    query=query,
                )
                if not torch.equal(routed["o_in"][0], routed["o_in"][1]) or not torch.equal(
                    routed["o_in"][0], routed["o_in"][5]
                ):
                    raise ValueError("selective V message restoration differs from clean input")
                diff_o = routed["o_in"][:, query].float() - routed["o_in"][0, query].float()
                replacement = next(m for m in MONTHS if m not in row["options"])
                donor_ids = changed_month(row, slot, model, tokenizer, replacement)
                donor_direction = None
                if donor_ids is not None:
                    stimulus = g.local(unit, [n["ids"], donor_ids, n["ids"], donor_ids], layer)
                    value = (stimulus["v"][1, pos].float() - stimulus["v"][0, pos].float()).view(
                        -1, attn.head_dim
                    )
                    donor_direction = g.weighted_values(ph, value, heads)
                data.update(state)
                data.update(
                    value_signed=float(v_change[2] * vu[1529].norm() / sv),
                    value_learned=float(v_change[3] * vu[1529].norm() / sv),
                    value_norm=float(v_change[4] * vu[1529].norm() / sv),
                    value_floor=floor_v,
                    o=[
                        {
                            "feature": f,
                            "native": float((ov[f] @ diff_o[2]) * ou[f].norm() / so),
                            "learned": float((ov[f] @ diff_o[3]) * ou[f].norm() / so),
                            "norm": float((ov[f] @ diff_o[4]) * ou[f].norm() / so),
                            "restore": float((ov[f] @ diff_o[5]) * ou[f].norm() / so),
                            "native_rounding": float(
                                abs(ov[f] @ (diff_o[2] - updates[2])) * ou[f].norm() / so
                            ),
                            "shape_floor": float(
                                abs(
                                    ov[f]
                                    @ (
                                        routed["o_in"][0, query].float()
                                        - clean["o_in"][0, query].float()
                                    )
                                )
                                * ou[f].norm()
                                / so
                            ),
                            "clean_coefficient": float(ov[f] @ routed["o_in"][0, query].float()),
                            "write_norm": float(ou[f].norm()),
                            "changed_month_axis": float(ov[f] @ donor_direction)
                            if donor_direction is not None
                            else None,
                        }
                        for f in active_o
                    ],
                )
                results.append(data)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("config", "prepared", "joint", "content", "output"):
        p.add_argument(f"--{k}", type=Path, required=True)
    p.add_argument("--model", choices=MODELS, required=True)
    args = p.parse_args()
    prep, psha = sealed(args.prepared)
    joint, jsha = sealed(args.joint)
    run, rsha = sealed(args.content)
    model = args.model
    if (
        prep["split"] != "gg_discovery"
        or joint["preparedSha256"] != psha
        or run["jointSha256"] != jsha
        or run["model"] != model
        or run["mode"] != "v"
    ):
        raise ValueError("same-anchor tracing requires the original measured discovery inputs")
    t = time.monotonic()
    registry, tokens, _ = reference(args.config)
    _, ref = read_contract(args.config)
    importance, _ = _load_references(Path(ref["components"]["reference_posthoc_root"]))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    unit = load_frozen_v3_model(registry[model], "cuda", local_files_only=True)
    unit.forward_model.config._attn_implementation = "eager"
    profiles = {
        (r["record"], k): r for r in jsonl(args.joint / "profiles.jsonl") for k in r["roles"]
    }
    cases = list(matched_cases(list(jsonl(args.prepared / "cohort.jsonl")), model, "n1", None))
    targets = json.loads((args.content / "summary.json").read_text())["o_candidates"]
    if not targets:
        raise ValueError("no active physical O readouts were nominated")
    rows = trace(
        unit, cases, model, profiles, targets, Path(ref["checkpoint"]), importance, tokens[model]
    )
    useful = [r for r in rows if "o" in r and r["selected"]]
    summary = {
        "tested": len(useful),
        "targets": targets,
        "A_to_V": paired_bootstrap((r["family"], r["value_signed"]) for r in useful),
        "A_to_V_resolved": sum(abs(r["value_signed"]) > 10 * r["value_floor"] for r in useful),
        "V_restored": all(a["restore"] == 0 for r in useful for a in r["o"]),
        "scope": "live native intermediate layers for Down-to-V; staged fixed-routing V-only message for V-to-O",
    }
    args.output.mkdir(exist_ok=False)
    _write_jsonl(args.output / "records.jsonl", rows)
    write_json(args.output / "summary.json", summary)
    seal(
        args.output,
        {
            "split": "gg_discovery",
            "model": model,
            "preparedSha256": psha,
            "jointSha256": jsha,
            "contentSha256": rsha,
            "checkpointSha256": joint["checkpointSha256"],
            "seconds": time.monotonic() - t,
            "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(),
        },
        ["records.jsonl", "summary.json"],
    )


if __name__ == "__main__":
    main()
