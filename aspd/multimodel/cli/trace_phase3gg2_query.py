"""Trace a physical entity-message O write into a nominated Q group."""

import argparse
import time
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import torch

from aspd.multimodel.cli.evaluate_phase3n_temporal import reference
from aspd.multimodel.cli.evaluate_temporal_format import jsonl, seal, sealed
from aspd.multimodel.cli.measure_phase3gg2 import MODELS, features, matched_factor
from aspd.multimodel.cli.measure_phase3gg_value import read_factor_matrices
from aspd.multimodel.cli.prepare_aspd_v3_induction import _write_jsonl
from aspd.multimodel.cli.prepare_aspd_v3_negation import read_contract
from aspd.multimodel.posthoc.artifacts import write_json
from aspd.multimodel.v3 import phase3gg2 as g
from aspd.multimodel.v3.deep_temporal import paired_bootstrap
from aspd.multimodel.v3.models import load_frozen_v3_model
from aspd.multimodel.v3.phase3n_native import matched_cases
from aspd.multimodel.v3.phase31b_native import random_norm, source_slots

PARENTS = {"gemma": (15, 7), "granite": (18, 4)}


@torch.inference_mode()
def run(unit, model, cases, profiles, checkpoint, q_group):
    parent, sender = PARENTS[model]
    owner, reader, head, _ = MODELS[model]
    proj = unit.text_backbone.layers[parent].self_attn.o_proj
    uo, vo = read_factor_matrices(checkpoint, owner, model, parent, "o")
    uq, vq = read_factor_matrices(checkpoint, owner, model, reader, "q")
    width = unit.text_backbone.layers[reader].self_attn.head_dim
    sl = slice(head * width, (head + 1) * width)
    cache = []
    score = defaultdict(list)
    for family, fmt, _, a, b in cases:
        n, m = a["native"][model], b["native"][model]
        q = n["receiver"]
        mixed = [n["ids"], m["ids"], n["ids"], m["ids"]]
        base = g.local(unit, mixed + [n["ids"]] * 3, parent)
        width_o = (
            base["v"].shape[-1]
            // unit.text_backbone.layers[parent].self_attn.config.num_key_value_heads
        )
        kv = sender // (base["probability"].shape[1] // (base["v"].shape[-1] // width_o))
        s_v = slice(kv * width_o, (kv + 1) * width_o)
        s_o = slice(sender * width_o, (sender + 1) * width_o)
        sa = n["spans"]["query.entity"]["indices"]
        sb = m["spans"]["query.entity"]["indices"]
        if sa != sb:
            continue
        v = base["v"][:, sa, s_v].float()
        entity_delta = base["probability"][0, sender, q, sa].float() @ (v[1] - v[0])
        prof = profiles[a["id"], "receiver"]
        active = features(prof, "mid")
        effects = vo[active, s_o] @ entity_delta
        for feature, value in zip(active, effects.tolist(), strict=True):
            score[feature].append((family, abs(value)))
        cache.append(
            (family, fmt, a, b, n, q, prof, active, effects, base["o_in"][0, q].float(), mixed)
        )
    chosen = sorted(
        (f for f in score if len({j for j, _ in score[f]}) >= 4),
        key=lambda f: (-sum(x for _, x in score[f]), f),
    )[:2]
    results = []
    for family, fmt, a, b, n, q, prof, active, effect, oin, mixed in cache:
        q_active = [f for f in q_group if f in features(prof, "pre")]
        if not q_active:
            continue
        native_clean = g.local(unit, mixed + [n["ids"]] * 3, reader)
        ids = [n["ids"]] * 7
        slots = source_slots(a, model)
        for f in chosen:
            if f not in active:
                continue
            write = effect[active.index(f)] * uo[f]
            ctl = matched_factor((vo @ oin)[:, None] * uo, active, write, f)
            if ctl is None:
                continue

            def edit(_module, _args, y, *, write=write, ctl=ctl, q=q, f=f):
                z = y.clone()
                for i, w in ((2, write), (3, ctl[1]), (4, random_norm(write, f)), (5, write)):
                    z[i, q] = (y[i, q].float() + w).to(y.dtype)
                return z

            with ExitStack() as hooks:
                g.hook(hooks, proj, edit)
                out = g.local(unit, ids, reader)
                change = (out["q_in"][:, q].float() - out["q_in"][0, q].float()) @ vq[q_active].T
                patch = torch.zeros((7, out["q"].shape[-1]), device=write.device)
                patch[5, sl] = -(change[5] @ uq[q_active, sl])
                restored = g.local(unit, ids, reader, q_edits=patch, query=q)
            if not torch.equal(out["q"][0], native_clean["q"][0]) or not torch.equal(
                out["q"][0], out["q"][1]
            ):
                raise ValueError("Q-parent clean comparison differs at identical shapes")
            if not torch.equal(out["v"][:], restored["v"][:]) or not torch.equal(
                out["k"][:], restored["k"][:]
            ):
                raise ValueError("Q-restoration touched K or V")
            p = restored["probability"][:, head, q].float()
            directed = g.route(p, slots, a["source_slot"], b["source_slot"])
            signed = (directed - directed[0]).tolist()
            route_floor = float(
                (p[0] - native_clean["probability"][0, head, q].float()).abs().sum()
            )
            results.append(
                {
                    "family": family,
                    "format": fmt,
                    "record": a["id"],
                    "donor": b["id"],
                    "anchor": prof["anchor"],
                    "query": q,
                    "entity_span": sa,
                    "source": f"L{parent}.o/{f}",
                    "parent_head": sender,
                    "receiver": f"L{reader}.q",
                    "receiver_head": head,
                    "q_active": q_active,
                    "learned_peer": ctl[0],
                    "q_coefficients": change[2].tolist(),
                    "head_write_norm": float(write.norm()),
                    "route": signed[2],
                    "learned": signed[3],
                    "norm": signed[4],
                    "restored": signed[5],
                    "floor": route_floor,
                    "attenuation": signed[2] - signed[5],
                }
            )
    result = {}
    for f in chosen:
        rows = [r for r in results if r["source"].endswith("/" + str(f))]
        result[str(f)] = {
            key: paired_bootstrap((r["family"], r[key]) for r in rows)
            for key in ("route", "learned", "norm", "restored", "attenuation", "floor")
        }
    return results, result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "prepared", "joint", "freeze", "output"):
        p.add_argument(f"--{key}", type=Path, required=True)
    p.add_argument("--model", choices=MODELS, required=True)
    a = p.parse_args()
    t = time.monotonic()
    prep, psha = sealed(a.prepared)
    joint, jsha = sealed(a.joint)
    freeze, fsha = sealed(a.freeze)
    if prep["split"] != "gg_discovery" or joint["preparedSha256"] != psha:
        raise ValueError("this parent search only opens discovery profiles")
    group = freeze["targets"][a.model]["q"]
    if not group:
        raise ValueError("there is no discovery-qualified Q group")
    registry, _, _ = reference(a.config)
    _, ref = read_contract(a.config)
    torch.backends.cuda.matmul.allow_tf32 = False
    unit = load_frozen_v3_model(registry[a.model], "cuda", local_files_only=True)
    unit.forward_model.config._attn_implementation = "eager"
    cases = list(matched_cases(list(jsonl(a.prepared / "cohort.jsonl")), a.model, "n1", None))
    profiles = {(r["record"], k): r for r in jsonl(a.joint / "profiles.jsonl") for k in r["roles"]}
    records, summary = run(unit, a.model, cases, profiles, Path(ref["checkpoint"]), group)
    a.output.mkdir(exist_ok=False)
    _write_jsonl(a.output / "records.jsonl", records)
    write_json(a.output / "summary.json", summary)
    seal(
        a.output,
        {
            "model": a.model,
            "split": "gg_discovery",
            "preparedSha256": psha,
            "jointSha256": jsha,
            "freezeSha256": fsha,
            "q_group": group,
            "seconds": time.monotonic() - t,
            "checkpointSha256": joint["checkpointSha256"],
        },
        ["records.jsonl", "summary.json"],
    )


if __name__ == "__main__":
    main()
