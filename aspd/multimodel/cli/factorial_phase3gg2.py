"""Exploratory Gemma rank-one Q/V factorial at the same L16 O receiver."""

import argparse
import time
from pathlib import Path

import torch

from aspd.multimodel.cli.evaluate_aspd_v3_induction import _load_references
from aspd.multimodel.cli.evaluate_phase3n_temporal import reference
from aspd.multimodel.cli.evaluate_temporal_format import jsonl, seal, sealed
from aspd.multimodel.cli.measure_phase3gg2 import features, matched_factor
from aspd.multimodel.cli.measure_phase3gg_value import read_factor_matrices
from aspd.multimodel.cli.prepare_aspd_v3_induction import _write_jsonl
from aspd.multimodel.cli.prepare_aspd_v3_negation import read_contract
from aspd.multimodel.posthoc.artifacts import write_json
from aspd.multimodel.posthoc.ids import MatrixId
from aspd.multimodel.v3 import phase3gg2 as g
from aspd.multimodel.v3.deep_temporal import paired_bootstrap
from aspd.multimodel.v3.models import load_frozen_v3_model
from aspd.multimodel.v3.phase3n_native import matched_cases
from aspd.multimodel.v3.phase31b_native import random_norm, source_slots

NAMES = (
    "clean",
    "identity",
    "q_only",
    "v_only",
    "joint",
    "restore_q",
    "restore_v",
    "restore_o",
    "matched_q",
    "matched_v",
    "norm",
)


@torch.inference_mode()
def run(unit, model, rows, profile, checkpoint, group, scales):
    layer, head = 16, 4
    attention = unit.text_backbone.layers[layer].self_attn
    width = attention.head_dim
    sl = slice(head * width, (head + 1) * width)
    uq, vq = read_factor_matrices(checkpoint, 0, model, layer, "q")
    uv, vv = read_factor_matrices(checkpoint, 0, model, layer, "v")
    uo, vo = read_factor_matrices(checkpoint, 0, model, layer, "o", [5811])
    ud, vd = read_factor_matrices(checkpoint, 0, model, layer, "mlp_down", [5811])
    out = []
    for family, fmt, _, a, b in matched_cases(rows, model, "n1", None):
        n, m = a["native"][model], b["native"][model]
        q = n["receiver"]
        ar = profile[a["id"], "receiver"]
        if 5811 not in features(ar, "mid"):
            continue
        slot = b["source_slot"]
        role = f"source.{slot}.value"
        src = profile[a["id"], role]
        if 1529 not in features(src, "pre"):
            continue
        pos = n["spans"][role]["indices"][-1]
        active = features(ar, "pre")
        ids = [n["ids"]] * len(NAMES)
        stable = g.local(unit, [n["ids"], m["ids"], *ids[2:]], layer)
        x = stable["q_in"][1, q].float() - stable["q_in"][0, q].float()
        atoms = (vq[active] @ x)[:, None] * uq[active, sl]
        wanted = [i for i, f in enumerate(active) if f in group]
        if not wanted:
            continue
        change = atoms[wanted].sum(0)
        other = [i for i in range(len(active)) if i not in wanted]
        learned = sorted(
            other, key=lambda i: abs(float(atoms[i].norm() - change.norm() / len(wanted)))
        )[: len(wanted)]
        control = g.equal_norm(atoms[learned].sum(0), change)
        qs = torch.zeros((len(ids), stable["q"].shape[-1]), device=change.device)
        for i in (2, 4, 6, 7, 9):
            qs[i, sl] = change
        qs[8, sl] = control
        qs[10, sl] = random_norm(change, 71161)
        route = g.local(unit, ids, layer, q_edits=qs, query=q)
        if not torch.equal(route["probability"][0], stable["probability"][0]):
            raise ValueError("factorial clean route differs")
        p = route["probability"][:, :, q, pos].float()
        x = route["v_in"][0, pos].float()
        vwrite = -(vv[1529] @ x) * uv[1529]
        peer = matched_factor(-(vv @ x)[:, None] * uv, features(src, "pre"), vwrite, 1529)
        if peer is None:
            continue
        v_edits = torch.zeros((len(ids), route["o_in"].shape[-1]), device=change.device)
        for i in (3, 4, 5, 7, 8):
            v_edits[i] = g.weighted_values(p[i], vwrite.view(-1, width), len(p[i]))
        v_edits[9] = g.equal_norm(
            g.weighted_values(p[9], peer[1].view(-1, width), len(p[9])), v_edits[4]
        )
        v_edits[10] = random_norm(v_edits[4], 46611)
        expected = (route["o_in"][7, q].float() + v_edits[7]).to(route["o_in"].dtype).float()
        norm_o = uo[5811].norm() / scales["o"]
        norm_d = ud[5811].norm() / scales["mlp_down"]
        ws = torch.zeros((len(ids), route["o"].shape[-1]), device=change.device)
        ws[7] = -((expected - route["o_in"][0, q].float()) @ vo[5811]) * uo[5811]
        read = g.local(unit, ids, layer, q_edits=qs, input_edits=v_edits, write_edits=ws, query=q)
        if not torch.equal(read["v"], route["v"]) or not torch.equal(
            read["probability"], route["probability"]
        ):
            raise ValueError("content crossed the declared Q/V boundary")
        if not torch.equal(read["o"][0], read["o"][1]):
            raise ValueError("factorial clean versus identity differs")
        selected = source_slots(a, model)
        r = g.route(read["probability"][:, head, q].float(), selected, a["source_slot"], slot)
        e = (read["o_in"][:, q].float() - read["o_in"][0, q].float()) @ vo[5811] * norm_o
        d = (read["down_in"][:, q].float() - read["down_in"][0, q].float()) @ vd[5811] * norm_d
        out.append(
            {
                "family": family,
                "format": fmt,
                "record": a["id"],
                "receiver_anchor": ar["anchor"],
                "source_anchor": src["anchor"],
                "source": pos,
                "query": q,
                "q_group": [active[i] for i in wanted],
                "arms": {
                    k: {"route": float(r[i] - r[0]), "o": float(e[i]), "down": float(d[i])}
                    for i, k in enumerate(NAMES)
                },
                "interaction_o": float(e[4] - e[2] - e[3]),
                "restore_o_down": float(d[4] - d[7]),
            }
        )
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("config", "prepared", "joint", "freeze", "output"):
        p.add_argument(f"--{k}", type=Path, required=True)
    p.add_argument("--model", choices=["gemma"], required=True)
    a = p.parse_args()
    t = time.monotonic()
    prep, psha = sealed(a.prepared)
    joint, jsha = sealed(a.joint)
    lock, fsha = sealed(a.freeze)
    if prep["split"] != "gg_discovery" or joint["preparedSha256"] != psha:
        raise ValueError("factorial begins on discovery data")
    torch.backends.cuda.matmul.allow_tf32 = False
    registry, _, _ = reference(a.config)
    _, ref = read_contract(a.config)
    im, _ = _load_references(Path(ref["components"]["reference_posthoc_root"]))
    unit = load_frozen_v3_model(registry[a.model], "cuda", local_files_only=True)
    unit.forward_model.config._attn_implementation = "eager"
    profiles = {(r["record"], k): r for r in jsonl(a.joint / "profiles.jsonl") for k in r["roles"]}
    rows = run(
        unit,
        a.model,
        list(jsonl(a.prepared / "cohort.jsonl")),
        profiles,
        Path(ref["checkpoint"]),
        lock["targets"]["gemma"]["q"],
        {k: im[MatrixId(a.model, 16, k)].sigma for k in ("o", "mlp_down")},
    )
    a.output.mkdir(exist_ok=False)
    _write_jsonl(a.output / "records.jsonl", rows)
    write_json(
        a.output / "summary.json",
        {
            k: paired_bootstrap((x["family"], x[k]) for x in rows)
            for k in ("interaction_o", "restore_o_down")
        },
    )
    seal(
        a.output,
        {
            "model": a.model,
            "split": "gg_discovery",
            "preparedSha256": psha,
            "jointSha256": jsha,
            "freezeSha256": fsha,
            "checkpointSha256": joint["checkpointSha256"],
            "seconds": time.monotonic() - t,
        },
        ["records.jsonl", "summary.json"],
    )


if __name__ == "__main__":
    main()
