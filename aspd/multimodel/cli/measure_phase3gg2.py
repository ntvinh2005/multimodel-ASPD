"""Focused Q decomposition and V-to-O rank-one tests."""

import argparse
import resource
import time
from collections import defaultdict
from pathlib import Path

import torch

from aspd.multimodel.cli.evaluate_aspd_v3_induction import _load_references
from aspd.multimodel.cli.evaluate_phase3n_temporal import reference
from aspd.multimodel.cli.evaluate_temporal_format import jsonl, seal, sealed
from aspd.multimodel.cli.measure_phase3gg_value import read_factor_matrices
from aspd.multimodel.cli.prepare_aspd_v3_induction import _write_jsonl
from aspd.multimodel.cli.prepare_aspd_v3_negation import read_contract
from aspd.multimodel.posthoc.artifacts import sha256_file, write_json
from aspd.multimodel.posthoc.ids import MatrixId
from aspd.multimodel.v3 import phase3gg2 as g
from aspd.multimodel.v3.deep_temporal import paired_bootstrap
from aspd.multimodel.v3.models import load_frozen_v3_model
from aspd.multimodel.v3.phase3n_native import matched_cases
from aspd.multimodel.v3.phase31b_native import random_norm, source_slots

MODELS = {"gemma": (0, 16, 4, 16), "granite": (2, 19, 24, 22)}
SIZES = (1, 2, 4, 8, 16)


def as_list(value):
    return value.float().cpu().tolist()


def features(row, bank):
    return [int(i) for i in row["gates"][bank]]


def mean_families(rows, key):
    return paired_bootstrap((r["family"], r[key]) for r in rows if r.get(key) is not None)


def context(a, b, model, profiles):
    n = a["native"][model]
    m = b["native"][model]
    return n, m, profiles[(a["id"], "receiver")]


@torch.inference_mode()
def routing(unit, model, cases, profiles, ckpt, fixed=None, geometry=False):
    owner, layer, head, _ = MODELS[model]
    attn = unit.text_backbone.layers[layer].self_attn
    width = attn.head_dim
    sl = slice(head * width, (head + 1) * width)
    u, v = read_factor_matrices(ckpt, owner, model, layer, "q")
    cache = []
    per_feature = defaultdict(list)
    seen = set()
    bench = time.monotonic()
    for i, (family, fmt, _, a, b) in enumerate(cases):
        n, m, prof = context(a, b, model, profiles)
        q = n["receiver"]
        mixed = [n["ids"], m["ids"], n["ids"], m["ids"]]
        clean = g.local(unit, mixed + [n["ids"]] * 17 if geometry else mixed, layer)
        if not torch.equal(clean["q"][0], clean["q"][2]):
            raise ValueError("native same-shape clean Q disagrees")
        ids = features(prof, "pre")
        seen.update(ids)
        slots = source_slots(a, model)
        own, alt = a["source_slot"], b["source_slot"]
        dx = clean["q_in"][1, q].float() - clean["q_in"][0, q].float()
        dq = clean["q"][1, q, sl].float() - clean["q"][0, q, sl].float()
        atoms = (v[ids] @ dx)[:, None] * u[ids, sl]
        ref = g.reference_inputs(attn, clean, q, head, torch.float32)
        p = g.probabilities(attn, ref, torch.cat((torch.zeros_like(dq)[None], atoms)))
        axes = (atoms @ dq) / dq.square().sum().clamp_min(1e-12)
        pr = g.route(p, slots, own, alt)
        for f, score, effect in zip(ids, axes.tolist(), (pr[1:] - pr[0]).tolist(), strict=True):
            per_feature[f].append((family, score + effect / 2))
        cache.append((family, fmt, a, b, n, m, q, prof, clean, ids, dq, atoms, slots, own, alt))
        if i == 3:
            print("four-pair Q canary", model, time.monotonic() - bench, flush=True)
    ordered = (
        fixed
        or sorted(
            (f for f in per_feature if len({i for i, _ in per_feature[f]}) >= 3),
            key=lambda f: (-sum(j for _, j in per_feature[f]), f),
        )[:16]
    )
    rows = []
    for family, fmt, a, b, n, _m, q, prof, clean, ids, dq, atoms, slots, own, alt in cache:
        by_id = dict(zip(ids, atoms, strict=True))
        zero = torch.zeros_like(dq)
        covered, remainder = g.split_delta(dq, atoms)
        arms = {
            "identity": zero,
            "native": dq,
            "all": covered,
            "remainder": remainder,
            "combined": covered + remainder,
        }
        members = {}
        for k in SIZES:
            active = [f for f in ordered[:k] if f in by_id]
            delta = sum((by_id[f] for f in active), zero)
            arms[f"top{k}"] = delta
            members[k] = active
            pool = [f for f in ids if f not in active]
            if len(pool) >= len(active) > 0:
                ranked = sorted(
                    pool,
                    key=lambda f: (abs(float(by_id[f].norm() - delta.norm() / len(active))), f),
                )
                control = sum((by_id[f] for f in ranked[: len(active)]), zero)
                arms[f"learned{k}"] = g.equal_norm(control, delta)
            arms[f"norm{k}"] = random_norm(delta, k * 6089 + layer)
        arms["norm_all"] = random_norm(covered, 61036)
        if geometry:
            while len(arms) < 21:
                arms[f"pad{len(arms)}"] = zero
            contrast = g.local(unit, [n["ids"]] * 4, layer)
        else:
            contrast = clean
        edit = torch.zeros((len(arms), clean["q"].shape[-1]), device=dq.device)
        stack = torch.stack(list(arms.values()))
        edit[:, sl] = stack
        replay = g.local(unit, [n["ids"]] * len(arms), layer, q_edits=edit, query=q)
        alternative = g.local(unit, [n["ids"]] * len(arms), layer)
        native_prob = replay["probability"][:, head, q].float()
        # This independent replay shares the backend and exact batch shape.
        native_floor = float((native_prob[0] - alternative["probability"][0, head, q]).abs().sum())
        prior_floor = float((native_prob[0] - contrast["probability"][0, head, q]).abs().sum())
        independent_floor = float((native_prob[0] - clean["probability"][0, head, q]).abs().sum())
        if not torch.equal(replay["q"][0], alternative["q"][0]) or native_floor != 0:
            raise ValueError("Q clean replay disagrees at identical batch geometry")
        ref = g.reference_inputs(attn, replay, q, head, torch.float32)
        ref64 = g.reference_inputs(attn, replay, q, head, torch.float64)
        prob = g.probabilities(attn, ref, stack)
        prob64 = g.probabilities(attn, ref64, stack.double())
        fp_diff = (prob.double() - prob64).abs().sum(-1)
        r = g.route(prob, slots, own, alt)
        rn = g.route(native_prob, slots, own, alt)
        i_native = list(arms).index("native")
        denom = float(r[i_native] - r[0])
        ref_disagreement = float((prob[0] - native_prob[0]).abs().sum())
        replay_msg = replay["o_in"][:, q, sl].float()
        native_source_message_change = (
            native_prob[:, list(slots[alt])] - native_prob[0, list(slots[alt])]
        ) @ ref[2][list(slots[alt])]
        for i, name in enumerate(arms):
            dx = stack[i]
            aligned = float(dx @ dq / dq.square().sum().clamp_min(1e-12))
            effect = float(r[i] - r[0])
            effect_n = float(rn[i] - rn[0])
            floor = max(independent_floor, float(fp_diff[i] + fp_diff[0]))
            rows.append(
                {
                    "family": family,
                    "format": fmt,
                    "record": a["id"],
                    "donor": b["id"],
                    "anchor": prof["anchor"],
                    "query": q,
                    "layer": layer,
                    "head": head,
                    "arm": name,
                    "features": members.get(int(name.removeprefix("top")))
                    if name.startswith("top")
                    else (ids if name == "all" else None),
                    "q_norm": float(dx.norm()),
                    "aligned": aligned,
                    "off_axis": float((dx - aligned * dq).norm()),
                    "reconstruction_error": float((covered + remainder - dq).norm()),
                    "route_native": effect_n,
                    "route_fp32": effect,
                    "reference_baseline_disagreement": ref_disagreement,
                    "same_shape_floor": native_floor,
                    "different_shape_floor": prior_floor,
                    "independent_floor": independent_floor,
                    "q_input_drift_l2": float(
                        (replay["q_in"][0, q].float() - contrast["q_in"][0, q].float()).norm()
                    ),
                    "projected_q_drift_l2": float(
                        (replay["q"][0, q, sl].float() - contrast["q"][0, q, sl].float()).norm()
                    ),
                    "fp32_fp64_floor": float(fp_diff[i] + fp_diff[0]),
                    "recovery": effect / denom if abs(denom) > 10 * floor else None,
                    "resolved": min(abs(effect), abs(effect_n)) > 10 * floor
                    and effect * effect_n > 0,
                    "head_message_l2": float((replay_msg[i] - replay_msg[0]).norm()),
                    "alternate_source_message_l2": float(native_source_message_change[i].norm()),
                    "down_input_l2": float(
                        (replay["down_in"][i, q].float() - replay["down_in"][0, q].float()).norm()
                    ),
                }
            )
    arms = {
        key: [r for r in rows if r["arm"] == key] for key in dict.fromkeys(r["arm"] for r in rows)
    }
    statistics = {
        k: {
            **{
                v: mean_families(rs, v)
                for v in ("route_native", "route_fp32", "recovery", "q_norm", "aligned", "off_axis")
            },
            "resolved": sum(r["resolved"] for r in rs),
            "cases": len(rs),
        }
        for k, rs in arms.items()
    }
    return rows, {"q_order": ordered, "search_size": len(seen), "arms": statistics}


def matched_factor(write, ids, target, feature):
    other = [i for i in ids if i != feature]
    if not other:
        return None
    norms = write[other].norm(dim=-1)
    valid = norms >= target.norm() * 0.25
    if not bool(valid.any()) or target.norm() == 0:
        return None
    idx = int((norms - target.norm()).abs().masked_fill(~valid, torch.inf).argmin())
    return other[idx], g.equal_norm(write[other[idx]], target)


@torch.inference_mode()
def content(unit, model, cases, profiles, ckpt, importance, fixed=None, geometry=False):
    owner, _, _, layer = MODELS[model]
    attn = unit.text_backbone.layers[layer].self_attn
    uv, vv = read_factor_matrices(ckpt, owner, model, layer, "v")
    uo, vo = read_factor_matrices(ckpt, owner, model, layer, "o")
    ud, vd = read_factor_matrices(ckpt, owner, model, layer, "mlp_down")
    so = float(importance[MatrixId(model, layer, "o")].sigma)
    sd = float(importance[MatrixId(model, layer, "mlp_down")].sigma)
    evals = []
    ranking = defaultdict(list)
    nominal = 1529
    bench = time.monotonic()
    for i, (family, fmt, _, a, b) in enumerate(cases):
        for recipient, other in [(a, b), (b, a)]:
            n, m, prof = context(recipient, other, model, profiles)
            q = n["receiver"]
            mixed = [n["ids"], m["ids"], n["ids"], m["ids"]]
            clean = g.local(unit, mixed + [n["ids"]] * 13 if geometry else mixed, layer)
            historic = g.local(unit, mixed, layer) if geometry else clean
            if not torch.equal(clean["o_in"][0], clean["o_in"][2]):
                raise ValueError("clean O input differs at identical batch shape")
            oids = features(prof, "mid")
            num_heads = clean["probability"].shape[1]
            for slot in (0, 1):
                role = f"source.{slot}.value"
                sp = profiles[(recipient["id"], role)]
                src = n["spans"][role]["indices"][-1]
                row = {
                    "family": family,
                    "format": fmt,
                    "record": recipient["id"],
                    "source_anchor": sp["anchor"],
                    "receiver_anchor": prof["anchor"],
                    "source": src,
                    "query": q,
                    "layer": layer,
                    "selected": slot == recipient["source_slot"],
                    "supported": nominal in features(sp, "pre"),
                }
                if not row["supported"]:
                    evals.append((row, None))
                    continue
                x = clean["v_in"][0, src].float()
                prob = clean["probability"][0, :, q, src].float()
                vwrite = -(vv[nominal] @ x) * uv[nominal]
                peer = matched_factor(-(vv @ x)[:, None] * uv, features(sp, "pre"), vwrite, nominal)
                edit = g.weighted_values(prob, vwrite.view(-1, attn.head_dim), num_heads)
                trial = vo[oids] @ edit
                if row["selected"]:
                    for f, t, un in zip(
                        oids, trial.tolist(), uo[oids].norm(dim=-1).tolist(), strict=True
                    ):
                        ranking[f].append((family, abs(t) * un / so))
                norm = random_norm(edit, 4463 + layer)
                learned = (
                    g.equal_norm(
                        g.weighted_values(prob, peer[1].view(-1, attn.head_dim), num_heads), edit
                    )
                    if peer is not None
                    else None
                )
                row.update(
                    v_coefficient=float(vv[nominal] @ x),
                    head_weights=as_list(prob),
                    v_source_norm=float(vwrite.norm()),
                    learned_source=peer[0] if peer else None,
                )
                evals.append(
                    (
                        row,
                        (
                            n,
                            q,
                            clean["o_in"][0, q].float(),
                            historic["o_in"][0, q].float(),
                            clean["down_in"][0, q].float(),
                            oids,
                            edit,
                            learned,
                            norm,
                        ),
                    )
                )
        if i == 3:
            print("four-pair V-to-O canary", model, time.monotonic() - bench, flush=True)
    possible = (f for f in ranking if len({j for j, _ in ranking[f]}) >= 4)
    targets = fixed or sorted(possible, key=lambda f: (-sum(v for _, v in ranking[f]), f))[:3]
    rows = []
    for row, argument in evals:
        if argument is None:
            rows.append(row)
            continue
        n, q, x, old_x, clean_down, oids, edit, learned, norm = argument
        available = [i for i in targets if i in oids]
        if not available:
            rows.append({**row, "receiver_support": 0})
            continue
        zero_o = torch.zeros_like(uo[0])
        zero = torch.zeros_like(edit)
        inputs = [zero, zero, edit, learned if learned is not None else zero, norm]
        # Keep lane count fixed within a comparison. The exact rounded change
        # determines what an O-only restoration must remove.
        for _ in available:
            inputs.extend((edit, zero, zero, zero))
        if geometry:
            inputs += [zero] * (17 - len(inputs))
        inputs = torch.stack(inputs)
        ids = [n["ids"]] * len(inputs)
        base = g.local(unit, ids, layer)
        clean = base["o_in"][0, q].float()
        per = []
        writes = [zero_o] * 5
        for f in available:
            realized = (clean + edit).to(base["o_in"].dtype).float() - clean
            component = (vo[f] @ realized) * uo[f]
            o_peer = matched_factor((vo @ clean)[:, None] * uo, oids, component, f)
            writes.extend(
                (
                    -component,
                    component,
                    o_peer[1] if o_peer else zero_o,
                    random_norm(component, 6707 + f),
                )
            )
            per.append((f, component, o_peer))
        writes += [zero_o] * (len(inputs) - len(writes))
        replay = g.local(
            unit, ids, layer, input_edits=inputs, write_edits=torch.stack(writes), query=q
        )
        if (
            not torch.equal(base["o_in"][0], replay["o_in"][0])
            or not torch.equal(replay["o"][0], replay["o"][1])
            or not torch.equal(base["down_in"][0], replay["down_in"][0])
        ):
            raise ValueError("content native clean replay disagrees")
        if not torch.equal(replay["v"], base["v"]) or not torch.equal(
            replay["probability"], base["probability"]
        ):
            raise ValueError("content edit changed native source or attention routing")
        oin = replay["o_in"][:, q].float() - clean
        mlp = replay["down_in"][:, q].float() - replay["down_in"][0, q].float()
        mdiff = base["down_in"][0, q].float() - clean_down
        for j, (f, component, o_peer) in enumerate(per):
            base_idx = 5 + 4 * j
            effect = vo[f] @ edit
            scale = uo[f].norm() / so
            raw = oin @ vo[f]
            precision_ref = float(abs((vo[f].double() @ edit.double()) - effect.double()) * scale)
            # Native quantization and between-shape disagreement are kept apart.
            round_floor = float(abs(raw[2] - effect) * scale)
            shape_floor = float(abs(vo[f] @ (clean - x)) * scale)
            floor = max(precision_ref, round_floor, shape_floor)
            order = [f for f in oids]
            wp = (mlp @ vd[order].T) * (ud[order].norm(dim=-1) / sd)
            residual_clean = abs(mdiff @ vd[order].T) * (ud[order].norm(dim=-1) / sd)
            receiver = {
                **row,
                "o_id": f,
                "receiver_support": len(available),
                "o_normalized": float(effect * scale),
                "o_native": float(raw[2] * scale),
                "learned": float(raw[3] * scale) if learned is not None else None,
                "norm_control": float(raw[4] * scale),
                "fp64_floor": precision_ref,
                "native_rounding": round_floor,
                "different_shape_floor": float(abs(vo[f] @ (clean - old_x)) * scale),
                "independent_floor": shape_floor,
                "o_clean_coefficient": float(vo[f] @ clean),
                "o_write_factor_norm": float(uo[f].norm()),
                "floor": floor,
                "exact_native_geometry": True,
                "resolved": float(abs(raw[2] * scale)) > 10 * floor and float(raw[2] * effect) > 0,
                "o_restore_l2": float(
                    (replay["o"][2, q].float() - replay["o"][base_idx, q].float()).norm()
                ),
                "o_write_norm": float(component.norm()),
                "o_learned": o_peer[0] if o_peer else None,
                "down": [
                    {
                        "id": d,
                        "native_total": float(wp[2, k]),
                        "with_o_restored": float(wp[base_idx, k]),
                        "o_only": float(wp[base_idx + 1, k]),
                        "learned": float(wp[base_idx + 2, k]),
                        "norm": float(wp[base_idx + 3, k]),
                        "same_shape_floor": float(residual_clean[k]),
                    }
                    for k, d in enumerate(order)
                ],
            }
            rows.append(receiver)
    summary = {}
    for f in targets:
        focus = [r for r in rows if r.get("o_id") == f and r["selected"]]
        admissible = [r for r in focus if r["resolved"] and r["learned"] is not None]
        summary[str(f)] = {
            "tested_selected": len(focus),
            "resolved_selected": sum(r["resolved"] for r in focus),
            "qualified_measurements": len(admissible),
            "o_signed": mean_families(focus, "o_normalized"),
            "o_abs": paired_bootstrap((r["family"], abs(r["o_normalized"])) for r in focus),
            "selected_learned_advantage": paired_bootstrap(
                (r["family"], abs(r["o_native"]) - abs(r["learned"])) for r in admissible
            ),
            "selected_norm_advantage": paired_bootstrap(
                (r["family"], abs(r["o_native"]) - abs(r["norm_control"])) for r in admissible
            ),
            "selected_distinct_families": len({r["family"] for r in focus}),
            "unselected_abs": paired_bootstrap(
                (r["family"], abs(r["o_normalized"]))
                for r in rows
                if r.get("o_id") == f and not r["selected"]
            ),
        }
    return rows, {
        "o_candidates": targets,
        "o_search_size": len(ranking),
        "matrix_scales": {"o": so, "down": sd},
        "edges": summary,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "prepared", "joint", "output"):
        p.add_argument(f"--{key}", type=Path, required=True)
    p.add_argument("--mode", choices=("q", "v"), required=True)
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--freeze", type=Path)
    p.add_argument("--fixed-geometry", action="store_true")
    args = p.parse_args()
    t0 = time.monotonic()
    prep, psha = sealed(args.prepared)
    joint, jsha = sealed(args.joint)
    registry, _, meta = reference(args.config)
    _, ref = read_contract(args.config)
    ckpt = Path(ref["checkpoint"])
    if (
        joint["preparedSha256"] != psha
        or joint["checkpointSha256"] != meta["checkpointSha256"]
        or sha256_file(ckpt / "manifest.json") != meta["checkpointSha256"]
    ):
        raise ValueError("joint profile/checkpoint provenance differs")
    if joint.get("model_order") != ["gemma", "smol", "granite"]:
        raise ValueError("joint BatchTopK model order differs")
    targets, freeze_sha = None, None
    if args.freeze:
        lock, freeze_sha = sealed(args.freeze)
        if prep["split"] != "gg2_confirmation" or lock["preparedSha256"] != psha:
            raise ValueError("confirmation split differs from the frozen plan")
        targets = lock["targets"][args.model][args.mode]
        if not targets:
            raise ValueError("no qualified candidates frozen for this mode")
    elif prep["split"] != "gg_discovery":
        raise ValueError("fresh outcomes require frozen candidates")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    unit = load_frozen_v3_model(registry[args.model], "cuda", local_files_only=True)
    unit.forward_model.config._attn_implementation = "eager"
    profiles = {
        (r["record"], name): r for r in jsonl(args.joint / "profiles.jsonl") for name in r["roles"]
    }
    cases = list(matched_cases(list(jsonl(args.prepared / "cohort.jsonl")), args.model, "n1", None))
    if args.mode == "q":
        rows, summary = routing(
            unit, args.model, cases, profiles, ckpt, targets, args.fixed_geometry
        )
    else:
        importance, _ = _load_references(Path(ref["components"]["reference_posthoc_root"]))
        rows, summary = content(
            unit, args.model, cases, profiles, ckpt, importance, targets, args.fixed_geometry
        )
    args.output.mkdir(exist_ok=False)
    _write_jsonl(args.output / "records.jsonl", rows)
    write_json(args.output / "summary.json", summary)
    seal(
        args.output,
        {
            "split": prep["split"],
            "model": args.model,
            "mode": args.mode,
            "cases": len(cases),
            "preparedSha256": psha,
            "jointSha256": jsha,
            "freezeSha256": freeze_sha,
            "checkpointSha256": meta["checkpointSha256"],
            "tf32": False,
            "fixed_geometry": args.fixed_geometry,
            "gpu": torch.cuda.get_device_name(),
            "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(),
            "seconds": time.monotonic() - t0,
            "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        },
        ["records.jsonl", "summary.json"],
    )


if __name__ == "__main__":
    main()
