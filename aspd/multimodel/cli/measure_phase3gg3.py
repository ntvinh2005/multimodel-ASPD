"""Measure physically bounded GG3 content, convergence, and functional effects."""

import argparse
import resource
import time
from contextlib import ExitStack
from pathlib import Path

import torch

from aspd.multimodel.cli.evaluate_aspd_v3_induction import _load_references
from aspd.multimodel.cli.evaluate_phase3n_temporal import reference
from aspd.multimodel.cli.evaluate_temporal_format import jsonl, seal, sealed
from aspd.multimodel.cli.measure_phase3gg2 import features, matched_factor
from aspd.multimodel.cli.measure_phase3gg_value import read_factor_matrices
from aspd.multimodel.cli.prepare_aspd_v3_induction import _write_jsonl
from aspd.multimodel.cli.prepare_aspd_v3_negation import read_contract
from aspd.multimodel.posthoc.artifacts import sha256_file, write_json
from aspd.multimodel.posthoc.ids import MatrixId
from aspd.multimodel.v3 import phase3gg2 as g
from aspd.multimodel.v3 import phase3gg3 as s
from aspd.multimodel.v3.models import load_frozen_v3_model
from aspd.multimodel.v3.phase3n_native import MONTHS, changed_month, matched_cases
from aspd.multimodel.v3.phase31b_native import random_norm, source_slots

MATRICES = {"mlp_gate": "gate_proj", "mlp_up": "up_proj", "mlp_down": "down_proj"}


class Setup:
    def __init__(self, model, unit, checkpoint, importance, profiles, tokens):
        self.model = model
        self.unit = unit
        self.ckpt = checkpoint
        self.importance = importance
        self.profiles = profiles
        self.tokens = tokens
        self.owner, self.parent, self.layer, self.receiver = s.MODELS[model]
        self.attn = unit.text_backbone.layers[self.layer].self_attn
        self.width = self.attn.head_dim
        self.factors = {}

    def factor(self, matrix, layer=None):
        layer = self.layer if layer is None else layer
        key = (layer, matrix)
        if key not in self.factors:
            self.factors[key] = read_factor_matrices(
                self.ckpt, self.owner, self.model, layer, matrix
            )
        return self.factors[key]

    def scale(self, matrix, feature, layer=None):
        layer = self.layer if layer is None else layer
        return (
            float(self.factor(matrix, layer)[0][feature].norm())
            / self.importance[MatrixId(self.model, layer, matrix)].sigma
        )

    def base_record(self, a, slot):
        ids = a["native"][self.model]
        role = f"source.{slot}.value"
        sp = self.profiles[a["id"], role]
        dest = self.profiles[a["id"], "receiver"]
        state = {
            "id": a["id"],
            "family": a["family"],
            "format": a["format"],
            "source": ids["spans"][role]["indices"][-1],
            "query": ids["receiver"],
            "source_anchor": sp["anchor"],
            "receiver_anchor": dest["anchor"],
            "slot": slot,
            "selected": slot == a["source_slot"],
            "source_pre_active": features(sp, "pre"),
            "source_mid_active": features(sp, "mid"),
            "receiver_mid_active": features(dest, "mid"),
            "receiver_pre_active": features(dest, "pre"),
        }
        return state, ids

    def local(self, ids, **kwargs):
        return g.local(self.unit, ids, self.layer, **kwargs)

    def message(self, p, vector):
        return s.contribution(p, vector, self.width)


def same_clean(key, a, b, position):
    if not torch.equal(a[key][0, position], b[key][0, position]):
        raise ValueError(f"independent native replay changed clean {key}")


@torch.inference_mode()
def staged(setup, cases):
    us, vs = setup.factor("mlp_down", setup.parent)
    uv, vv = setup.factor("v")
    uo, vo = setup.factor("o")
    mv = setup.scale("v", 1529)
    parent_op = setup.unit.text_backbone.layers[setup.parent].mlp.down_proj
    targets = [5801, 5811, 1261] if setup.model == "gemma" else [3821]
    result = []
    for _, _, _, a, b in cases:
        for r, donor in ((a, b), (b, a)):
            data, n = setup.base_record(r, r["source_slot"])
            pos, q = data["source"], data["query"]
            hit = 7417 in data["source_mid_active"] and 1529 in data["source_pre_active"]
            qualified = [f for f in targets if f in data["receiver_mid_active"]]
            data.update(coactive=hit, o_active=qualified)
            if not hit or not qualified:
                result.append(data)
                continue
            ids = s.repeat_ids(n["ids"])
            mixed_ids = s.repeat_ids(n["ids"], donor["native"][setup.model]["ids"])
            clean = setup.local(ids)
            mixed = setup.local(mixed_ids)
            same_clean("v_in", clean, mixed, pos)
            same_clean("o_in", clean, mixed, q)
            state = {}

            def remove(_module, args, y, *, pos=pos, record=data, state=state):
                x = args[0][0, pos].float()
                coeff = vs @ x
                writes = -coeff[:, None] * us
                target = writes[7417]
                peer = matched_factor(writes, record["source_mid_active"], target, 7417)
                state["parent_coefficient"] = float(coeff[7417])
                state["peer_parent"] = peer[0] if peer else None
                state["parent_norm"] = float(target.norm())
                z = y.clone()
                for idx, write in (
                    (2, target),
                    (3, peer[1] if peer else torch.zeros_like(target)),
                    (4, random_norm(target, 8103)),
                    (5, target),
                ):
                    z[idx, pos] = (y[idx, pos].float() + write).to(y.dtype)
                return z

            with ExitStack() as hooks:
                g.hook(hooks, parent_op, remove)
                parent = setup.local(ids)
            same_clean("v_in", clean, parent, pos)
            local_v = parent["v_in"][:, pos].float() - clean["v_in"][0, pos].float()
            d = local_v @ vv[1529]
            p = clean["probability"][0, :, q, pos].float()
            edits = torch.stack([setup.message(p, e * uv[1529]) for e in d])
            edits[5].zero_()

            def clamp(_module, args, *, q=q, baseline=clean):
                x = args[0].clone()
                x[:, q] = baseline["o_in"][0, q]
                return (x, *args[1:])

            with ExitStack() as hooks:
                g.hook(hooks, parent_op, remove)
                g.hook(hooks, setup.attn.o_proj, clamp, pre=True)
                replay = setup.local(ids, input_edits=edits, query=q)
            if not torch.equal(replay["o_in"][5, q], clean["o_in"][0, q]) or not torch.equal(
                replay["o_in"][0, q], replay["o_in"][1, q]
            ):
                raise ValueError("staged V restoration failed")
            if not torch.equal(parent["v_in"][2, pos], replay["v_in"][5, pos]):
                raise ValueError("upstream Down perturbation did not survive V restoration")
            v_floor = max(
                s.normalized_effect(vv[1529], local_v[2], mv)[1],
                abs(
                    float(
                        vv[1529]
                        @ (mixed["v_in"][0, pos].float() - clean["v_in"][0, pos].float())
                        * mv
                    )
                ),
            )
            data.update(
                state,
                v_clean=float(vv[1529] @ clean["v_in"][0, pos].float()),
                v_effect=float(d[2] * mv),
                v_learned=float(d[3] * mv),
                v_norm=float(d[4] * mv),
                v_floor=v_floor,
                attention_mass=float(p.sum()),
                o=[],
            )
            for f in qualified:
                scale = setup.scale("o", f)
                raw = (replay["o_in"][:, q].float() - clean["o_in"][0, q].float()) @ vo[f] * scale
                expected, ref_floor = s.normalized_effect(vo[f], edits[2], scale)
                floor = max(ref_floor, abs(expected - float(raw[2])))
                data["o"].append(
                    {
                        "id": f,
                        "effect": float(raw[2]),
                        "reference": expected,
                        "learned": float(raw[3]),
                        "norm": float(raw[4]),
                        "restored": float(raw[5]),
                        "floor": floor,
                        "supported": abs(float(raw[2])) > 10 * floor
                        and float(raw[2]) * expected > 0,
                        "clean": float(vo[f] @ clean["o_in"][0, q].float()),
                        "write_norm": float(uo[f].norm()),
                    }
                )
            result.append(data)
    return result


def mlp_capture(setup, ids, **kwargs):
    inter = {}
    mlp = setup.unit.text_backbone.layers[setup.layer].mlp

    def store(matrix):
        def record(_module, args):
            inter[matrix] = args[0].detach()

        return record

    with ExitStack() as hooks:
        for name, op in MATRICES.items():
            g.hook(hooks, getattr(mlp, op), store(name), pre=True)
        captures = setup.local(ids, **kwargs)
    return captures, inter


@torch.inference_mode()
def downstream(setup, cases, locked):
    uv, vv = setup.factor("v")
    uo, vo = setup.factor("o")
    for name in MATRICES:
        setup.factor(name)
    results = []
    f = setup.receiver
    for _, _, _, a, b in cases:
        for row, donor in ((a, b), (b, a)):
            data, n = setup.base_record(row, row["source_slot"])
            pos, q = data["source"], data["query"]
            data["o_id"] = f
            if 1529 not in data["source_pre_active"] or f not in data["receiver_mid_active"]:
                results.append(data)
                continue
            ids = s.repeat_ids(n["ids"])
            base, clean_inputs = mlp_capture(setup, ids)
            mixed, mix_inputs = mlp_capture(
                setup, s.repeat_ids(n["ids"], donor["native"][setup.model]["ids"])
            )
            same_clean("o_in", base, mixed, q)
            clean_o = base["o_in"][0, q].float()
            p = base["probability"][0, :, q, pos].float()
            x = base["v_in"][0, pos].float()
            v = setup.message(p, -(vv[1529] @ x) * uv[1529])
            realized = (clean_o + v).to(base["o_in"].dtype).float() - clean_o
            component = (vo[f] @ realized) * uo[f]
            peer = matched_factor(
                (vo @ clean_o)[:, None] * uo, data["receiver_mid_active"], component, f
            )
            if peer is None:
                results.append(data)
                continue
            iv = s.slots(s.LANES, len(v), v)
            ow = s.slots(s.LANES, len(component), component)
            iv[2] = v
            iv[3] = v
            ow[3] = -component
            ow[4] = component
            ow[5] = peer[1]
            ow[6] = random_norm(component, 4926)
            replay, reads = mlp_capture(setup, ids, input_edits=iv, write_edits=ow, query=q)
            if not torch.equal(replay["o"][0], replay["o"][1]) or not torch.equal(
                replay["probability"], base["probability"]
            ):
                raise ValueError("downstream clean routing or identity disagrees")
            data.update(
                o_clean=float(vo[f] @ clean_o),
                o_effect=float(vo[f] @ realized) * setup.scale("o", f),
                o_learned_peer=peer[0],
                readouts=[],
            )
            for matrix in MATRICES:
                ids_active = data["receiver_mid_active"]
                if setup.model == "granite" and matrix == "mlp_down":
                    ids_active = [i for i in ids_active if i != 2724]
                if locked is not None:
                    ids_active = [k for k in locked.get(matrix, []) if k in ids_active]
                if not ids_active:
                    continue
                u, vf = setup.factor(matrix)
                baseline = clean_inputs[matrix][0, q].float()
                diff = reads[matrix][:, q].float() - baseline
                weights = vf[ids_active]
                scale = (
                    u[ids_active].norm(dim=-1)
                    / setup.importance[MatrixId(setup.model, setup.layer, matrix)].sigma
                )
                delta = (diff @ weights.T) * scale
                reference = ((diff[4].double() @ weights.double().T) * scale.double()).float()
                floor = torch.maximum(
                    (delta[4] - reference).abs(),
                    ((mix_inputs[matrix][0, q].float() - baseline) @ weights.T * scale).abs(),
                )
                for j, k in enumerate(ids_active):
                    data["readouts"].append(
                        {
                            "matrix": matrix,
                            "id": k,
                            "effect": float(delta[4, j]),
                            "reference": float(reference[j]),
                            "learned": float(delta[5, j]),
                            "norm": float(delta[6, j]),
                            "v_total": float(delta[2, j]),
                            "restored": float(delta[3, j]),
                            "identity": float(delta[1, j]),
                            "attenuation": float((delta[2, j] - delta[3, j]) * delta[4, j].sign()),
                            "floor": float(floor[j]),
                            "clean": float(weights[j] @ baseline),
                            "write_norm": float(u[k].norm()),
                        }
                    )
            results.append(data)
    return results


@torch.inference_mode()
def convergence(setup, cases, locked, margin_diagnostic=False):
    uq, vq = setup.factor("q")
    uv, vv = setup.factor("v")
    uo, vo = setup.factor("o")
    ud, vd = setup.factor("mlp_down")
    names = (
        "identity",
        "second_identity",
        "q",
        "v",
        "joint",
        "q_restored",
        "v_restored",
        "learned_q",
        "learned_v",
        "norm_q",
        "norm_v",
    )
    head = 4
    head_slice = slice(head * setup.width, (head + 1) * setup.width)
    findings = []
    for _, _, _, a, b in cases:
        for slot in (b["source_slot"], a["source_slot"]):
            data, n = setup.base_record(a, slot)
            query, source = data["query"], data["source"]
            qids = [i for i in (4312, 4461) if i in data["receiver_pre_active"]]
            oids = [i for i in (locked or [5801, 5811, 1261]) if i in data["receiver_mid_active"]]
            data.update(q_active=qids, o_active=oids, donor=b["id"])
            if not qids or not oids or 1529 not in data["source_pre_active"]:
                findings.append(data)
                continue
            ids = s.repeat_ids(n["ids"])
            clean = setup.local(ids)
            mixed = setup.local(s.repeat_ids(n["ids"], b["native"]["gemma"]["ids"]))
            same_clean("q_in", clean, mixed, query)
            same_clean("o_in", clean, mixed, query)
            delta_x = mixed["q_in"][1, query].float() - mixed["q_in"][0, query].float()
            allq = data["receiver_pre_active"]
            atoms = (vq[allq] @ delta_x)[:, None] * uq[allq, head_slice]
            change = atoms[[allq.index(f) for f in qids]].sum(0)
            active_peer = [j for j in range(len(allq)) if allq[j] not in qids]
            active_peer = sorted(
                active_peer, key=lambda j: abs(float(atoms[j].norm() - change.norm() / len(qids)))
            )[: len(qids)]
            peer_q = g.equal_norm(atoms[active_peer].sum(0), change)
            qs = s.slots(s.LANES, clean["q"].shape[-1], change)
            qs[[2, 4, 6, 11, 12, 13], head_slice] = change
            qs[7, head_slice] = peer_q
            qs[9, head_slice] = random_norm(change, 5416)
            routing = setup.local(ids, q_edits=qs, query=query)
            same_clean("q", clean, routing, query)
            if not torch.equal(clean["v"], routing["v"]) or not torch.equal(
                clean["k"], routing["k"]
            ):
                raise ValueError("Q arm modified external keys or values")
            x = clean["v_in"][0, source].float()
            vwrite = -(vv[1529] @ x) * uv[1529]
            control = matched_factor(
                -(vv @ x)[:, None] * uv, data["source_pre_active"], vwrite, 1529
            )
            if control is None:
                findings.append(data)
                continue
            probs = routing["probability"][:, :, query, source].float()
            vv_edit = s.slots(s.LANES, routing["o_in"].shape[-1], change)
            for row in (3, 4, 5, 11, 12, 13):
                vv_edit[row] = setup.message(probs[row], vwrite)
            vv_edit[8] = g.equal_norm(setup.message(probs[8], control[1]), vv_edit[3])
            vv_edit[10] = random_norm(vv_edit[3], 4938)
            base = clean["o_in"][0, query].float()
            joint = (routing["o_in"][4, query].float() + vv_edit[4]).to(
                routing["o_in"].dtype
            ).float() - base
            writes = s.slots(s.LANES, routing["o"].shape[-1], change)
            for j, k in enumerate(oids, 11):
                writes[j] = -(vo[k] @ joint) * uo[k]
            replay = setup.local(
                ids,
                q_edits=qs,
                input_edits=vv_edit,
                write_edits=writes,
                query=query,
                capture_logits=margin_diagnostic,
            )
            if not torch.equal(replay["o"][0], replay["o"][1]) or not torch.equal(
                replay["probability"], routing["probability"]
            ):
                raise ValueError("content edit changed Q routing or clean identity")
            if not torch.equal(replay["o"][3, query], replay["o"][5, query]) or not torch.equal(
                replay["o"][2, query], replay["o"][6, query]
            ):
                raise ValueError("selective Q or V restoration did not reproduce isolated arm")
            refs = [
                g.reference_inputs(setup.attn, clean, query, head, d)
                for d in (torch.float32, torch.float64)
            ]
            predict = []
            for ref in refs:
                zero = torch.zeros_like(ref[0])
                pd = g.probabilities(setup.attn, ref, torch.stack([zero, change.to(zero.dtype)]))
                predicted = torch.zeros_like(base, dtype=zero.dtype)
                predicted[head_slice] = (pd[1] - pd[0]) @ ref[2]
                predict.append(predicted)
            data.update(
                v_coefficient=float(vv[1529] @ x),
                learned_v=control[0],
                learned_q=[allq[j] for j in active_peer],
                source_write_rms=float(vwrite.norm()),
                receivers=[],
            )
            v_clean = clean["v"][0, source].float()
            direct_messages = torch.stack([setup.message(p, v_clean) for p in probs]) + vv_edit
            data["source_message_l2_change"] = (
                (direct_messages - direct_messages[0]).norm(dim=-1).tolist()
            )
            if margin_diagnostic:
                own = n["answers"][a["options"].index(a["answer"])][0]
                alternate = n["answers"][a["options"].index(b["answer"])][0]
                logits = replay["logits"]
                margin = logits[:, alternate] - logits[:, own]
                data["alternate_minus_original_candidate_logit_shift"] = (
                    margin - margin[0]
                ).tolist()
            rp = replay["probability"][:, head, query].float()
            contrast = g.route(rp, source_slots(a, "gemma"), a["source_slot"], b["source_slot"])
            effect_o = replay["o_in"][:, query].float() - base
            effect_d = replay["down_in"][:, query].float() - replay["down_in"][0, query].float()
            for j, k in enumerate(oids, 11):
                norm = setup.scale("o", k)
                r = effect_o @ vo[k] * norm
                q_ref, q_floor = s.normalized_effect(vo[k], predict[0], norm)
                q_64 = float(vo[k].double() @ predict[1] * norm)
                v_ref, v_floor = s.normalized_effect(vo[k], vv_edit[3], norm)
                floor_q = max(q_floor, abs(q_ref - q_64))
                floor_v = max(v_floor, abs(v_ref - float(r[3])))
                data["receivers"].append(
                    {
                        "id": k,
                        "o_clean": float(vo[k] @ base),
                        "o_write_norm": float(uo[k].norm()),
                        "q_floor": floor_q,
                        "v_floor": floor_v,
                        "q_reference": q_ref,
                        "v_reference": v_ref,
                        "arms": {label: float(r[i]) for i, label in enumerate(names)},
                        "routing": (contrast - contrast[0]).tolist(),
                        "source_head_prob": probs.tolist(),
                        "interaction": float(r[4] - r[2] - r[3]),
                        "down": [
                            {
                                "id": f,
                                "detected": f in data["receiver_mid_active"],
                                "joint": float(vd[f] @ effect_d[4] * setup.scale("mlp_down", f)),
                                "with_o_restored": float(
                                    vd[f] @ effect_d[j] * setup.scale("mlp_down", f)
                                ),
                            }
                            for f in (5811, 1261)
                            if f in data["receiver_mid_active"]
                        ],
                    }
                )
            findings.append(data)
    return findings


def padded(ids, donor):
    length = max(len(ids), len(donor))
    return ids + [ids[-1]] * (length - len(ids)), donor + [donor[-1]] * (length - len(donor))


def context_label(a, model, tok, slot):
    field = f"source.{slot}.value"
    lo, hi = a["spans"][field]
    begin = a["prompt"][:lo]
    tail = a["prompt"][lo:]
    cut = begin.rfind("dated")
    if cut < 0:
        return None
    # A source-description edit retaining the literal month and date-looking string.
    prefix = begin[:cut] + "labeled" + begin[cut + 5 :]
    txt = prefix + tail
    toked = tok(txt, add_special_tokens=True, return_offsets_mapping=True)
    hits = [
        i
        for i, (i0, i1) in enumerate(toked["offset_mapping"])
        if i0 < len(prefix) + hi - lo and i1 > len(prefix)
    ]
    return (toked["input_ids"], hits[-1]) if hits else None


@torch.inference_mode()
def functional(setup, cases, all_rows):
    uv, vv = setup.factor("v")
    uo, vo = setup.factor("o")
    f = setup.receiver
    factor = vo[f]
    scale = setup.scale("o", f)
    val_scale = setup.scale("v", 1529)
    lookup = {(r["family"], r["entity"], r["format"], r["variant"]): r for r in all_rows}
    result = []
    for _, _, _, a, b in cases:
        for label, slot in (
            ("month", a["source_slot"]),
            ("unselected", b["source_slot"]),
            ("format", a["source_slot"]),
            ("assignment", a["source_slot"]),
            ("label", a["source_slot"]),
            ("query_entity", a["source_slot"]),
        ):
            data, n = setup.base_record(a, slot)
            data.update(contrast=label, o_id=f)
            if f not in data["receiver_mid_active"] or 1529 not in data["source_pre_active"]:
                result.append(data)
                continue
            q, pos = data["query"], data["source"]
            donor_id = None
            if label in ("month", "unselected"):
                month = next(x for x in MONTHS if x not in a["options"])
                changed = changed_month(a, slot, setup.model, setup.tokens, month)
                if changed is None:
                    result.append(data)
                    continue
                d_ids, d_pos = changed, pos
                data["donor_month"] = month
            elif label == "label":
                altered = context_label(a, setup.model, setup.tokens, slot)
                if altered is None:
                    result.append(data)
                    continue
                d_ids, d_pos = altered
            else:
                if label == "query_entity":
                    donor = b
                elif label == "format":
                    other_fmt = "month_first" if a["format"] == "day_first" else "day_first"
                    donor = lookup.get((a["family"], a["entity"], other_fmt, "core"))
                else:
                    donor = lookup.get((a["family"], a["entity"], a["format"], "entity_swap"))
                if not donor:
                    result.append(data)
                    continue
                dn = donor["native"][setup.model]
                d_ids = dn["ids"]
                d_pos = dn["spans"][f"source.{slot}.value"]["indices"][-1]
                donor_id = donor["id"]
            rec, donor = padded(n["ids"], d_ids)
            ids = s.repeat_ids(rec)
            mixed = setup.local(s.repeat_ids(rec, donor))
            base = setup.local(ids)
            same_clean("v_in", base, mixed, pos)
            same_clean("o_in", base, mixed, q)
            p = base["probability"][0, :, q, pos].float()
            x = base["v_in"][0, pos].float()
            dx = mixed["v_in"][1, d_pos].float() - x
            dv = vv[1529] @ dx
            rank = dv * uv[1529]
            full = mixed["v"][1, d_pos].float() - base["v"][0, pos].float()
            rem = full - rank
            peer = matched_factor((vv @ dx)[:, None] * uv, data["source_pre_active"], rank, 1529)
            msg = setup.message(p, rank)
            all_delta = setup.message(p, full)
            translated = s.slots(s.LANES, len(msg), msg)
            translated[2] = msg
            translated[3] = all_delta
            translated[4] = (
                g.equal_norm(setup.message(p, peer[1]), msg) if peer else torch.zeros_like(msg)
            )
            translated[5] = random_norm(msg, 8813)
            translated[6] = setup.message(p, rem)
            replay = setup.local(ids, input_edits=translated, query=q)
            if not torch.equal(replay["probability"], base["probability"]) or not torch.equal(
                replay["o"][0], replay["o"][1]
            ):
                raise ValueError("fixed functional routing or clean parity failed")
            o = base["o_in"][0, q].float()
            delta = replay["o_in"][:, q].float() - o
            ee = delta @ factor * scale
            estimate, fp = s.normalized_effect(factor, msg, scale)
            expected, fp_all = s.normalized_effect(factor, all_delta, scale)
            noise = max(fp, abs(estimate - float(ee[2])))
            noise_full = max(fp_all, abs(expected - float(ee[3])))
            numerically_resolved = (
                abs(float(ee[3])) > 10 * noise_full
                and float(ee[3]) * expected > 0
                and abs(float(ee[2])) > 10 * noise
                and float(ee[2]) * estimate > 0
            )
            transmission = setup.message(p, uv[1529])
            gain = float(factor @ transmission) * scale
            write = float(rank.norm())
            data.update(
                donor_id=donor_id,
                donor_source=d_pos,
                v_clean=float(vv[1529] @ x),
                v_delta=float(dv) * val_scale,
                o_clean=float(factor @ o),
                write_norm=float(uo[f].norm()),
                v_delta_write_l2=write,
                attention_mass=float(p.sum()),
                message_l2=float(msg.norm()),
                absolute_rate=abs(gain),
                o_effect=float(ee[2]),
                full_effect=float(ee[3]),
                learned_effect=float(ee[4]),
                norm_effect=float(ee[5]),
                remainder_effect=float(ee[6]),
                remainder_l2=float(rem.norm()),
                learned=peer[0] if peer else None,
                floor=noise,
                full_floor=noise_full,
                resolved=numerically_resolved,
                fraction=float(ee[2] / ee[3]) if numerically_resolved else None,
                learned_fraction=float(ee[4] / ee[3]) if numerically_resolved and peer else None,
                norm_fraction=float(ee[5] / ee[3]) if numerically_resolved else None,
            )
            result.append(data)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "prepared", "joint", "output"):
        p.add_argument(f"--{key}", type=Path, required=True)
    p.add_argument(
        "--mode", choices=("staged", "downstream", "convergence", "functional"), required=True
    )
    p.add_argument("--model", choices=s.MODELS, required=True)
    p.add_argument("--plan", type=Path)
    p.add_argument("--margin-diagnostic", action="store_true")
    p.add_argument("--largest-families", type=int)
    args = p.parse_args()
    t = time.monotonic()
    prep, psha = sealed(args.prepared)
    joint, jsha = sealed(args.joint)
    _, reference_config = read_contract(args.config)
    checkpoint = Path(reference_config["checkpoint"])
    registry, tokens, meta = reference(args.config)
    if (
        joint["preparedSha256"] != psha
        or joint["checkpointSha256"] != meta["checkpointSha256"]
        or sha256_file(checkpoint / "manifest.json") != meta["checkpointSha256"]
    ):
        raise ValueError("physical replay requires identical checkpoint and sealed joint support")
    if joint.get("model_order") != ["gemma", "smol", "granite"]:
        raise ValueError("joint BatchTopK must contain all three models")
    rules = Path("configs/multimodel/aspd_v3/phase3gg3_rules.json")
    locked = None
    freeze = None
    if args.plan:
        lock, freeze = sealed(args.plan)
        if (
            prep["split"] != "gg3_confirmation"
            or lock["confirmationSha256"] != psha
            or lock["ruleSha256"] != sha256_file(rules)
        ):
            raise ValueError("independent outcome split and preregistration differ")
        locked = lock["targets"].get(f"{args.model}:{args.mode}")
        if not locked:
            raise ValueError("no locked physical targets for this arm")
    elif prep["split"] == "gg3_confirmation" and args.mode in ("downstream", "convergence"):
        raise ValueError("new nominated hypotheses may not inspect fresh outcomes")
    if args.largest_families and prep["split"] != "gg_discovery":
        raise ValueError("confirmation uses the full sealed cohort")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    unit = load_frozen_v3_model(registry[args.model], "cuda", local_files_only=True)
    unit.forward_model.config._attn_implementation = "eager"
    profiles = {
        (r["record"], role): r for r in jsonl(args.joint / "profiles.jsonl") for role in r["roles"]
    }
    all_rows = list(jsonl(args.prepared / "cohort.jsonl"))
    cases = list(matched_cases(all_rows, args.model, "n1", args.largest_families))
    if not cases:
        raise ValueError("no matched prompt pairs")
    importance, _ = _load_references(Path(reference_config["components"]["reference_posthoc_root"]))
    setup = Setup(args.model, unit, checkpoint, importance, profiles, tokens[args.model])
    if args.mode == "staged":
        rows = staged(setup, cases)
    elif args.mode == "downstream":
        rows = downstream(setup, cases, locked)
    elif args.mode == "convergence":
        rows = convergence(setup, cases, locked, args.margin_diagnostic)
    else:
        rows = functional(setup, cases, all_rows)
    args.output.mkdir(exist_ok=False)
    _write_jsonl(args.output / "records.jsonl", rows)
    write_json(
        args.output / "summary.json",
        {"population": len(rows), "families": len({r["family"] for r in rows})},
    )
    seal(
        args.output,
        {
            "split": prep["split"],
            "model": args.model,
            "mode": args.mode,
            "preparedSha256": psha,
            "jointSha256": jsha,
            "checkpointSha256": meta["checkpointSha256"],
            "ruleSha256": sha256_file(rules),
            "planSha256": freeze,
            "native_lanes": s.LANES,
            "tf32": False,
            "seconds": time.monotonic() - t,
            "gpu": torch.cuda.get_device_name(),
            "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(),
            "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        },
        ["records.jsonl", "summary.json"],
    )


if __name__ == "__main__":
    main()
