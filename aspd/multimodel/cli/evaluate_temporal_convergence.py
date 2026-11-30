"""Localize and intervene on month-identity signals in Experiment B."""

from __future__ import annotations

import argparse
import calendar
import hashlib
import json
import random
import resource
import time
from collections import Counter, defaultdict
from contextlib import ExitStack
from datetime import date
from pathlib import Path

import numpy as np
import torch

from aspd.multimodel.cli.evaluate_temporal_format import (
    hidden,
    jsonl,
    replace_hidden,
    seal,
    sealed,
)
from aspd.multimodel.cli.prepare_aspd_v3_induction import _write_jsonl
from aspd.multimodel.cli.prepare_aspd_v3_negation import load_tokenizer_contract, read_contract
from aspd.multimodel.cli.trace_temporal_month import select_rows
from aspd.multimodel.posthoc.artifacts import sha256_file, write_json
from aspd.multimodel.v3.alignment import align_canonical_text
from aspd.multimodel.v3.induction import MODEL_ORDER
from aspd.multimodel.v3.models import load_frozen_v3_model
from aspd.multimodel.v3.temporal_attention_edges import AttentionSlice
from aspd.multimodel.v3.temporal_format import format_date, paired_ci
from aspd.multimodel.v3.temporal_receiver_paths import replay_receiver_layer

DATASET = "temporal-experiment-b-convergence-v1"
SEED = 737019
HEADS = {"gemma": (22, 1), "smol": (21, 2), "granite": (33, 27)}
FORMATS = ("day_first", "iso")
READOUTS = (
    "v_input",
    "value",
    "message",
    "query_before",
    "attention_write",
    "mlp_input",
    "mlp_write",
    "query_after",
)
# Operational pilot thresholds, fixed before either split is scored.
MIN_INTERNAL_FRACTION = 0.10
MIN_WITNESS_FAMILIES = 20
ARMS = (
    "identity",
    "within_same",
    "cross_same",
    "within_changed",
    "cross_changed",
    "field",
    "lexical_or_numeric",
    "day_number",
    "matched_norm",
)


def family_record(
    group, split, role, fmt, label, foil, lead, expression, target, query, answer_style
):
    offset = (
        (8 if role == "day_number" else 5)
        if fmt == "iso" and role != "code"
        else expression.index(target)
    )
    if expression[offset : offset + len(target)] != target:
        raise ValueError(f"marked span mismatch in {expression!r}")
    start = len(lead) + offset
    end = start + len(target)
    prompt = lead + expression + "\n" + query + "\nAnswer:"
    answer = lambda m: calendar.month_name[m] if answer_style == "text" else f"{m:02d}"  # noqa: E731
    return {
        "id": f"{group}/{role}/{fmt}/{label}",
        "group": group,
        "split": split,
        "format": fmt,
        "role": role,
        "label": label,
        "foil": foil,
        "prompt": prompt,
        "answer_style": answer_style,
        "answers": [answer(label), answer(foil)],
        "span": (start, end),
        "boundaries": {
            "month_end": end,
            "date_completion": len(lead + expression),
            "query": len(prompt),
        },
    }


def render(group, split, values, lead, query, alternate):
    for i, d in enumerate(values):
        foil = values[1 - i].month
        for fmt in FORMATS:
            target = calendar.month_name[d.month] if fmt == "day_first" else f"{d.month:02d}"
            year, month, day = d.year, d.month, d.day
            # Keep the same month while changing both visible fields overall.
            alternate_date = d.replace(year=year + 110, day=(day + 8) % 28 + 1)
            if alternate_date.day == month:
                alternate_date = alternate_date.replace(day=28)
            for role, rendered, prefix, ask, style in (
                ("date", d, lead, query, "text"),
                ("same", d, alternate, query, "text"),
                ("field", alternate_date, lead, query, "text"),
                (
                    "numeric_answer",
                    d,
                    lead,
                    "Give the date's month as a two-digit number.",
                    "number",
                ),
            ):
                yield family_record(
                    group,
                    split,
                    role,
                    fmt,
                    month,
                    foil,
                    prefix,
                    format_date(rendered, fmt),
                    target,
                    ask,
                    style,
                )
            if fmt == "iso":
                other_month = 6 if month != 6 else 7
                expr = f"{year:04d}-{other_month:02d}-{month:02d}"
                # The same digit string occurs as a day, independently of its month use.
                yield family_record(
                    group, split, "day_number", fmt, month, foil, lead, expr, target, query, "text"
                )
            yield family_record(
                group,
                split,
                "code",
                fmt,
                month,
                foil,
                "The product identifier is ",
                target,
                target,
                query,
                "text",
            )
        if d.month == 3:
            yield family_record(
                group,
                split,
                "verb",
                "day_first",
                3,
                foil,
                "At a parade, soldiers are instructed to ",
                "march in line.",
                "march",
                query,
                "text",
            )


def core_families(prior, historical):
    groups, previous = select_rows(prior, "discovery")
    audit = defaultdict(dict)
    for r in previous:
        if r["suffix"] == -1:
            audit[r["group"]][r["cell"]] = r
    prior_dates = {
        r["date"] for split in ("discovery", "heldout") for r in jsonl(prior / f"{split}.jsonl")
    }
    prior_dates.update(
        r["example"]["metadata"]["date"]
        for split in ("discovery", "heldout")
        for r in jsonl(historical / f"{split}.jsonl")
        if r["example"]["family"] == "format"
    )
    for i, key in enumerate(groups):
        cells = audit[key]
        a, c = (date.fromisoformat(cells[k]["date"]) for k in ("A", "C"))
        start = cells["A"]["boundaries"]["date_completion"] - len(format_date(a, "day_first"))
        lead, query = cells["A"]["prompt"][:start], cells["A"]["prompt"].split("\n")[-2]
        # Old dates and original question comprise the exploratory set.
        yield (
            f"discovery/{i:02d}",
            "discovery",
            (a, c),
            lead,
            query,
            "The document dates the event to ",
        )
    rng = random.Random(SEED)
    positions = (
        (
            "The incident register dates the event to ",
            "Which month is stated for the event?",
            "The case file dates the event to ",
        ),
        (
            "The ticket's transaction date is ",
            "Name the month on the ticket.",
            "The ticket lists a transaction date of ",
        ),
        (
            "The accession record gives the date as ",
            "What is the month in the accession record?",
            "The accession date reads ",
        ),
        (
            "The report records a visit on ",
            "Which month was the visit recorded in?",
            "A recorded visit took place on ",
        ),
    )
    for i in range(24):
        a = 1 + i % 12
        b = 1 + (i % 12 + (5 if i < 12 else 7)) % 12
        while True:
            day = rng.choice([d for d in range(13, 29) if d not in (a, b)])
            year = rng.randrange(2070, 2100)
            ds = (date(year, a, day), date(year, b, day))
            if not ({x.isoformat() for x in ds} & prior_dates):
                break
        prior_dates.update(x.isoformat() for x in ds)
        yield f"heldout/{i:02d}", "heldout", ds, *positions[(i // 3) % len(positions)]


def encode(record, tokenizers, *, dataset=DATASET):
    result = align_canonical_text(
        record["prompt"],
        document_id=record["id"],
        source_group=dataset + "/" + record["split"],
        tokenizers=tokenizers,
        model_order=MODEL_ORDER,
        max_length=192,
    )
    by_boundary = {a.character_boundary: a for a in result.anchors}
    aligned = {
        role: by_boundary[char].anchor_id
        for role, char in record["boundaries"].items()
        if char in by_boundary
    }
    models = {}
    for model in MODEL_ORDER:
        tok = tokenizers[model]
        prompt = record["prompt"]
        native = tok(prompt, add_special_tokens=True, return_offsets_mapping=True)
        ids = native["input_ids"]
        a, b = record["span"]
        marked = [
            i for i, (x, y) in enumerate(native["offset_mapping"]) if x < b and y > a and x < y
        ]
        if not marked or ids != list(result.tokenized[model].input_ids):
            raise ValueError("missing or mismatched native span")
        positions = {
            key: by_boundary[char].positions[model].token_index
            for key, char in record["boundaries"].items()
            if char in by_boundary
        }
        if (
            "query" not in positions
            or positions["query"] != len(ids) - 1
            or ("month_end" in positions and positions["month_end"] != marked[-1])
        ):
            raise ValueError("target span and canonical anchors disagree")
        answer_ids = []
        for value in record["answers"]:
            complete = tok(prompt + " " + value, add_special_tokens=True)["input_ids"]
            if complete[: len(ids)] != ids or len(complete) <= len(ids):
                raise ValueError("answer changed prompt tokenization")
            answer_ids.append(complete[len(ids) :])
        models[model] = {
            "ids": ids,
            "source": marked,
            "positions": positions,
            "answers": answer_ids,
        }
    return {**record, "anchors": aligned, "models": models}


def prepare(args, tokenizers, ref):
    old, old_sha = sealed(args.prior)
    historical, hist_sha = sealed(args.historical, "PREPARED")
    if (
        not old["checkpointSha256"]
        == historical["checkpointSha256"]
        == ref["checkpoint_manifest_sha256"]
    ):
        raise ValueError("previous Experiment B assets use a different checkpoint")
    splits = defaultdict(list)
    for group, split, ds, lead, query, alt in core_families(args.prior, args.historical):
        splits[split].extend(
            encode(r, tokenizers) for r in render(group, split, ds, lead, query, alt)
        )
    args.output.mkdir(exist_ok=False)
    for split, rows in splits.items():
        _write_jsonl(args.output / f"{split}.jsonl", rows)
    write_json(
        args.output / "design.json",
        {
            "head": HEADS,
            "seed": SEED,
            "arms": ARMS,
            "min_fraction": MIN_INTERNAL_FRACTION,
            "min_families": MIN_WITNESS_FAMILIES,
            "groups": {s: len({r["group"] for r in rows}) for s, rows in splits.items()},
            "anchors": {
                s: dict(Counter(k for r in rows for k in r["anchors"]))
                for s, rows in splits.items()
            },
        },
    )
    seal(
        args.output,
        {
            "dataset": DATASET,
            "previousSha256": old_sha,
            "historicalSha256": hist_sha,
            "checkpointSha256": old["checkpointSha256"],
            "models": old["models"],
            "convergenceDriverSha256": sha256_file(Path(__file__)),
        },
        ["design.json", "discovery.jsonl", "heldout.jsonl"],
    )


def value_message(weights, values):
    if weights.ndim != 1 or values.shape[0] != len(weights):
        raise ValueError("weights and native month span mismatch")
    return weights.float() @ values.float()


@torch.no_grad()
def capture(unit, rec, layer, head, device):
    """Collect exact span states and the previously confirmed native receiver."""
    ids, source, pos = rec["ids"], rec["source"], rec["positions"]
    q = pos["query"]
    states, ret = [], {}
    block = unit.text_backbone.layers[layer]
    attn = block.self_attn

    def residual(_block, _inp, out):
        x = hidden(out)[0]
        states.append(
            torch.stack(
                (x[source[-1]], x[source].mean(0), x[pos.get("date_completion", source[-1])], x[q])
            )
        )

    def value(_m, inp, out):
        ret["v_input"] = inp[0][0, source].clone()
        ret["value_full"] = out[0].reshape(len(ids), -1, attn.head_dim).transpose(0, 1)

    def context(_m, inp):
        ret["head_full"] = inp[0][0].reshape(len(ids), -1, attn.head_dim)

    def receiver(_m, inp):
        ret["query_before"] = inp[0][0, q].clone()

    def write(name, pre=False):
        def read(_m, inp, out=None):
            ret[name] = (inp[0] if pre else out)[0, q].clone()

        return read

    with ExitStack() as scope:
        handles = [b.register_forward_hook(residual) for b in unit.text_backbone.layers]
        handles.extend(
            (
                block.register_forward_pre_hook(receiver),
                attn.v_proj.register_forward_hook(value),
                attn.o_proj.register_forward_pre_hook(context),
                attn.o_proj.register_forward_hook(write("attention_write")),
                attn.register_forward_hook(lambda m, a, y: ret.update(weights=y[1][0])),
                block.mlp.gate_proj.register_forward_pre_hook(write("mlp_input", True)),
                block.mlp.register_forward_hook(write("mlp_write")),
            )
        )
        for h in handles:
            scope.callback(h.remove)
        logits = (
            unit.forward_model(
                input_ids=torch.tensor([ids], device=device),
                use_cache=False,
                output_attentions=True,
                logits_to_keep=1,
                return_dict=True,
            )
            .logits[0, -1]
            .float()
        )
    s = AttentionSlice(ret.pop("weights"), ret.pop("value_full"), ret.pop("head_full"))
    # Match the native GEMM shape on FP32, then audit the actual O input.
    residual_error = float((s.reconstructed() - s.head_output).abs().max())
    scale = max(1.0, float(s.head_output.abs().max()))
    if not np.isfinite(residual_error) or residual_error > 2e-5 * scale:
        raise ValueError(f"native attention reconstruction exceeds FP32 floor: {residual_error}")
    kv = head // (s.weights.shape[0] // s.values.shape[0])
    ret.update(
        value=s.values[kv, source],
        message=value_message(s.weights[head, q, source], s.values[kv, source]),
        mass=s.weights[head, q, source],
        head=s.head_output[q, head],
        query_after=states[layer][3],
        states=torch.stack(states),
    )
    return {k: v.cpu() for k, v in ret.items()}, logits.cpu(), residual_error


def directional_data(cases, measured, key):
    grouped = defaultdict(dict)
    for r in cases:
        if r["role"] == "date":
            grouped[r["group"]][r["format"], r["label"]] = (r, measured[r["id"]][key])
    return grouped


def flat_readout(vals, key):
    if key in ("v_input", "value"):
        return vals.mean(0).numpy()
    return vals.numpy()


def positions_profile(cases, measure):
    keys = ("states",) + READOUTS
    profiles = {}
    for key in keys:
        rows = []
        for grp in directional_data(cases, measure, key).values():
            a, b = sorted(x for f, x in grp if f == "day_first")

            def array(f, k, grp=grp, key=key):
                return flat_readout(grp[f, k][1], key)

            da = array("day_first", b) - array("day_first", a)
            db = array("iso", b) - array("iso", a)
            rho = (da * db).sum(-1) / (
                np.linalg.norm(da, axis=-1) * np.linalg.norm(db, axis=-1) + 1e-12
            )
            # Format shift at fixed date, relative to the same-family month separation.
            fmt = (
                np.linalg.norm(array("day_first", a) - array("iso", a), axis=-1)
                + np.linalg.norm(array("day_first", b) - array("iso", b), axis=-1)
            ) / 2
            sep = (np.linalg.norm(da, axis=-1) + np.linalg.norm(db, axis=-1)) / 2
            rows.append((rho, fmt / (sep + 1e-12)))
        profiles[key] = {
            "month_direction_cos": np.mean([r[0] for r in rows], axis=0).tolist(),
            "format_shift_over_month_separation": np.mean([r[1] for r in rows], axis=0).tolist(),
            "families": len(rows),
        }
    return profiles


def select_layers(profile, retrieval_layer):
    cos = np.asarray(profile["states"]["month_direction_cos"])
    candidates = [
        int(x) for x in np.argsort(-cos[1 : retrieval_layer - 1, 1], kind="stable")[:2] + 1
    ]
    # Also include a near-input negative site and the immediate source state available to V.
    return sorted(set([0, retrieval_layer - 1, *candidates]))


def build_plan(cases, measure, profile, layer):
    """Learn only a shared 4D orthogonal span from discovery month contrasts."""
    subspaces = {}
    selected = select_layers(profile, layer)
    grouped = directional_data(cases, measure, "states")
    for j in selected:
        diffs = []
        for grp in grouped.values():
            a, b = sorted(x for f, x in grp if f == "day_first")
            d = [(grp[f, b][1][j, 1] - grp[f, a][1][j, 1]).numpy() for f in FORMATS]
            diffs.append(sum(x / (np.linalg.norm(x) + 1e-12) for x in d) / 2)
        _, _, v = np.linalg.svd(np.stack(diffs), full_matrices=False)
        subspaces[str(j)] = v[:4].tolist()
    return {"layers": selected, "subspaces": subspaces}


def projection(x, basis):
    return (x @ basis.T) @ basis if basis is not None else x


@torch.no_grad()
def corridor(unit, rec, site, target, head, edits, device, *, last_only=False):
    """Clamp off-span residuals after every block and capture native V before query routing.

    This is a token-state boundary. Attention and normalization inside the source corridor
    recompute together. The last isolated message is built separately with clean routing.
    """
    ids, src = rec["ids"], rec["source"]
    block = unit.text_backbone.layers[target]
    n = len(edits)
    mask = torch.ones(len(ids), dtype=torch.bool, device=device)
    mask[src] = False
    values = {}

    def propagate(j):
        def hook(_b, _args, out):
            clean = hidden(out)
            x = clean.clone()
            if j == site:
                if not torch.equal(x, x[:1].expand_as(x)):
                    raise ValueError("incoming clean rows differ before the site patch")
                x[1:, src[-1:] if last_only else src] += edits[:, None, :]
            x[1:, mask] = x[0, mask]
            if not torch.equal(x[:, mask], x[:1, mask].expand_as(x[:, mask])):
                raise ValueError("off-span clamp did not preserve the external states")
            values.setdefault("states", []).append(x[:, src].mean(1).cpu())
            return replace_hidden(out, x)

        return hook

    class Reached(Exception):
        pass

    def v_capture(_m, _args, out):
        v = out.reshape(n + 1, len(ids), -1, block.self_attn.head_dim)
        kv = head // (block.self_attn.config.num_attention_heads // v.shape[-2])
        if not torch.allclose(v[:, mask], v[:1, mask].expand_as(v[:, mask]), rtol=1e-5, atol=1e-6):
            raise ValueError("outside-source V values changed before routing")
        values["v"] = v[:, src, kv].cpu()
        raise Reached

    with ExitStack() as scope:
        for j in range(site, target):
            scope.callback(unit.text_backbone.layers[j].register_forward_hook(propagate(j)).remove)
        scope.callback(block.self_attn.v_proj.register_forward_hook(v_capture).remove)
        try:
            unit.forward_model(
                input_ids=torch.tensor([ids], device=device).expand(n + 1, -1).contiguous(),
                use_cache=False,
                return_dict=True,
                logits_to_keep=1,
            )
        except Reached:
            pass
        else:
            raise RuntimeError("missing target value projection")
    return values["v"], values["states"]


def arm_donors(row, index, get):
    f, g = row["format"], ("iso" if row["format"] == "day_first" else "day_first")
    m, b = row["label"], row["foil"]

    def d(role, fmt, k):
        return get(index[role, fmt, k])

    arrays = {
        "identity": torch.zeros_like(get(row)),
        "within_same": d("same", f, m) - d("date", f, m),
        "cross_same": d("same", g, m) - d("date", g, m),
        "within_changed": d("date", f, b) - d("date", f, m),
        "cross_changed": d("date", g, b) - d("date", g, m),
        "field": d("field", f, m) - d("date", f, m),
        "lexical_or_numeric": d("code", f, b) - d("code", f, m),
        "day_number": d("day_number", "iso", b) - d("day_number", "iso", m),
    }
    seed = int(hashlib.sha256(row["id"].encode()).hexdigest()[:12], 16)
    r = torch.randn(arrays["cross_changed"].shape, generator=torch.Generator().manual_seed(seed))
    arrays["matched_norm"] = r * (arrays["cross_changed"].norm() / r.norm())
    return arrays


def fraction(delta, axis):
    denom = float(axis.square().sum())
    return float(delta @ axis) / denom if denom > 1e-12 else None


def evaluate_arms(unit, cases, measure, plan, layer, head, device):
    per_group = defaultdict(dict)
    for row in cases:
        per_group[row["group"]][row["role"], row["format"], row["label"]] = row
    for row in cases:
        if row["role"] != "date":
            continue
        rid, row_fmt = row["id"], row["format"]
        rec = row["models"][unit.key]
        index = per_group[row["group"]]
        base = measure[rid]
        foil = index["date", row_fmt, row["foil"]]
        other = measure[foil["id"]]
        # Natural within-format month change fixes the direction of each internal readout.
        axis_msg = other["message"] * (base["mass"].sum() / other["mass"].sum()) - base["message"]
        axis_o = other["attention_write"] - base["attention_write"]
        axis_mlp = other["mlp_write"] - base["mlp_write"]
        trials = []
        for site in plan["layers"]:
            for kind in ("span", "last", "semantic4"):
                point = 0 if kind == "last" else 1
                raw = arm_donors(
                    row,
                    index,
                    lambda r, site=site, point=point: measure[r["id"]]["states"][site, point],
                )
                basis = torch.tensor(plan["subspaces"][str(site)]) if kind == "semantic4" else None
                edits = torch.stack([projection(raw[a], basis) for a in ARMS])
                if basis is not None:
                    edits[-1] *= edits[ARMS.index("cross_changed")].norm() / edits[
                        -1
                    ].norm().clamp_min(1e-12)
                late, states = corridor(
                    unit, rec, site, layer, head, edits.to(device), device, last_only=kind == "last"
                )
                identity_error = float((late[0] - late[1]).abs().max())
                if identity_error > 1e-5:
                    raise ValueError(
                        f"FP32 identical source corridor rows differ: {identity_error}"
                    )
                d = late[1:] - late[0]
                msg = d.transpose(1, 2) @ base["mass"]
                # Restore first/last source value independently. For single-token spans this is the same arm.
                restore_last = (
                    (d[:, :-1].transpose(1, 2) @ base["mass"][:-1])
                    if d.shape[1] > 1
                    else torch.zeros_like(msg)
                )
                trials.append(
                    (
                        site,
                        kind,
                        msg,
                        restore_last,
                        identity_error,
                        edits.norm(dim=-1),
                        float((late[0] - base["value"]).abs().max()),
                        [float((x[1 + ARMS.index("cross_changed")] - x[0]).norm()) for x in states],
                    )
                )
        direct = arm_donors(
            row,
            index,
            lambda r: measure[r["id"]]["message"] / measure[r["id"]]["mass"].sum().clamp_min(1e-12),
        )
        direct = torch.stack([direct[a] * base["mass"].sum() for a in ARMS])
        trials.append(
            (layer, "message", direct, torch.zeros_like(direct), 0.0, direct.norm(dim=-1), 0.0, [])
        )
        for site, kind, msg, restore, identity, error_norm, backend_error, propagation in trials:
            no_arm = torch.zeros_like(msg[0])
            block = replay_receiver_layer(
                unit,
                rec["ids"],
                layer,
                head,
                rec["positions"]["query"],
                list(
                    torch.cat((msg, restore[ARMS.index("cross_changed")][None], no_arm[None])).to(
                        device
                    )
                ),
                device=device,
                use_deltas=True,
            )
            mlp = (block["mlp_write_before"][1:] - block["mlp_write_before"][0]).cpu()
            attn = (block["attention_write"][1:] - block["attention_write"][0]).cpu()
            receiver_floor = max(float(mlp[0].norm()), float(mlp[len(ARMS) + 1].norm()))
            if receiver_floor > 1e-5:
                raise ValueError(f"isolated receiver identity noise {receiver_floor}")
            for i, a in enumerate(ARMS):
                yield {
                    "example": rid,
                    "group": row["group"],
                    "format": row_fmt,
                    "month": row["label"],
                    "foil": row["foil"],
                    "source_tokens": rec["source"],
                    "query": rec["positions"]["query"],
                    "anchors": row["anchors"],
                    "source_layer": site,
                    "mode": kind,
                    "arm": a,
                    "input_norm": float(error_norm[i]),
                    "message_norm": float(msg[i].norm()),
                    "message_fraction": fraction(msg[i], axis_msg),
                    "o_fraction": fraction(attn[i], axis_o),
                    "mlp_fraction": fraction(mlp[i], axis_mlp),
                    "mlp_norm": float(mlp[i].norm()),
                    "same_batch_v_identity_floor": identity,
                    "capture_batch_v_difference": backend_error,
                    "receiver_identity_floor": receiver_floor,
                    "restored_last_message_fraction": fraction(restore[i], axis_msg),
                    "restored_last_mlp_fraction": fraction(mlp[len(ARMS)], axis_mlp)
                    if a == "cross_changed"
                    else None,
                    "source_propagation_l2": propagation if a == "cross_changed" else [],
                    "restored_whole_message_fraction": 0.0,
                }


@torch.no_grad()
def score(unit, record, device):
    ids = record["ids"]
    scores = []
    for answer in record["answers"]:
        z = (
            unit.forward_model(
                input_ids=torch.tensor([ids + answer[:-1]], device=device),
                use_cache=False,
                logits_to_keep=len(answer),
                return_dict=True,
            )
            .logits[0]
            .float()
        )
        scores.append(float(z.log_softmax(-1)[range(len(answer)), answer].sum()))
    return scores[0] - scores[1]


def summarize(rows):
    results = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        results[r["source_layer"], r["mode"], r["format"]][r["group"], r["example"]][r["arm"]] = r
    for key, inputs in sorted(results.items()):
        report = {}
        for readout in ("message_fraction", "mlp_fraction", "o_fraction", "mlp_norm"):
            stats = defaultdict(lambda: defaultdict(list))
            for (group, _), arms in inputs.items():
                x = arms["cross_changed"][readout]
                for arm, r in arms.items():
                    y = r[readout]
                    if y is not None:
                        stats[arm][group].append(y)
                    if x is not None and y is not None and arm != "cross_changed":
                        stats["cross_changed_minus_" + arm][group].append(x - y)
            report[readout] = {
                arm: paired_ci([np.mean(v) for v in grp.values()]) for arm, grp in stats.items()
            }
        yield {
            "source_layer": key[0],
            "mode": key[1],
            "format": key[2],
            "comparisons": report,
            "max_identity_floor": max(
                r["receiver_identity_floor"] for arms in inputs.values() for r in arms.values()
            ),
            "max_capture_batch_difference": max(
                r["capture_batch_v_difference"] for arms in inputs.values() for r in arms.values()
            ),
        }


def run(args, registry, ref):
    began = time.monotonic()
    prep, digest = sealed(args.prepared)
    if prep["dataset"] != DATASET or prep["checkpointSha256"] != ref["checkpoint_manifest_sha256"]:
        raise ValueError("prepared convergence data has different checkpoint provenance")
    layer, head = HEADS[args.model]
    prior_sha = None
    if args.split == "heldout":
        meta, prior_sha = sealed(args.plan)
        if (meta["preparedSha"], meta["model"], meta["split"]) != (digest, args.model, "discovery"):
            raise ValueError(
                "heldout requires sealed discovery from the same model and preparation"
            )
        plan = json.loads((args.plan / "plan.json").read_text())
    elif args.plan is not None:
        raise ValueError("discovery cannot use a selected plan")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    unit = load_frozen_v3_model(registry[args.model], args.device, local_files_only=True)
    native = prep["models"][args.model]
    if (
        unit.provenance["revision"] != native["revision"]
        or unit.provenance["tokenizer_revision"] != native["tokenizer_revision"]
    ):
        raise ValueError("native model revision differs")
    unit.forward_model.float().config._attn_implementation = "eager"
    cases = list(jsonl(args.prepared / f"{args.split}.jsonl"))
    measure, task = [], []
    max_error = 0.0
    for row in cases:
        rec = row["models"][args.model]
        captured, logits, error = capture(unit, rec, layer, head, args.device)
        max_error = max(error, max_error)
        if row["role"] in ("date", "numeric_answer"):
            margin = (
                float(logits[rec["answers"][0][0]] - logits[rec["answers"][1][0]])
                if (all(len(a) == 1 for a in rec["answers"]))
                else score(unit, rec, args.device)
            )
            task.append(
                {
                    "example": row["id"],
                    "group": row["group"],
                    "format": row["format"],
                    "style": row["answer_style"],
                    "correct": margin > 0,
                    "margin": margin,
                    "answer_ids": rec["answers"],
                }
            )
        measure.append(captured)
    measure = {r["id"]: m for r, m in zip(cases, measure, strict=True)}
    profile = positions_profile(cases, measure)
    if args.split == "discovery":
        plan = build_plan(cases, measure, profile, layer)
    print("Captured", len(cases), "planned source layers", plan["layers"], flush=True)
    results = list(evaluate_arms(unit, cases, measure, plan, layer, head, args.device))
    print("Completed", len(results), "receiver readouts", flush=True)
    args.output.mkdir(exist_ok=False)
    write_json(args.output / "profile.json", profile)
    write_json(args.output / "plan.json", plan)
    _write_jsonl(args.output / "behavior.jsonl", task)
    _write_jsonl(args.output / "interventions.jsonl", results)
    write_json(args.output / "summary.json", list(summarize(results)))
    # Save raw FP32 internal vectors for hypothesis checks without inference.
    arrays = {"examples": np.asarray([r["id"] for r in cases])}
    for k in ("states", "message", "attention_write", "mlp_input", "mlp_write"):
        arrays[k] = np.stack([measure[r["id"]][k].numpy() for r in cases])
    for k in ("v_input", "value"):
        n = max(len(measure[r["id"]][k]) for r in cases)
        arrays[k] = np.stack(
            [
                np.pad(
                    measure[r["id"]][k].numpy(),
                    ((0, n - len(r["models"][args.model]["source"])), (0, 0)),
                )
                for r in cases
            ]
        )
    np.savez_compressed(args.output / "vectors.npz", **arrays)
    seal(
        args.output,
        {
            "dataset": DATASET,
            "model": args.model,
            "split": args.split,
            "preparedSha": digest,
            "cleanDtype": "float32 widened frozen weights, TF32 disabled",
            "discoverySha": prior_sha,
            "native": [layer, head],
            "checkpointSha256": prep["checkpointSha256"],
            "native_attention_max_abs_error": max_error,
            "seconds": time.monotonic() - began,
            "rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "gpu_reserved_bytes": torch.cuda.max_memory_reserved(),
            "driverSha256": sha256_file(Path(__file__)),
        },
        [
            "profile.json",
            "plan.json",
            "behavior.jsonl",
            "interventions.jsonl",
            "summary.json",
            "vectors.npz",
        ],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "run"))
    for f in ("config", "output"):
        p.add_argument("--" + f, type=Path, required=True)
    for f in ("prepared", "prior", "historical", "plan"):
        p.add_argument("--" + f, type=Path)
    p.add_argument("--model", choices=MODEL_ORDER)
    p.add_argument("--split", choices=("discovery", "heldout"), default="discovery")
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    _, ref = read_contract(args.config)
    registry, tokenizers = load_tokenizer_contract(ref)
    if args.stage == "prepare":
        prepare(args, tokenizers, ref)
    else:
        run(args, registry, ref)


if __name__ == "__main__":
    main()
