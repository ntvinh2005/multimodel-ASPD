"""Shared preparation, scoring, and receiver-local diagnostics for T1 and T2."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import torch

from aspd.multimodel.v3.alignment import align_canonical_text
from aspd.multimodel.v3.induction import MODEL_ORDER

CHECKPOINT = "735cd57374090db7c0145315d01d9f447799a77a37941d66e4bbeafa412b4969"
SPLITS = ("discovery", "heldout")
SCORE_MODES = ("literal", "forced")


@dataclass(frozen=True)
class Context:
    text: str
    spans: dict[str, tuple[int, int]]

    def __post_init__(self):
        if not self.text or any(not 0 <= a < b <= len(self.text) for a, b in self.spans.values()):
            raise ValueError("invalid context or source coordinates")


def cases(
    experiment,
    split,
    family,
    variant,
    context,
    operation,
    question,
    answer,
    foil,
    metadata,
    *,
    reverse,
):
    """Keep the statement identical and inventory every scoring and order arm."""
    if answer == foil:
        raise ValueError("answer and foil must be distinct")
    answers = [answer, foil]
    for mode, order in (("literal", 0), ("forced", 0), ("forced", 1)):
        swapped = bool(order ^ reverse)
        choices = answers[::-1] if swapped else answers
        correct = int(swapped)
        prompt = f"{context.text}\n{question}"
        scored = choices
        if mode == "forced":
            prompt += f"\nA. {choices[0]}\nB. {choices[1]}\nRespond with A or B."
            scored = ["A", "B"]
        prompt += "\nAnswer:"
        yield {
            "id": f"{experiment}/{split}/{family}/{variant}/{operation}/{mode}/{order}",
            "experiment": experiment,
            "split": split,
            "family": family,
            "variant": variant,
            "operation": operation,
            "mode": mode,
            "order": order,
            "options": choices,
            "correct_index": correct,
            "answer": answer,
            "foil": foil,
            "scored": scored,
            "prefix": context.text,
            "spans": context.spans,
            "prompt": prompt,
            "metadata": metadata,
        }


def prepare_case(row, tokenizers):
    prompt = row["prompt"]
    aligned = align_canonical_text(
        prompt,
        document_id=row["id"],
        source_group=f"{row['experiment']}/{row['split']}",
        tokenizers=tokenizers,
        model_order=MODEL_ORDER,
        max_length=192,
    )
    points = {a.character_boundary: a for a in aligned.anchors}
    source, query = points.get(len(row["prefix"])), points.get(len(prompt))
    if source is None or query is None:
        raise ValueError(f"nonaligned source or query for {row['id']}")
    native = {}
    for model in MODEL_ORDER:
        tok = tokenizers[model]
        encoded = tok(prompt, add_special_tokens=True, return_offsets_mapping=True)
        ids = encoded["input_ids"]
        sp = source.positions[model].token_index
        qp = query.positions[model].token_index
        if list(aligned.tokenized[model].input_ids) != ids or qp != len(ids) - 1:
            raise ValueError("native prompt coordinates differ from canonical alignment")
        if tok(row["prefix"], add_special_tokens=True)["input_ids"] != ids[: sp + 1]:
            raise ValueError(
                f"native source prefix changed before question for {row['id']}/{model}"
            )
        tokens = {}
        for role, (begin, end) in row["spans"].items():
            indices = [
                i
                for i, (a, b) in enumerate(encoded["offset_mapping"])
                if a < b and a < end and b > begin
            ]
            if not indices or max(indices) > sp:
                raise ValueError(f"invalid native span {role} in {row['id']}/{model}")
            a = points.get(end)
            tokens[role] = {
                "indices": indices,
                "ids": [ids[i] for i in indices],
                "aligned_end_anchor": a.anchor_id if a is not None else None,
            }
        answers = []
        for answer in row["scored"]:
            complete = tok(prompt + " " + answer, add_special_tokens=True)["input_ids"]
            if complete[: len(ids)] != ids or len(complete) <= len(ids) or len(complete) > 192:
                raise ValueError(f"answer continuation differs for {row['id']}/{model}")
            answers.append(complete[len(ids) :])
        a, b = answers
        if a[: len(b)] == b or b[: len(a)] == a:
            raise ValueError(
                f"answer candidates share a strict token prefix for {row['id']}/{model}"
            )
        native[model] = {
            "ids": ids,
            "spans": tokens,
            "prefix_last": sp,
            "query": qp,
            "answers": answers,
        }
    return {
        **row,
        "prefix_anchor": source.anchor_id,
        "query_anchor": query.anchor_id,
        "models": native,
    }


def audit_prepared(rows):
    seen = set()
    by_prefix = {}
    counts = Counter()
    unequal = Counter()
    positions = Counter()
    for row in rows:
        if row["id"] in seen:
            raise ValueError(f"duplicate prepared case {row['id']}")
        seen.add(row["id"])
        key = row["split"], row["family"], row["variant"]
        prefixes = {m: r["ids"][: r["prefix_last"] + 1] for m, r in row["models"].items()}
        if by_prefix.setdefault(key, prefixes) != prefixes:
            raise ValueError(f"future query changed native source tokens for {key}")
        counts[row["split"], row["operation"], row["mode"]] += 1
        positions[row["split"], row["mode"], row["correct_index"]] += 1
        for m, r in row["models"].items():
            if len(r["answers"][0]) != len(r["answers"][1]):
                unequal[row["split"], row["mode"], m] += 1
    return {
        "question_independent_prefixes": len(by_prefix),
        "counts": [
            {"split": s, "operation": t, "mode": m, "count": n}
            for (s, t, m), n in sorted(counts.items())
        ],
        "answer_order": [
            {"split": s, "mode": m, "index": i, "count": n}
            for (s, m, i), n in sorted(positions.items())
        ],
        "unequal_answer_tokens": [
            {"split": s, "mode": mode, "model": m, "count": n}
            for (s, mode, m), n in sorted(unequal.items())
        ],
    }


def sequence_log_probability(logits, answer):
    tokens = torch.as_tensor(answer, device=logits.device)
    if logits.ndim != 2 or logits.shape[0] != len(answer) or not len(answer):
        raise ValueError("score requires one row of logits per answer token")
    return float(logits.float().log_softmax(-1).gather(1, tokens[:, None]).sum())


def paired_bootstrap(values, *, resamples=2000):
    """Average within each independent family before resampling."""
    by_family = defaultdict(list)
    for family, v in values:
        if np.isfinite(v):
            by_family[family].append(v)
    a = np.asarray([np.mean(x) for _, x in sorted(by_family.items())])
    if not a.size:
        return {"n": 0, "mean": None, "ci95": None}
    draw = np.random.default_rng(61036).choice(a, size=(resamples, len(a))).mean(1)
    return {
        "n": len(a),
        "mean": float(a.mean()),
        "ci95": np.quantile(draw, [0.025, 0.975]).tolist(),
    }


def contrast_projection(observed, clean, counterfactual, *, noise_floor):
    effect, axis = (
        np.asarray(observed, dtype=np.float64) - clean,
        np.asarray(counterfactual, dtype=np.float64) - clean,
    )
    if (
        effect.ndim != 1
        or effect.shape != axis.shape
        or not np.isfinite([effect, axis]).all()
        or noise_floor < 0
    ):
        raise ValueError("invalid receiver comparison")
    length = np.linalg.norm(axis)
    if length <= noise_floor:
        return None
    coeff = float(effect @ axis / length**2)
    return {
        "signed_fraction": coeff,
        "displacement": float(np.linalg.norm(effect)),
        "off_axis_l2": float(np.linalg.norm(effect - coeff * axis)),
        "above_noise": bool(np.linalg.norm(effect) > noise_floor),
    }


@dataclass(frozen=True)
class ValueEdit:
    head: int
    source: tuple[int, ...]
    replacement: torch.Tensor


def operand_message_arms(attention, receiver, reference, offset):
    """Build a fixed-Q/K 2×2 intervention with separately restorable messages."""
    if set(reference.source) & set(offset.source):
        raise ValueError("operand source spans overlap")
    for edit in (reference, offset):
        if not 0 <= edit.head < attention.weights.shape[0]:
            raise ValueError("head index outside native layout")
    width = attention.head_output.shape[-1]
    heads = attention.head_output.shape[-2]
    clean = attention.head_output[receiver].float()
    deltas = []
    for edit in (reference, offset):
        same, _, _ = attention.message(edit.head, receiver, edit.source)
        if edit.replacement.shape != (width,) or not torch.isfinite(edit.replacement).all():
            raise ValueError("replacement must be one finite native value message")
        delta = torch.zeros_like(clean)
        delta[edit.head] = edit.replacement - same
        deltas.append(delta.reshape(heads, width))
    left, right = deltas
    return {
        "clean": clean,
        "reference_only": clean + left,
        "offset_only": clean + right,
        "joint": clean + left + right,
        "restore_reference": clean + right,
        "restore_offset": clean + left,
    }


def validate_families(prepared, group_signatures):
    """Family keys and declared semantic combinations must be independent across splits."""
    splits = {row["family"]: row["split"] for row in prepared}
    if any(splits[row["family"]] != row["split"] for row in prepared):
        raise ValueError("family appears in both splits")
    owners = defaultdict(set)
    for family, signatures in group_signatures.items():
        for sig in signatures:
            owners[sig].add(splits[family])
    if any(len(value) > 1 for value in owners.values()):
        raise ValueError("a discovery signature appears in confirmation")


def nearest_target(observed, targets, *, noise_floor):
    """Compare against all independent clean targets, including the unseen joint case."""
    distance = {
        k: float(np.linalg.norm(np.asarray(observed) - value)) for k, value in targets.items()
    }
    if len(distance) < 2 or any(not np.isfinite(v) for v in distance.values()) or noise_floor < 0:
        raise ValueError("invalid target comparison")
    ordered = sorted(distance, key=distance.__getitem__)
    collisions = any(
        np.linalg.norm(np.asarray(a) - b) <= noise_floor
        for a, b in combinations(targets.values(), 2)
    )
    winner = (
        ordered[0]
        if not collisions and distance[ordered[1]] - distance[ordered[0]] > noise_floor
        else None
    )
    return {"winner": winner, "distance": distance}


def transfer_content(
    recipient, donor, recipient_head, donor_head, receiver, donor_receiver, source, donor_source
):
    """Transport a clean donor span mean at the recipient's fixed routing mass."""
    _, mass, _ = recipient.message(recipient_head, receiver, source)
    content, donor_mass, _ = donor.message(donor_head, donor_receiver, donor_source)
    if mass <= 0 or donor_mass <= 0:
        raise ValueError("both isolated messages must have positive clean support")
    return content * (mass / donor_mass)


@torch.no_grad()
def joint_receiver_replay(unit, ids, layer, receiver, attention, reference, offset, device):
    """Use native O, residual/norm and MLP for all four arms and restorations."""
    from contextlib import ExitStack

    from aspd.multimodel.cli.evaluate_temporal_format import hidden
    from aspd.multimodel.v3.temporal_receiver_paths import _BoundaryReached

    block = unit.text_backbone.layers[layer]
    proposal = operand_message_arms(attention, receiver, reference, offset)
    outside = torch.ones_like(proposal["clean"], dtype=torch.bool)
    outside[[reference.head, offset.head]] = False
    values = {}

    def capture(name):
        def hook(_m, _x, out):
            values[name] = hidden(out)

        return hook

    def capture_input(_m, x):
        values["residual_input"] = x[0]

    def patch(_m, args):
        original = args[0]
        clean = original[0, receiver].float().reshape_as(proposal["clean"])
        # The captured attention and the same-batch forward may use different GEMM shapes.
        values["capture_discrepancy"] = float((clean - proposal["clean"]).abs().max())
        if not torch.isfinite(clean).all() or not torch.equal(
            original, original[:1].expand_as(original)
        ):
            raise ValueError("receiver baseline is not identical across arms")
        changed = original.clone()
        for i, arm in enumerate(proposal):
            delta = proposal[arm] - proposal["clean"]
            if bool((delta[outside] != 0).any()):
                raise ValueError("intervention touched another head")
            changed[i, receiver] += delta.flatten().to(changed.dtype)
        keep = torch.arange(original.shape[1], device=device) != receiver
        if not torch.equal(changed[:, keep], original[:, keep]):
            raise ValueError("intervention touched another receiver token")
        return changed, *args[1:]

    def stop(_m, args, out):
        capture("block_output")(_m, args, out)
        raise _BoundaryReached

    with ExitStack() as hooks:
        ops = (
            block.register_forward_pre_hook(capture_input),
            block.self_attn.o_proj.register_forward_pre_hook(patch),
            block.self_attn.o_proj.register_forward_hook(capture("attention_write")),
            block.mlp.register_forward_hook(capture("mlp_write")),
            block.register_forward_hook(stop),
        )
        for h in ops:
            hooks.callback(h.remove)
        try:
            unit.forward_model(
                input_ids=torch.tensor([ids], device=device).expand(len(proposal), -1).contiguous(),
                use_cache=False,
                logits_to_keep=1,
                return_dict=True,
            )
        except _BoundaryReached:
            pass
        else:
            raise RuntimeError("did not reach declared receiver boundary")
    if not torch.equal(
        values["residual_input"], values["residual_input"][:1].expand_as(values["residual_input"])
    ):
        raise ValueError("external residuals changed across arms")
    other = torch.arange(len(ids), device=device) != receiver
    for name in ("attention_write", "mlp_write", "block_output"):
        out = values[name][:, other]
        if not torch.equal(out, out[:1].expand_as(out)):
            raise ValueError(f"outside receiver change in {name}")
    for arm, restored in (
        ("offset_only", "restore_reference"),
        ("reference_only", "restore_offset"),
    ):
        a, b = (tuple(proposal).index(k) for k in (arm, restored))
        for name in ("attention_write", "mlp_write", "block_output"):
            if not torch.equal(values[name][a, receiver], values[name][b, receiver]):
                raise ValueError(f"inconsistent {restored} replay in {name}")
    return {
        arm: {
            name: values[name][i, receiver].detach().float().cpu()
            for name in ("attention_write", "mlp_write", "block_output")
        }
        for i, arm in enumerate(proposal)
    }, values["capture_discrepancy"]
