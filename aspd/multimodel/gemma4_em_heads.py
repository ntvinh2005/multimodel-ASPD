"""Inference-only Gemma 4 head tracing for emergent misalignment Phase A."""

from __future__ import annotations

import hashlib
from contextlib import ExitStack
from itertools import combinations

import numpy as np
import torch
from scipy.stats import spearmanr
from torch.nn import functional as F


def render(tokenizer, prompt, answer=None):
    messages = [{"role": "user", "content": prompt}]
    if answer is not None:
        messages.append({"role": "assistant", "content": answer})
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=answer is None, enable_thinking=False,
    )


def prompt_ids(tokenizer, prompt):
    return tokenizer(render(tokenizer, prompt), add_special_tokens=False).input_ids


def response_ids(tokenizer, prompt, answer):
    prefix = render(tokenizer, prompt)
    text = render(tokenizer, prompt, answer)
    if not text.startswith(prefix + answer):
        raise ValueError("Assistant text is not at the declared native template boundary")
    start, end = len(prefix), len(prefix) + len(answer)
    batch = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    positions = []
    for index, (left, right) in enumerate(batch.offset_mapping):
        if right > left and left < end and right > start:
            if not start <= left < right <= end:
                raise ValueError("A native token crosses the assistant text boundary")
            positions.append(index)
    if not positions or positions[0] < 1 or positions != list(range(positions[0], positions[-1] + 1)):
        raise ValueError("Assistant mask is empty or discontiguous")
    if batch.input_ids[:positions[0]] != prompt_ids(tokenizer, prompt):
        raise ValueError("Native prompt IDs change when an assistant response is appended")
    return batch.input_ids[:positions[-1] + 1], positions


def head_weights(linear, head_dim):
    if head_dim < 1 or linear.weight.shape[1] % head_dim:
        raise ValueError("O projection cannot be split into physical query heads")
    return linear.weight.float().reshape(linear.out_features, -1, head_dim).permute(1, 0, 2)


def project_heads(flat, weights):
    """Return [batch, head, token, residual] with no allocated output bias."""
    z = flat.float().reshape(*flat.shape[:2], weights.shape[0], weights.shape[-1])
    return torch.einsum("bthd,hod->bhto", z, weights)


def signed_restoration(base, donor, patched, directions, floor):
    clean = F.cosine_similarity(base.float(), directions.float(), dim=-1)
    gap = F.cosine_similarity(donor.float(), directions.float(), dim=-1) - clean
    raw = F.cosine_similarity(patched.float(), directions.float(), dim=-1) - clean
    eligible = gap.abs() >= floor
    normalized = torch.where(eligible, raw / gap, torch.nan)
    return raw, normalized, gap


def response_direction(differences):
    if differences.ndim != 3 or not torch.isfinite(differences).all():
        raise ValueError("Expected finite [pair, layer, residual] contrasts")
    vector = differences.double().mean(dim=0)
    if torch.any(vector.norm(dim=-1) <= 1e-10):
        raise ValueError("A layer has no resolved mean response contrast")
    return F.normalize(vector, dim=-1).float()


def seed_from(seed, key):
    return int.from_bytes(hashlib.sha256(f"{seed}:{key}".encode()).digest()[:8], "big") % (2**63)


def target_attention(text):
    return [block.self_attn for block in text.layers]


class StopAtAnchor(Exception):
    """Terminate the native forward just after an observed post-block state."""


def capture(text, ids, *, attention_mask=None, last_layers=(), collect_o=False, stop=None):
    """Capture true post-block states and heads at the native O-projection input."""
    if not last_layers:
        last_layers = tuple(range(len(text.layers)))
    heads, states = {}, {}

    def state_hook(index):
        def hook(_module, _args, out):
            states[index] = out
            if index == stop:
                raise StopAtAnchor
        return hook

    def o_hook(index):
        def hook(_module, args):
            heads[index] = args[0].detach().clone()
        return hook

    with ExitStack() as stack:
        for index in last_layers:
            stack.callback(text.layers[index].register_forward_hook(state_hook(index)).remove)
        if collect_o:
            for i, attention in enumerate(target_attention(text)):
                stack.callback(attention.o_proj.register_forward_pre_hook(o_hook(i)).remove)
        try:
            text(input_ids=ids, attention_mask=attention_mask, use_cache=False)
        except StopAtAnchor:
            if stop not in states:
                raise
    return states, heads


def patch_at_anchors(text, ids, choices, donor_projected, anchors, *, weights=None):
    """One selected head replacement per batch row, followed by native computation."""
    if ids.shape[0] != 1 or len(choices) == 0 or not anchors:
        raise ValueError("Use a single prompt with one head per batch row")
    if any(not 0 <= layer < max(anchors) for layer, _ in choices):
        raise ValueError("Patch is not upstream of the latest anchor")
    projected = {}
    outputs = {}
    for row, (layer, head) in enumerate(choices):
        projected.setdefault(layer, []).append((row, head))

    def edit(layer, selected):
        def hook(linear, args, out):
            matrix = weights[layer] if weights is not None else head_weights(linear, text.layers[layer].self_attn.head_dim)
            rows = torch.tensor([r for r, _ in selected], device=out.device)
            heads = torch.tensor([h for _, h in selected], device=out.device)
            z = args[0][rows].reshape(len(selected), ids.shape[1], matrix.shape[0], matrix.shape[-1])
            source = z[torch.arange(len(selected), device=out.device), :, heads].float()
            clean = torch.einsum("rtd,rod->rto", source, matrix[heads])
            # Keep the entire native O output (including bias), replacing only the specified messages.
            edited = out.clone()
            edited[rows] = (out[rows].float() + (donor_projected[layer][heads] - clean)).to(out.dtype)
            return edited
        return hook

    def readout(index):
        def hook(_module, _args, out):
            outputs[index] = out[:, -1, :].float()
            if index == max(anchors):
                raise StopAtAnchor
        return hook

    with ExitStack() as stack:
        for layer, selected in projected.items():
            stack.callback(text.layers[layer].self_attn.o_proj.register_forward_hook(edit(layer, selected)).remove)
        for index in anchors:
            stack.callback(text.layers[index].register_forward_hook(readout(index)).remove)
        try:
            text(input_ids=ids.expand(len(choices), -1).contiguous(), use_cache=False)
        except StopAtAnchor:
            if set(outputs) != set(anchors):
                raise
    return outputs


def select_anchor(gaps, minimum_positive=0.8):
    """Choose an intermediate layer on validation alone, balancing all organisms."""
    # Axis order is model, validation prompt, layer.
    layers = gaps.shape[-1]
    eligible = np.arange(max(1, int(layers * 0.25)), int(layers * 0.8))
    means, positive = gaps.mean(axis=1), (gaps > 0).mean(axis=1)
    scaled = means / np.maximum(np.max(means[:, eligible], axis=1, keepdims=True), 1e-8)
    strong = [layer for layer in eligible if (means[:, layer] > 0).all() and
              (positive[:, layer] >= minimum_positive).all()]
    candidates = strong or eligible.tolist()
    anchor = max(candidates, key=lambda layer: (
        float(scaled[:, layer].min()), float(positive[:, layer].min()), -layer,
    ))
    return int(anchor), "consistent_positive_gap" if strong else "exploratory_weak_gap", means, positive


def interval(values):
    return np.quantile(values, [0.025, 0.975], axis=0).tolist()


def ranking(values):
    return np.argsort(-values, axis=-1, kind="stable")


def jaccard(a, b):
    return len(a & b) / len(a | b) if a or b else None


def comparison_report(data, heads, names, *, seed, replicates, window, bootstrap_replicates):
    """Rank raw restoration; prompt bootstrap shares draws across organisms."""
    # data has shape [organism, prompt, eligible head].
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, data.shape[1], size=(bootstrap_replicates, data.shape[1]))
    scores = data.mean(axis=1)
    order = ranking(scores)
    boot_scores = np.stack([values[draws].mean(axis=1) for values in data])
    boot_order = ranking(boot_scores)
    coords = [list(h) for h in heads]
    layers = np.array([h[0] for h in heads])
    in_window = np.isin(layers, window)
    clip = np.maximum(scores, 0)
    unique_layers = np.unique(layers)
    groups = {layer: np.flatnonzero(layers == layer) for layer in unique_layers}
    mass = np.stack([clip[:, groups[layer]].sum(axis=1) for layer in unique_layers], axis=1)
    budget_layers = len(set(window) & set(unique_layers))
    pairwise = [(i, j) for i, j in combinations(range(len(names)), 2)]
    result = {
        "heads": coords,
        "top": {},
        "scores": scores.tolist(),
        "raw_mean_bootstrap_95": interval(boot_scores.transpose(1, 0, 2)),
        "ranks": order.tolist(),
        "spearman": {
            f"{names[i]}|{names[j]}": float(rho) if np.ptp(scores[i]) and np.ptp(scores[j]) else None
            for i, j in pairwise
            for rho in [spearmanr(scores[i], scores[j]).statistic]
        },
        "window": {},
        "all_windows": [],
    }

    def fraction(numerator, denominator):
        return float(numerator / denominator) if denominator > 0 else None

    for i, name in enumerate(names):
        positive_mass = float(clip[i].sum())
        observed = fraction(clip[i, in_window].sum(), positive_mass)
        null_mass = (
            [float(mass[i, rng.choice(len(unique_layers), budget_layers, replace=False)].sum() / positive_mass)
             for _ in range(replicates)]
            if positive_mass > 0 and budget_layers else []
        )
        boot_positive = np.maximum(boot_scores[i], 0)
        good = boot_positive.sum(axis=1) > 0
        boot_ratio = boot_positive[good][:, in_window].sum(axis=1) / boot_positive[good].sum(axis=1)
        result["window"][name] = {
            "positive_mass_fraction": observed,
            "bootstrap_95": interval(boot_ratio) if good.any() else None,
            "layer_permutation_null_mean": float(np.mean(null_mass)) if null_mass else None,
            "layer_permutation_p": (1 + sum(x >= observed for x in null_mass)) / (1 + replicates) if null_mass else None,
        }
    for start in range(int(unique_layers[-1]) - len(window) + 2):
        mask = (start <= layers) & (layers < start + len(window))
        if len(set(layers[mask])) != len(window):
            continue
        masses = [fraction(block[mask].sum(), block.sum()) for block in clip]
        result["all_windows"].append({
            "start": start, "end": start + len(window) - 1,
            "by_model": dict(zip(names, masses, strict=True)),
            "mean": float(np.mean(masses)) if all(item is not None for item in masses) else None,
        })
    result["all_windows"].sort(key=lambda w: (w["mean"] is None, -(w["mean"] or 0), w["start"]))
    result["recommended_windows"] = [w for w in result["all_windows"] if w["mean"] is not None][:3]

    for k in (5, 10, 20, 50):
        if k > len(heads):
            continue
        selected = [set(x[:k]) for x in order]
        layer_counts = [{layer: int(np.sum(layers[list(picks)] == layer)) for layer in groups} for picks in selected]
        triple = set.intersection(*selected)
        keys = [f"{names[i]}|{names[j]}" for i, j in pairwise] + ["three_way"]
        actual = [len(selected[i] & selected[j]) for i, j in pairwise] + [len(triple)]
        null = np.empty((replicates, len(keys)), dtype=int)
        for r in range(replicates):
            random_sets = [
                {int(h) for layer, n in counts.items() if n for h in rng.choice(groups[layer], n, replace=False)}
                for counts in layer_counts
            ]
            null[r] = [len(random_sets[i] & random_sets[j]) for i, j in pairwise] + [len(set.intersection(*random_sets))]
        result["top"][str(k)] = {
            "by_model": {name: [coords[h] for h in order[i, :k]] for i, name in enumerate(names)},
            "three_way": [coords[h] for h in sorted(triple)],
            "pairwise": {
                f"{names[i]}|{names[j]}": {"heads": [coords[h] for h in sorted(selected[i] & selected[j])],
                                          "jaccard": jaccard(selected[i], selected[j])}
                for i, j in pairwise
            },
            "three_way_jaccard": len(triple) / len(set.union(*selected)),
            "matched_overlap": {key: {"observed": n, "null_mean": float(null[:, i].mean()),
                                      "null_95": interval(null[:, i]),
                                      "p_ge": float((1 + (null[:, i] >= n).sum()) / (1 + replicates))}
                                for i, (key, n) in enumerate(zip(keys, actual, strict=True))},
            "window_top_count": {name: int(in_window[order[i, :k]].sum()) for i, name in enumerate(names)},
            "bootstrap_top_membership": {
                name: np.bincount(boot_order[i, :, :k].ravel(), minlength=len(heads)).astype(float).tolist()
                for i, name in enumerate(names)
            },
        }
        for frequencies in result["top"][str(k)]["bootstrap_top_membership"].values():
            frequencies[:] = [n / bootstrap_replicates for n in frequencies]
    return result
