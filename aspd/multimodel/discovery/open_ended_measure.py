"""Gradient × physical rank-one writes on the frozen clean model forward."""

from __future__ import annotations

from collections import defaultdict
from contextlib import ExitStack

import numpy as np
import torch
from torch.nn import functional as F

from aspd.multimodel.posthoc.ids import SITES


def capture_groups(backend, model):
    paths = defaultdict(list)
    for spec in backend.hook_specs(model):
        paths[spec.module_path].append(spec)
    return paths


def slash_slice(spec):
    return slice(None) if spec.output_slice is None else slice(*spec.output_slice)


def batch_input(rows, model, device, pad_token):
    native = [row["models"][model] for row in rows]
    width = max(len(row["input_ids"]) for row in native)
    ids = torch.full((len(rows), width), pad_token, dtype=torch.long, device=device)
    mask = torch.zeros_like(ids)
    for i, row in enumerate(native):
        count = len(row["input_ids"])
        ids[i, :count] = torch.tensor(row["input_ids"], device=device)
        mask[i, :count] = torch.tensor(row["attention_mask"], device=device)
    return ids, mask


def prediction(source, ids, mask, rows, model):
    logits = source(input_ids=ids, attention_mask=mask, use_cache=False).logits
    scores, confidence = [], []
    for i, row in enumerate(rows):
        coords = row["models"][model]
        a, b = coords["last_context"], coords["last_target"]
        logp = -F.cross_entropy(logits[i, a:b].float(), ids[i, a + 1:b + 1], reduction="none")
        scores.append(logp.sum() / len(row["target"].encode()))
        confidence.append(logp.detach().mean().exp())
    return torch.stack(scores), torch.stack(confidence)


def sparse_support(gate, value):
    row, ids = np.nonzero(gate)
    offsets = np.concatenate([[0], np.bincount(row, minlength=gate.shape[0]).cumsum()])
    return row, ids, offsets, value[row, ids]


def batched_reads(x, grad, u, v, active):
    # Chunk the sparse reads to bound the temporary [entries, physical width] tensors.
    reads, attribution = [], []
    for anchor, feature in zip(*[item.split(8192) for item in active], strict=True):
        e = torch.einsum("ij,ij->i", x[anchor].float(), v[feature])
        direction = torch.einsum("ij,ij->i", grad[anchor].float(), u[feature])
        reads.append(e)
        attribution.append(e * direction)
    return torch.cat(reads), torch.cat(attribution)


def measure_batch(backend, model, rows, support, *, calibrate_row=None):
    device = backend.device
    source = backend.source_model(model)
    tokenizer = backend.tokenizers[model]
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    ids, mask = batch_input(rows, model, device, pad)
    paths = capture_groups(backend, model)
    matrix_factors = backend.factors(model)
    doc = torch.tensor([i for i, r in enumerate(rows) for _ in r["alignment"]["anchors"]], device=device)
    tok = torch.tensor([
        a["positions"][model]["token_index"] for r in rows for a in r["alignment"]["anchors"]
    ], device=device)
    sparse = {site: tuple(torch.as_tensor(item, device=device, dtype=torch.long) for item in support[site][:2])
              for site in SITES}
    captures = {}
    result = {}
    diagnostic = []
    anchor_start = sum(len(r["alignment"]["anchors"]) for r in rows[:calibrate_row]) if calibrate_row is not None else None
    anchor_stop = anchor_start + len(rows[calibrate_row]["alignment"]["anchors"]) if anchor_start is not None else None

    def capture(path):
        def hook(_module, inputs, output):
            if path in captures or not output.requires_grad or output.ndim != 3:
                raise ValueError(f"unexpected native projection at {model}:{path}")
            x = inputs[0][doc, tok].detach().float()
            actual = output[doc, tok].detach().float()
            captures[path] = (x, actual)

            def read(backprop):
                gradient = backprop[doc, tok]
                for spec in paths[path]:
                    matrix = spec.matrix
                    u, v = matrix_factors[matrix]
                    active = sparse[matrix.site]
                    columns = slash_slice(spec)
                    dy = actual[:, columns]
                    e, attr = batched_reads(x, gradient[:, columns], u, v, active)
                    reconstructed = torch.zeros_like(dy)
                    for ai, fi, coef in zip(active[0].split(8192), active[1].split(8192), e.split(8192), strict=True):
                        reconstructed.index_add_(0, ai, coef[:, None] * u[fi])
                    stats = torch.stack([
                        (dy - reconstructed).square().sum(), dy.square().sum(), dy.sum(),
                        dy.new_tensor(dy.numel()),
                    ]).double().cpu().numpy()
                    result[matrix.key] = (e.cpu().numpy(), attr.cpu().numpy(), stats)
                    if anchor_start is not None:
                        eligible = ((active[0] >= anchor_start) & (active[0] < anchor_stop)).nonzero().flatten()
                        if eligible.numel():
                            # Fixed candidates at three activation-attribution quantiles per matrix.
                            by_size = eligible[torch.argsort(attr[eligible].abs())]
                            for quantile in (0.25, 0.6, 0.95):
                                j = by_size[min(int(len(by_size) * quantile), len(by_size) - 1)]
                                diagnostic.append((path, spec, int(tok[active[0][j]]), int(active[1][j]),
                                                   float(e[j]), float(attr[j]), quantile))
                return None

            output.register_hook(read)
        return hook

    with torch.enable_grad(), ExitStack() as stack:
        # The projection gradients are computed through frozen native operations. Enabling
        # gradient on the embedding output avoids allocating source parameter gradients.
        stack.callback(source.get_input_embeddings().register_forward_hook(
            lambda _m, _a, out: out.requires_grad_(True)).remove)
        for path in paths:
            stack.callback(source.get_submodule(path).register_forward_hook(capture(path)).remove)
        scores, confidence = prediction(source, ids, mask, rows, model)
        scores.sum().backward()
    if len(result) != len(matrix_factors) or any(not np.isfinite(array).all() for values in result.values() for array in values):
        raise ValueError("incomplete or nonfinite physical measurement")
    return result, scores.detach().cpu().tolist(), confidence.cpu().tolist(), diagnostic


@torch.no_grad()
def native_scores(backend, model, rows):
    source = backend.source_model(model)
    tok = backend.tokenizers[model]
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    ids, mask = batch_input(rows, model, backend.device, pad)
    scores, _ = prediction(source, ids, mask, rows, model)
    return scores.cpu().tolist()


@torch.no_grad()
def ablate(backend, model, row, selected, epsilon):
    path, spec, position, feature, coef, a, quantile = selected
    source = backend.source_model(model)
    tok = backend.tokenizers[model]
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    ids, mask = batch_input([row] * 6, model, backend.device, pad)
    u, _ = backend.factors(model)[spec.matrix]
    write = coef * u[feature]
    strengths = write.new_tensor([0, 0, -1, epsilon, -epsilon, 0])
    def edit(_module, _args, output):
        result = output.clone()
        view = result[:, position, slash_slice(spec)]
        view.copy_((view.float() + strengths[:, None] * write).to(view.dtype))
        return result
    # An independent, same-shape clean replay controls numerical geometry.
    clean, _ = prediction(source, ids, mask, [row] * 6, model)
    with ExitStack() as stack:
        stack.callback(source.get_submodule(path).register_forward_hook(edit).remove)
        arm, _ = prediction(source, ids, mask, [row] * 6, model)
    clean_gap = (arm[[0, 1, 5]] - clean[[0, 1, 5]]).abs().max()
    floor = max(float(clean_gap), float((clean - clean[0]).abs().max()), 1e-7)
    return {"context": row["example"]["example_id"], "model": model, "matrix": spec.matrix.key,
            "token": position, "component": feature, "quantile": quantile, "gradient_times_write": a,
            "ablation_delta": float(arm[2] - clean[2]), "prediction_ablation": -a,
            "central_difference": float((arm[3] - arm[4]) / (2 * epsilon)), "floor": floor}
