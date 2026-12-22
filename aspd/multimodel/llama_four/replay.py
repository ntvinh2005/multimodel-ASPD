"""Bounded fixed-support logit replay at exact native anchor positions."""

from contextlib import ExitStack

import torch
from torch.nn import functional as F

from .trainer import bank_name


@torch.no_grad()
def next_logits(model, inputs, mask, targets, codes, factors, index, *, identity=False):
    """Replace only the selected token in each physical projection, with live inputs."""
    if not 0 <= index < inputs.shape[1] or inputs.shape[0] != 1:
        raise ValueError("Replay requires one valid native document position")
    seen = set()

    def hook_for(target):
        def hook(_module, args, output):
            if target.key in seen:
                raise ValueError(f"Ambiguous repeated physical projection: {target.key}")
            seen.add(target.key)
            if identity:
                return output.clone()
            if (
                len(args) != 1
                or args[0].shape[-1] != target.d_in
                or output.shape[-1] != target.d_out
            ):
                raise ValueError(f"Unexpected native replay input or output: {target.key}")
            support = codes[bank_name(target)]
            x = args[0][0, index].float()
            factor = factors.components[target.key.replace(".", "__dot__")]
            reconstructed = (factor.V[support] @ x) @ factor.U[support]
            replaced = output.clone()
            replaced[0, index] = reconstructed.to(output.dtype)
            return replaced

        return hook

    with ExitStack() as stack:
        for target in targets:
            if target.output_slice is not None or len(target.physical_module_candidates) != 1:
                raise ValueError("Fixed support replay requires one unfused native projection")
            module = model.get_submodule(target.physical_module_candidates[0])
            handle = module.register_forward_hook(hook_for(target))
            stack.callback(handle.remove)
        logits = model(inputs, attention_mask=mask, use_cache=False).logits[0, index].float()
    if seen != {target.key for target in targets}:
        raise ValueError("Replay omitted a requested physical matrix")
    return logits


@torch.no_grad()
def measure(owner, models, capture, limit):
    """Keep native prefixes intact and compare only the first declared anchor(s)."""
    if limit < 1 or limit > 32:
        raise ValueError("Choose a bounded replay limit of 1–32 anchors per fixed pool")
    entries = models[owner.layout.key]
    _, selected, _ = owner.codes(capture)
    n = min(limit, len(entries.anchor_token_indices))
    metrics = []
    for anchor in range(n):
        document = entries.anchor_document_indices[anchor]
        index = entries.anchor_token_indices[anchor]
        inputs = torch.tensor([entries.input_ids[document][: index + 1]], device=owner.device)
        mask = torch.tensor([entries.attention_masks[document][: index + 1]], device=owner.device)
        if not bool(mask[0, index]):
            raise ValueError("Replay anchor is masked")
        codes = {bank: torch.where(value[0, anchor])[0] for bank, value in selected.items()}
        native = next_logits(owner.native, inputs, mask, (), {}, None, index)
        sham = next_logits(
            owner.native, inputs, mask, owner.targets, codes, owner.factors, index, identity=True
        )
        if not torch.equal(native, sham):
            raise ValueError(
                "Fixed-support replay identity control did not reproduce native logits"
            )
        replayed = next_logits(
            owner.native, inputs, mask, owner.targets, codes, owner.factors, index
        )
        if not bool(torch.isfinite(replayed).all() & torch.isfinite(native).all()):
            raise ValueError("Nonfinite native or replay logits")
        ref, other = F.log_softmax(native, -1), F.log_softmax(replayed, -1)
        metrics.append(
            {
                "pool_anchor_index": anchor,
                "native_token_index": index,
                "kl_native_to_replayed": float((ref.exp() * (ref - other)).sum().clamp_min(0)),
                "top_token_agreement": bool(native.argmax() == replayed.argmax()),
                "max_abs_logit_difference": float((native - replayed).abs().max()),
            }
        )
    return {
        "scope": "fixed_support_live_physical_inputs_single_native_position",
        "anchors": metrics,
    }
