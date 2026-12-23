"""Qualification-only full-shape AuxK fixture. Never persists a synthetic age mask."""

import torch

from aspd.multimodel.v3.objective import auxk_dead_feature_loss


def probe(decoder, rows, aux_k, *, unified=False):
    capacity, width = decoder.in_features, decoder.out_features
    if not 2 < aux_k < capacity or (not unified and capacity % 4):
        raise ValueError("Fixture requires a nontrivial AuxK budget")
    split = capacity * 3 // 4
    device = decoder.weight.device
    # Deterministic nonconstant targets and simultaneous positive candidates.
    x = torch.arange(rows, device=device, dtype=torch.float32)[:, None]
    y = torch.arange(width, device=device, dtype=torch.float32)[None, :]
    target = torch.sin((x + 1) * (y + 1) * 0.001)[None]
    outputs = {}
    valid = torch.ones((1, rows), dtype=torch.bool, device=device)
    for name, count in (("none", 0), ("small", 2), ("budget", aux_k), ("large", capacity)):
        mask = torch.zeros(capacity, device=device, dtype=torch.bool)
        mask[: count - count // 4] = True
        if unified:
            mask[:] = False
            if count:
                mask[: count - 1] = True
                mask[-1] = True
        elif 0 < count < capacity:
            moved = max(1, count // 4)
            mask[:] = False
            mask[: count - moved] = True
            mask[split : split + moved] = True
        elif count == capacity:
            mask[:] = True
        scores = torch.full((1, rows, capacity), 0.05, device=device, requires_grad=True)
        # Positive scores in both partitions survive the large-population top-k.
        with torch.no_grad():
            scores[..., : aux_k // 2].add_(0.06)
            if unified:
                scores[..., -1].add_(0.1)
            else:
                scores[..., split : split + min(aux_k // 2, capacity - split)].add_(0.05)
        residual_target = torch.zeros_like(target, requires_grad=True)
        selected = (
            {"positive": 0, "highest_index_positive": 0}
            if unified
            else {"shared_positive": 0, "delta_positive": 0}
        )

        def observe(indices, values, *, selected=selected):
            if unified:
                selected["positive"] = int((values > 0).sum())
                selected["highest_index_positive"] = int(
                    ((indices == capacity - 1) & (values > 0)).sum()
                )
                return
            selected["shared_positive"] = int(((indices < split) & (values > 0)).sum())
            selected["delta_positive"] = int(((indices >= split) & (values > 0)).sum())

        loss = auxk_dead_feature_loss(
            scores,
            decoder,
            target,
            residual_target,
            valid,
            mask,
            top_k_aux=aux_k,
            known_dead_feature_count=count,
            sparse_backend="dense",
            dense_preserve_indexed_gradients=True,
            selected_observer=observe,
        )
        score_grad, decoder_grad, residual_grad = (
            torch.autograd.grad(loss, (scores, decoder.weight, residual_target), allow_unused=True)
            if loss.requires_grad
            else (None, None, None)
        )
        outputs[name] = {
            "eligible": count,
            **selected,
            "loss": float(loss.detach()),
            "score_grad_norm": float(score_grad.norm()) if score_grad is not None else 0.0,
            "decoder_grad_norm": float(decoder_grad.norm()) if decoder_grad is not None else 0.0,
            "detached_residual": residual_grad is None,
            "clean_parameter_grads": all(p.grad is None for p in decoder.parameters()),
        }
    return outputs
