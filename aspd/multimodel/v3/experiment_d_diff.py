"""Context-conditioned parameter-difference readouts at common native inputs."""

from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn.functional as F

from aspd.multimodel.v3.hooks import logical_weight_bias


def error_sums(native_delta, reconstructed_delta):
    native = native_delta.double()
    reconstructed = reconstructed_delta.double()
    return {
        "native_squared_norm": float(native.square().sum()),
        "reconstructed_squared_norm": float(reconstructed.square().sum()),
        "error_squared_norm": float((reconstructed - native).square().sum()),
        "inner_product": float((native * reconstructed).sum()),
    }


@torch.no_grad()
def measure_parameter_difference(owner, native, captured, support_by_site, document_domains):
    """Compare W and ASPD operator differences on the same Gemma input rows."""
    if dist.get_world_size() != 2:
        raise ValueError("Parameter diffing requires the two qualified model owners")
    rank = dist.get_rank()
    row_count = len(document_domains)
    # Evenly spaced representatives of each domain from the original complete joint pool.
    selected = sorted({ix for domain in set(document_domains) for ix in
                       [i for i, value in enumerate(document_domains) if value == domain][::max(1, row_count // 64)]})
    rows = torch.tensor(selected, device=captured.valid_anchors.device)
    results = {}
    for key, target in owner.targets.items():
        site = "pre" if target.grounding_kind == "residual_pre" else "mid"
        source = captured.matrix_inputs[key].reshape(-1, target.d_in).index_select(0, rows)
        dist.broadcast(source, src=0)
        support = support_by_site[site].reshape(-1, support_by_site[site].shape[-1]).index_select(0, rows)
        x = source.float().unsqueeze(0)
        keep = torch.ones(x.shape[:2], device=x.device, dtype=torch.bool)
        weight, bias, _ = logical_weight_bias(native, target)
        if bias is not None:
            raise ValueError("Expected the verified bias-free Gemma2 matrices")
        native_message = F.linear(x, weight.float())
        aspd_message = owner.matrix_bank.reconstruct(
            key, x, support.float().unsqueeze(0), keep, code_semantics="binary_support",
        )
        if rank == 0:
            native_message.neg_()
            aspd_message.neg_()
        dist.all_reduce(native_message, op=dist.ReduceOp.SUM)
        dist.all_reduce(aspd_message, op=dist.ReduceOp.SUM)
        suffix = key.split(".", 1)[1]
        results[suffix] = {"bank": site, "sampled_anchors": len(selected), "by_domain": {}}
        for domain in sorted(set(document_domains)):
            domain_indices = [i for i, anchor in enumerate(selected) if document_domains[anchor] == domain]
            results[suffix]["by_domain"][domain] = error_sums(
                native_message[:, domain_indices], aspd_message[:, domain_indices],
            ) | {"sampled_anchors": len(domain_indices)}
    return results
