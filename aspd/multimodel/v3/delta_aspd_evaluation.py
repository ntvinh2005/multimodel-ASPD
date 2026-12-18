"""Common-input parameter and native replay evaluation for Experiment D."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager

import torch
from torch.nn.functional import linear

from aspd.multimodel.v3.delta_aspd import restrict_support
from aspd.multimodel.v3.registry import resolve_submodule
from aspd.multimodel.v3.sparse_support import prepare_sparse_support


def grouped_error_sums(native, predicted, group, n_groups):
    target, prediction = native.flatten(0, 1).double(), predicted.flatten(0, 1).double()
    moments = torch.stack((
        target.square().sum(-1),
        prediction.square().sum(-1),
        (target - prediction).square().sum(-1),
        (target * prediction).sum(-1),
    ), dim=-1)
    grouped = moments.new_zeros(n_groups, moments.shape[-1]).index_add_(0, group, moments)
    names = ("native_squared_norm", "reconstructed_squared_norm", "error_squared_norm", "inner_product")
    return [dict(zip(names, row, strict=True)) for row in grouped.tolist()]


@torch.no_grad()
def svd_baselines(operators):
    result = {}
    for suffix, weight in operators.weights.items():
        with torch.random.fork_rng(devices=[weight.device] if weight.is_cuda else []):
            torch.manual_seed(0)
            u, s, v = torch.svd_lowrank(weight, q=min(80, *weight.shape), niter=4)
        result[suffix] = u, s, v
    return result


@torch.no_grad()
def measure_delta(operators, capture, binary, code, partitions, groups, n_groups, svd, *,
                  model_order=("gemma", "meditron")):
    observations = {}
    for suffix, (key, site, _) in operators.records.items():
        responses = {}
        for rank, reference in enumerate(model_order):
            x = operators.common_input(capture, key, ref_rank=rank)
            native = linear(x, operators.weights[suffix])
            basis_u, singular, basis_v = svd[suffix]
            arms = {
                "full": operators.prediction(key, x, capture.valid_anchors, binary[site], code[site]),
            }
            if partitions is not None:
                membership = partitions[site].is_delta
                for name, allowed in (("delta", membership), ("shared", ~membership)):
                    arms[name] = operators.prediction(
                        key, x, capture.valid_anchors, restrict_support(binary[site], allowed), code[site],
                    )
            # Rank 32 corresponds to the pool's active-index budget. Rank 64 permits two
            # rank-one operators per active index in the parameter difference.
            for svd_rank in (32, 64):
                projection = x @ basis_v[:, :svd_rank]
                arms[f"svd_{svd_rank}"] = (projection * singular[:svd_rank]) @ basis_u[:, :svd_rank].T
            summaries = {
                name: grouped_error_sums(native, value, groups, n_groups) for name, value in arms.items()
            }
            # Derive the zero predictor analytically from the same observations.
            summaries["zero"] = [record | {"reconstructed_squared_norm": 0.0, "inner_product": 0.0,
                                   "error_squared_norm": record["native_squared_norm"]}
                                 for record in summaries["full"]]
            if partitions is not None:
                summaries["shared_delta_cross_term"] = [
                    2 * record["inner_product"]
                    for record in grouped_error_sums(arms["shared"], arms["delta"], groups, n_groups)
                ]
            responses[reference] = summaries
        observations[suffix] = {"bank": site, "reference_inputs": responses}
    return observations


@contextmanager
def replace_supported_rows(native, owner, anchor_tokens, code, valid):
    """Replace at the original Gemma matrix hooks and keep all other native rows live."""
    if anchor_tokens.ndim != 2 or anchor_tokens.shape[0] != 2:
        raise ValueError("Expected exact native document and token coordinates")
    if anchor_tokens.unique(dim=1).shape != anchor_tokens.shape:
        raise ValueError("Duplicate native coordinates in fixed-support replay")
    documents, positions = anchor_tokens.unbind()
    with ExitStack() as stack:
        for key, target in owner.targets.items():
            site = "pre" if target.grounding_kind == "residual_pre" else "mid"
            _, module = resolve_submodule(native, target.physical_module_candidates)
            support = prepare_sparse_support(code[site], valid, binary=True)

            def replace(_module, args, output, *, key=key, site=site, support=support):
                x = args[0][documents, positions].unsqueeze(0)
                y = owner.matrix_bank.reconstruct(
                    key, x, code[site], valid, code_semantics="binary_support",
                    support=support, compute_dtype=x.dtype, sparse_backend="indexed",
                )
                result = output.clone()
                result[documents[valid[0]], positions[valid[0]]] = y[0, valid[0]].to(output.dtype)
                return result

            stack.callback(module.register_forward_hook(replace).remove)
        yield


def apply_parameter_transfer(native_output, reference_input, source_u, source_v, target_u, target_v,
                             gate, *, direction: int):
    """Apply ±(P_M − P_G) on the same live matrix input, retaining the native remainder."""
    if direction not in (-1, 1) or gate.dtype != torch.bool:
        raise ValueError("Specify a signed transfer with frozen binary support")
    x = reference_input.float()
    u_m, v_m = target_u.float(), target_v.float()
    u_g, v_g = source_u.float(), source_v.float()
    writes = (x @ v_m.T * gate) @ u_m - (x @ v_g.T * gate) @ u_g
    return (native_output.float() + direction * writes).to(native_output.dtype)
