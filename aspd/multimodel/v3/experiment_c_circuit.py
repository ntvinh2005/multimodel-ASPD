"""Fixed-support OLMo physical matrix edits for later causal and fidelity runs."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from aspd.multimodel.v3.reconstruction import RankOneMatrixBank
from aspd.multimodel.v3.registry import LogicalMatrixTarget, resolve_submodule


@dataclass(frozen=True)
class ComponentEdit:
    target: LogicalMatrixTarget
    anchor: int
    component: int
    coefficient_change: Tensor
    direction: Tensor


@contextmanager
def frozen_support_replacement(
    model: nn.Module,
    *,
    targets: tuple[LogicalMatrixTarget, ...],
    factors: RankOneMatrixBank,
    support: Mapping[str, Tensor],
    valid_anchors: Tensor,
):
    """Replace raw matrix outputs before native QK-Norm, SiLU, and output RMSNorm.

    The supplied support comes from the same clean joint encoder pool. The caller
    maps its canonical anchor rows to each model's native sequence before replay.
    Here the prefixes must already share the same native row grid.
    """
    with ExitStack() as stack:
        for target in targets:
            if target.family != "olmo2" or target.output_slice is not None:
                raise ValueError("OLMo whole-matrix replacement requires an unfused target")
            _, module = resolve_submodule(model, target.physical_module_candidates)

            def replace(_module, args, output, *, target=target):
                x = args[0]
                bank = "pre" if target.grounding_kind == "residual_pre" else "mid"
                gate = support[bank]
                if gate.dtype != torch.bool or gate.shape[:-1] != x.shape[:-1]:
                    raise ValueError("fixed support does not match native matrix rows")
                if valid_anchors.shape != x.shape[:-1] or valid_anchors.dtype != torch.bool:
                    raise ValueError("native row validity does not match the matrix")
                rebuilt = factors.reconstruct(
                    target.key,
                    x,
                    gate.to(x.dtype),
                    valid_anchors,
                    code_semantics="binary_support",
                    sparse_backend="dense",
                )
                return torch.where(valid_anchors[..., None], rebuilt.to(output.dtype), output)

            stack.callback(module.register_forward_hook(replace).remove)
        yield


@contextmanager
def edit_component_writes(model: nn.Module, edits: tuple[ComponentEdit, ...]):
    """Add a signed rank-one write delta at the exact sender, preserving the remainder.

    Use the negative clean coefficient to remove a component and the omitted positive
    coefficient to restore it in supported counterfactuals. All downstream native
    computations stay live. Any resulting cross-layer effect is a bounded total effect.
    """
    if not edits:
        raise ValueError("no component edits supplied")
    by_target: dict[LogicalMatrixTarget, list[ComponentEdit]] = {}
    for edit in edits:
        if edit.target.family != "olmo2" or edit.target.output_slice is not None:
            raise ValueError("component edit requires an unfused OLMo target")
        if edit.component < 0 or edit.anchor < 0 or edit.direction.shape != (edit.target.d_out,):
            raise ValueError("unresolved physical component or position")
        by_target.setdefault(edit.target, []).append(edit)
    with ExitStack() as stack:
        for target, arms in by_target.items():
            _, module = resolve_submodule(model, target.physical_module_candidates)

            def edit_output(_module, _args, output, *, arms=tuple(arms)):
                value = output.clone()
                for arm in arms:
                    if arm.anchor >= value.shape[-2]:
                        raise ValueError("native position out of range")
                    row = value[..., arm.anchor, :]
                    write = arm.coefficient_change.to(row)[..., None] * arm.direction.to(row)
                    value[..., arm.anchor, :] = row + write
                return value

            stack.callback(module.register_forward_hook(edit_output).remove)
        yield


@torch.no_grad()
def physical_component(
    factors: RankOneMatrixBank,
    target: LogicalMatrixTarget,
    input_row: Tensor,
    support_row: Tensor,
    index: int,
    *,
    sigma: float,
) -> dict:
    """Read one physical component at a previously mapped canonical anchor."""
    from aspd.multimodel.v3.reconstruction import _safe_key

    dictionary = factors.components[_safe_key(target.key)]
    if not 0 <= index < dictionary.n_features or not 0 < sigma < float("inf"):
        raise ValueError("unknown component or unresolved normalization scale")
    if support_row.dtype != torch.bool or support_row.shape != (dictionary.n_features,):
        raise ValueError("component read requires the exact clean-anchor support row")
    if input_row.shape != (target.d_in,):
        raise ValueError("incorrect physical matrix input")
    v = dictionary.V[index].detach().float()
    u = dictionary.U[index].detach().float()
    active = bool(support_row[index])
    e = torch.dot(v, input_row.to(v)) if active else torch.zeros((), device=v.device)
    return {
        "physical_target": target.key,
        "component": index,
        "active": active,
        "coefficient": e,
        "contribution": e * u,
        "normalized_magnitude": e.abs() * u.norm() / sigma,
    }


def normalized_taylor_edge(
    source_write: Tensor, receiver_gradient: Tensor, receiver_u: Tensor, *, receiver_sigma: float
) -> dict:
    """One total Taylor influence using one receiver's gradient at one sender position."""
    if source_write.ndim != 1 or source_write.shape != receiver_gradient.shape:
        raise ValueError("cross-token gradient must index the exact physical source row")
    if receiver_u.ndim != 1 or not 0 < receiver_sigma < float("inf"):
        raise ValueError("invalid receiver normalization")
    signed = torch.dot(source_write.float(), receiver_gradient.float())
    return {
        "signed_taylor": signed,
        "normalized_weight": signed.abs() * receiver_u.float().norm() / receiver_sigma,
        "status": "total_taylor_influence",
    }
