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
