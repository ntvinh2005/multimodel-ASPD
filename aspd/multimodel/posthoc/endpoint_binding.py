"""Frozen-boundary O→Up/Gate→Down intervention at a single native decoder layer."""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass

import torch
from torch import Tensor

from aspd.multimodel.posthoc.backend import ModelInputs
from aspd.multimodel.posthoc.interval_isolation import (
    CapturedBoundary,
    MLPBoundary,
    RankOne,
    gather_hook,
)
from aspd.multimodel.posthoc.source_hooks import _first_tensor


@dataclass(frozen=True)
class ReceiverInput:
    mlp_input: Tensor
    attention_write: Tensor


@torch.no_grad()
def replay_receiver_input(model, inputs: ModelInputs, o_path, up_path, delta: Tensor):
    """Reuse native residual addition and norms. Edit only O's target-token write.

    The untouched native forward recomputes all clean attention contributions.
    No patched residual leaves the target layer and no MLP projection executes.
    """
    if model.training or len(inputs.input_ids) != 1 or inputs.anchor_count != 1:
        raise ValueError("Expected one eval-mode prompt and one native receiver anchor")
    if o_path.split(".")[:-2] != up_path.split(".")[:-2]:
        raise ValueError("Receiver isolation supports O and Up in the same decoder layer")
    position = int(inputs.anchor_token[0])
    seen = {}
    with ExitStack() as stack:

        def replace(_module, _args, output):
            current = _first_tensor(output, o_path)
            if delta.shape != current[0, position].shape:
                raise ValueError("O write has the wrong native dimension")
            edited = current.clone()
            edited[0, position] = (current[0, position].float() + delta.float()).to(current)
            seen["attention_write"] = edited[0, position].detach().clone()
            return edited

        def capture(_module, args):
            seen["mlp_input"] = gather_hook(args, position, up_path)
            raise CapturedBoundary

        stack.callback(model.get_submodule(o_path).register_forward_hook(replace).remove)
        stack.callback(model.get_submodule(up_path).register_forward_pre_hook(capture).remove)
        try:
            model(input_ids=inputs.input_ids, attention_mask=inputs.attention_mask, use_cache=False)
        except CapturedBoundary:
            pass
    if set(seen) != {"mlp_input", "attention_write"}:
        raise ValueError("Native O/MLP isolation boundary was not reached")
    return ReceiverInput(**seen)


def coefficient_change(factor: RankOne, clean: Tensor, edited: Tensor) -> Tensor:
    """Accumulate the native input displacement before projection in float64."""
    return ((edited.double() - clean.double()) @ factor.read.double()) * factor.active


@torch.no_grad()
def replay_mlp_receivers(
    clean: MLPBoundary,
    mlp_input: Tensor,
    activation,
    up: RankOne,
    down: RankOne,
    gate: RankOne,
    *,
    restore_up: bool = False,
):
    """Allow two declared branches, with all undecomposed and other writes clamped."""
    clean.require_parity(activation)
    if mlp_input.shape != clean.native_input.shape:
        raise ValueError("MLP receiver input shape changed")
    up_clean, gate_clean = (x.coefficient(clean.native_input) for x in (up, gate))
    du = coefficient_change(up, clean.native_input, mlp_input)
    if restore_up:
        du = torch.zeros_like(du)
    dg = coefficient_change(gate, clean.native_input, mlp_input)
    z_up = (clean.up.double() + du * up.write.double()).to(clean.up)
    z_gate = (clean.gate.double() + dg * gate.write.double()).to(clean.gate)
    hidden = activation(z_gate) * z_up
    down_clean = down.coefficient(clean.hidden).double()
    down_new = down_clean + coefficient_change(down, clean.hidden, hidden)
    up_new, gate_new = up_clean.double() + du, gate_clean.double() + dg
    if torch.equal(mlp_input, clean.native_input) and not torch.equal(hidden, clean.hidden):
        raise ValueError("Clean MLP replay changed the native hidden state")
    return {
        "up": (up_clean, up_new),
        "gate": (gate_clean, gate_new),
        "down": (down_clean, down_new),
    }
