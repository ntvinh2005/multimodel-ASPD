"""Receiver-specific frozen-boundary interventions for Experiment C."""

from __future__ import annotations

import math
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from aspd.multimodel.posthoc.backend import MatrixHookSpec, ModelInputs
from aspd.multimodel.posthoc.comparison import edge_weight
from aspd.multimodel.posthoc.ids import ComponentId
from aspd.multimodel.posthoc.source_hooks import _first_tensor


@dataclass(frozen=True)
class RankOne:
    read: Tensor
    write: Tensor
    active: bool

    def coefficient(self, x: Tensor) -> Tensor:
        return (x.to(self.read.dtype) @ self.read) * self.active


@dataclass(frozen=True)
class MLPBoundary:
    native_input: Tensor
    gate: Tensor
    up: Tensor
    hidden: Tensor
    output: Tensor

    def require_parity(self, activation: Callable[[Tensor], Tensor]) -> None:
        if not torch.equal(activation(self.gate) * self.up, self.hidden):
            raise ValueError("Native gated MLP boundary does not reproduce the clean hidden state")


def activation_block(gate_module, up_module, down_module, parent):
    if (
        any(not isinstance(module, nn.Linear) for module in (gate_module, up_module, down_module))
        or getattr(parent, "gate_proj", None) is not gate_module
        or getattr(parent, "up_proj", None) is not up_module
        or getattr(parent, "down_proj", None) is not down_module
        or not callable(getattr(parent, "act_fn", None))
    ):
        raise ValueError("Unsupported native gated MLP module layout")
    return parent.act_fn


class CapturedBoundary(Exception):
    """Stop before any out-of-circuit downstream operation executes."""


def gather_hook(output, token, where):
    return _first_tensor(output, where)[0, token].detach().clone()


@torch.no_grad()
def capture_mlp(
    model: nn.Module, inputs: ModelInputs, gate_path: str, up_path: str, down_path: str
):
    if model.training or inputs.input_ids.shape[0] != 1 or inputs.anchor_count != 1:
        raise ValueError("Boundary capture requires one eval-mode example and one aligned anchor")
    token = int(inputs.anchor_token[0])
    gate, up, down = (model.get_submodule(path) for path in (gate_path, up_path, down_path))
    parent = model.get_submodule(down_path.rsplit(".", 1)[0])
    activation = activation_block(gate, up, down, parent)
    captures = {}
    with ExitStack() as stack:

        def read_input(_module, args):
            captures["native_input"] = gather_hook(args, token, gate_path)

        def verify_up_input(_module, args):
            if not torch.equal(captures["native_input"], gather_hook(args, token, up_path)):
                raise ValueError("Native gate and up projections have different inputs")

        def down_input(_module, args):
            captures["hidden"] = gather_hook(args, token, down_path)

        for name, module in (("gate", gate), ("up", up), ("output", down)):

            def save(_module, _args, output, *, name=name):
                captures[name] = gather_hook(output, token, name)
                if name == "output":
                    raise CapturedBoundary

            stack.callback(module.register_forward_hook(save).remove)
        stack.callback(gate.register_forward_pre_hook(read_input).remove)
        stack.callback(up.register_forward_pre_hook(verify_up_input).remove)
        stack.callback(down.register_forward_pre_hook(down_input).remove)
        try:
            model(input_ids=inputs.input_ids, attention_mask=inputs.attention_mask, use_cache=False)
        except CapturedBoundary:
            pass
    if set(captures) != {"native_input", "gate", "up", "hidden", "output"}:
        raise ValueError("MLP projection hooks failed to capture the native computation")
    boundary = MLPBoundary(**captures)
    boundary.require_parity(activation)
    return boundary, activation


def verify_edge(sender: ComponentId, receiver: ComponentId, outgoing: str, incoming: str) -> None:
    if (
        sender.model != receiver.model
        or sender.matrix.layer != receiver.matrix.layer
        or sender.matrix.matrix != outgoing
        or receiver.matrix.matrix != incoming
    ):
        raise ValueError("Unsupported edge for the requested isolated boundary")


@torch.no_grad()
def replay_mlp_edge(
    boundary: MLPBoundary,
    activation: Callable[[Tensor], Tensor],
    sender: RankOne,
    receiver: RankOne,
    *,
    branch: str,
    strength: float,
    sigma: float,
    donor_coefficient: float | None = None,
):
    """Intervene before the native nonlinearity and read only the selected recipient.

    All external projector outputs stay at their clean values. The optional
    isolated write composes the one changed Down component with the native
    clean output remainder, keeping native residuals and every nonreceiver
    contribution fixed. No new residual stream is forwarded.
    """
    if branch not in ("mlp_gate", "mlp_up"):
        raise ValueError("Supported senders are Gate and Up")
    if not math.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError("Patch strength must lie in [0, 1]")
    if donor_coefficient is not None and not math.isfinite(donor_coefficient):
        raise ValueError("Invalid donor coefficient")
    boundary.require_parity(activation)
    source = sender.coefficient(boundary.native_input)
    clean = receiver.coefficient(boundary.hidden)
    replacement = 0.0 if donor_coefficient is None else donor_coefficient
    if donor_coefficient is not None and not sender.active:
        raise ValueError("Donor transfer requires clean sender support in the recipient prompt")
    delta = strength * (replacement - source) * sender.write
    gate = boundary.gate + delta.to(boundary.gate) if branch == "mlp_gate" else boundary.gate
    up = boundary.up + delta.to(boundary.up) if branch == "mlp_up" else boundary.up
    hidden = activation(gate) * up
    altered = receiver.coefficient(hidden)
    isolated_output = boundary.output + ((altered - clean) * receiver.write).to(boundary.output)
    if strength == 0 and (
        not torch.equal(hidden, boundary.hidden)
        or not torch.equal(isolated_output, boundary.output)
    ):
        raise ValueError("Zero-intervention parity failed")
    effect = float(clean - altered)
    write_norm = float(receiver.write.float().norm())
    return {
        "sender_e": float(source),
        "receiver_clean_e": float(clean),
        "receiver_isolated_e": float(altered),
        "E": effect,
        "w": edge_weight(effect, write_norm, sigma),
        "receiver_write_norm": write_norm,
        "sigma": sigma,
        "native_input_change_norm": float((hidden.float() - boundary.hidden.float()).norm()),
        "isolated_output_change_norm": float(
            (isolated_output.float() - boundary.output.float()).norm()
        ),
        "source_active": sender.active,
        "receiver_active": receiver.active,
        "strength": strength,
        "donor_e": donor_coefficient,
    }


def capture_value_to_output(
    model: nn.Module,
    inputs: ModelInputs,
    value: MatrixHookSpec,
    output: MatrixHookSpec,
    source_position: int,
    target_position: int,
    sender: RankOne,
    strength: float,
    donor_coefficient: float | None,
):
    """Re-evaluate native masked attention with one V write changed at the earlier token."""
    verify_edge(ComponentId(value.matrix, 0), ComponentId(output.matrix, 0), "v", "o")
    if (
        value.output_slice is not None
        or output.output_slice is not None
        or model.training
        or inputs.input_ids.shape[0] != 1
        or not 0 <= source_position < target_position < inputs.input_ids.shape[1]
        or not bool(
            inputs.attention_mask[0, source_position] and inputs.attention_mask[0, target_position]
        )
        or value.module_path.rsplit(".", 1)[0] != output.module_path.rsplit(".", 1)[0]
    ):
        raise ValueError(
            "Expected two ordered, unmasked native token positions and separate V/O projections"
        )
    capture = {}
    with ExitStack() as stack:

        def value_input(_module, args):
            capture["e"] = sender.coefficient(gather_hook(args, source_position, value.module_path))

        def intervene(_module, _args, result):
            current = _first_tensor(result, value.module_path)
            delta = (
                strength
                * ((0.0 if donor_coefficient is None else donor_coefficient) - capture["e"])
                * sender.write
            )
            if strength == 0:
                return current
            result = current.clone()
            result[0, source_position] += delta.to(current)
            return result

        def read_output_input(_module, args):
            capture["o_x"] = gather_hook(args, target_position, output.module_path)
            raise CapturedBoundary

        module = model.get_submodule(value.module_path)
        stack.callback(module.register_forward_pre_hook(value_input).remove)
        stack.callback(module.register_forward_hook(intervene).remove)
        stack.callback(
            model.get_submodule(output.module_path)
            .register_forward_pre_hook(read_output_input)
            .remove
        )
        try:
            model(input_ids=inputs.input_ids, attention_mask=inputs.attention_mask, use_cache=False)
        except CapturedBoundary:
            pass
    if "o_x" not in capture or "e" not in capture:
        raise ValueError("Native attention V/O alignment failed")
    return capture


@torch.no_grad()
def replay_value_edge(
    model,
    inputs,
    value,
    output,
    source_position,
    target_position,
    sender,
    receiver,
    *,
    strength,
    sigma,
    donor_coefficient=None,
):
    """Isolate a cross-token V contribution to one O component via native attention.

    Native Q/K, RoPE, softmax, masking and other values come from the identical
    clean prompt. The O pre-hook stops before the output projection. The only
    returned changed coefficient is the specified O recipient at the later token.
    """
    if not math.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError("Invalid patch strength")
    if donor_coefficient is not None and (
        not sender.active or not math.isfinite(donor_coefficient)
    ):
        raise ValueError("Donor transfer requires finite donor signal and clean sender support")
    args = (model, inputs, value, output, source_position, target_position, sender)
    clean = capture_value_to_output(*args, 0, None)
    patched = capture_value_to_output(*args, strength, donor_coefficient)
    if strength == 0 and not torch.equal(clean["o_x"], patched["o_x"]):
        raise ValueError("Zero-strength native attention replay is not deterministic")
    baseline = receiver.coefficient(clean["o_x"])
    intervened = receiver.coefficient(patched["o_x"])
    effect = float(baseline - intervened)
    norm = float(receiver.write.float().norm())
    return {
        "sender_e": float(clean["e"]),
        "receiver_clean_e": float(baseline),
        "receiver_isolated_e": float(intervened),
        "E": effect,
        "w": edge_weight(effect, norm, sigma),
        "receiver_write_norm": norm,
        "sigma": sigma,
        "source_active": sender.active,
        "receiver_active": receiver.active,
        "strength": strength,
        "source_position": source_position,
        "target_position": target_position,
        "donor_e": donor_coefficient,
    }
