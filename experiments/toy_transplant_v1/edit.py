"""Static application of frozen donor rank-one terms to live recipient inputs."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from experiments.toy_amplify_v1.edit import physical_slots
from experiments.toy_completion_v1.core import module_for


@dataclass(frozen=True)
class Operator:
    v: torch.Tensor
    u: torch.Tensor
    input_bias: torch.Tensor | None = None
    to_recipient: torch.Tensor | None = None

    def write(self, x):
        read = x.float() @ self.v.T
        if self.input_bias is not None:
            read = read + self.input_bias
        update = read @ self.u
        return update if self.to_recipient is None else update @ self.to_recipient


def operators(tap, components, nodes):
    result = {}
    for (layer, matrix, token), ids in physical_slots(nodes).items():
        lin = module_for(tap, (layer, matrix))
        key = f"{tap.n}|{layer}|{matrix}"
        v = components.V[key][ids].detach().float()
        u = components.unit_u(key)[ids].detach().float()
        if (v.shape, u.shape) != ((len(ids), lin.in_features), (len(ids), lin.out_features)):
            raise ValueError(f"Incompatible donor factors at {key}")
        if not torch.isfinite(v).all() or not torch.isfinite(u).all():
            raise ValueError(f"Nonfinite donor factors at {key}")
        result[layer, matrix, token] = Operator(v, u)
    return result


def by_matrix(terms):
    result = {}
    for (layer, name, token), value in terms.items():
        result.setdefault((layer, name), []).append((token, value))
    return result


@torch.no_grad()
def apply(recipient, tokens, terms, strength, budgets=None, *, scales=None, replay=None, capture=None):
    if strength not in (0., .1, .25, .5, 1.):
        raise ValueError("Strength is outside the frozen grid")
    if strength == 0:
        return recipient.run(tokens)[0], {}
    writes = {}
    grouped = by_matrix(terms)
    for (layer, name, token), value in terms.items():
        lin = module_for(recipient, (layer, name))
        if not 0 <= token < tokens.shape[1] or value.v.shape[1] != lin.in_features or value.u.shape[1] != lin.out_features:
            raise ValueError("Recipient is not compatible at the homologous physical site")

    def edit(matrix, x, old):
        if matrix not in grouped:
            return None
        out = old.clone()
        for token, op in grouped[matrix]:
            key = (*matrix, token)
            delta = strength * op.write(x[:, token])
            if scales is not None:
                delta = delta * scales[key]
            if budgets is not None and budgets[key] is not None:
                magnitude = delta.norm(dim=-1)
                scale = torch.where(magnitude > 1e-10, budgets[key] / magnitude.clamp_min(1e-10), 0.)
                delta = delta * scale.unsqueeze(-1)
            if replay is not None and key in replay:
                delta = replay[key]
            out[:, token] = (old[:, token].float() + delta).to(old.dtype)
            if capture is not None and key in capture:
                capture[key] = out[:, token].float() - old[:, token].float()
            writes[key] = (out[:, token].float() - old[:, token].float()).norm(dim=-1)
        return out

    return recipient.run(tokens, edit=edit)[0], writes


def orthogonal(source, target):
    """Fit an affine orthogonal map between homologous unlabeled activations."""
    source_mean, target_mean = source.mean(0), target.mean(0)
    u, _, vh = torch.linalg.svd((source - source_mean).T @ (target - target_mean), full_matrices=False)
    return u @ vh, source_mean, target_mean


def alignment(weak, strong, tokens, terms, *, enabled=True):
    """Estimate coordinates on the first half and test fit on the second half."""
    if tokens.ndim != 2 or len(tokens) < 4:
        raise ValueError("Alignment needs a batch of token-ID sequences")
    result, measurements = {}, {}
    _, _, wx = weak.run(tokens, want_xy=True)
    _, _, sx = strong.run(tokens, want_xy=True)
    for (layer, name, pos), op in terms.items():
        key = (layer, name, pos)
        w_in, w_out = (x.reshape(*tokens.shape, -1)[:, pos].float() for x in wx[layer, name])
        s_in, s_out = (x.reshape(*tokens.shape, -1)[:, pos].float() for x in sx[layer, name])
        if w_in.shape != s_in.shape or w_out.shape != s_out.shape:
            raise ValueError(f"Incompatible calibration coordinates at {key}")
        cut = len(w_in) // 2
        base = (w_in[cut:] - s_in[cut:]).square().mean()
        effect = float(base.sqrt() / s_in[cut:].square().mean().sqrt().clamp_min(1e-8))
        if not enabled or effect < .25:
            result[key] = op
            measurements["|".join(map(str, key))] = {"relative_rmse": effect, "heldout_mse_ratio": None,
                                                    "aligned": False}
            continue
        rotation, w_mean, s_mean = orthogonal(w_in[:cut], s_in[:cut])
        out_rotation, _, _ = orthogonal(s_out[:cut], w_out[:cut])
        aligned = ((w_in[cut:] - w_mean) @ rotation + s_mean - s_in[cut:]).square().mean()
        ratio = float(aligned / base) if float(base) > 0 else 1.
        eligible = ratio <= .80
        result[key] = Operator(op.v @ rotation.T, op.u, (s_mean - w_mean @ rotation) @ op.v.T,
                               out_rotation) if eligible else op
        measurements["|".join(map(str, key))] = {"relative_rmse": effect, "heldout_mse_ratio": ratio,
                                                "aligned": eligible}
    return result, measurements
