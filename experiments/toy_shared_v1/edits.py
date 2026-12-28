"""Token-local native rank-one edits and coefficient replay."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from experiments.toy_distributed_v1.intervene import by_matrix


@dataclass(frozen=True)
class Slot:
    matrix: tuple
    ids: list
    token: int
    support: torch.Tensor
    v: torch.Tensor
    u: torch.Tensor

    def read(self, x):
        return (x[:, self.token].float() @ self.v.T) * self.support


def slots(arm, nodes, token, other):
    output = {}
    for matrix, ids in by_matrix(nodes).items():
        site = arm.tap.site_of[matrix[1]]
        g = arm.gates["ER"][site][:, token, ids] & other.gates["ER"][site][:, token, ids]
        v, u = arm.factors[matrix]
        output[matrix] = Slot(matrix, ids, token, g, v[ids], u[ids])
    return output


def clean_coeff(arm, shape):
    return {j: s.read(arm.inputs["ER"][j]) for j, s in shape.items()}


def donor_delta(arm, shape, donor):
    return {j: s.read(arm.inputs[donor][j]) - s.read(arm.inputs["ER"][j]) for j, s in shape.items()}


def unit_random(shape, seed):
    rng = torch.Generator().manual_seed(seed)
    return {j: torch.nn.functional.normalize(torch.randn(s.u.shape[1], generator=rng), dim=0).to(s.u.device)
            for j, s in shape.items()}


def run_edit(arm, *, inject=(), clamp=(), lesion=(), capture=None):
    """Each edit is (slots, coefficients, norm-control directions)."""
    capture = capture or {}
    values = {}

    def edit(matrix, x, output):
        if matrix in capture:
            values[matrix] = capture[matrix].read(x)
        revised = None
        for operation, banks in (("inject", inject), ("clamp", clamp), ("lesion", lesion)):
            for shape, value, directions in banks:
                if matrix not in shape:
                    continue
                s = shape[matrix]
                if operation == "inject":
                    delta = value[matrix]
                elif operation == "clamp":
                    delta = value[matrix] - s.read(x)
                else:
                    delta = -s.read(x)
                write = delta @ s.u
                if directions is not None:
                    write = write.norm(dim=-1, keepdim=True) * directions[matrix]
                if revised is None:
                    revised = output.clone()
                revised[:, s.token] += write.to(output.dtype)
        return revised

    logits = arm.tap.run(arm.tokens["ER"], edit=edit)[0]
    return arm.score(logits), values
