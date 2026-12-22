import itertools

import torch
from torch.nn import functional as F

from aspd.multimodel.cli.probe_gemma4_uab_mlp_motif import (
    branch_interaction,
    select_controls,
)


def test_branch_matches_native_eight_way_finite_contrast():
    rng = torch.Generator().manual_seed(1113)

    def normal(*shape):
        return torch.randn(*shape, generator=rng, dtype=torch.float64)

    x = normal(6, 3)
    weights = [normal(5, 3), normal(5, 3), normal(3, 5)]
    factors = [(normal(2, 5), normal(2, 3)), (normal(2, 5), normal(2, 3)), (normal(2, 3), normal(2, 5))]
    observed = branch_interaction(x, x @ weights[0].T, *factors)
    expected = []
    for component in range(2):
        changes = [u[component, :, None] * v[component, None, :] for u, v in factors]
        mixed = torch.zeros_like(x)
        for ablate in itertools.product((0, 1), repeat=3):
            gate, up, down = [
                w - p * flag for w, p, flag in zip(weights, changes, ablate, strict=True)
            ]
            native = (F.gelu(x @ gate.T, approximate="tanh") * (x @ up.T)) @ down.T
            mixed += (-1) ** sum(ablate) * native
        expected.append(mixed)
    torch.testing.assert_close(observed, torch.stack(expected), rtol=5e-12, atol=5e-13)


def test_controls_match_joint_owner_and_matrix_norms():
    norms = torch.tensor([[2., 7., 9.], [2., 7., 12.], [2.1, 7., 9.], [2., 7., 8.8]])
    ids, errors = select_controls(norms, 2)
    assert ids == [0, 3, 2]
    assert 0 < errors[0] < errors[1]
