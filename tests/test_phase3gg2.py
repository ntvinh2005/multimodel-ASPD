import torch

from aspd.multimodel.v3.phase3gg2 import probabilities, rotate, split_delta, weighted_values


def test_grouped_values_and_reconstruction():
    value = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    p = torch.tensor([0.2, 0.4, 0.6, 0.8])
    actual = weighted_values(p, value, 4).reshape(4, 2)
    torch.testing.assert_close(actual, p[:, None] * value[[0, 0, 1, 1]])
    target = torch.tensor([2.5, -3.0])
    sum_active, remainder = split_delta(target, torch.tensor([[1.0, -0.5], [2.0, -1.5]]))
    torch.testing.assert_close(sum_active + remainder, target)


def test_rope_and_mask_reference():
    class Attn:
        scaling = 0.5
        attn_logit_softcapping = 2.0

    q = torch.tensor([1.0, 2.0])
    c, s = torch.zeros_like(q), torch.ones_like(q)
    torch.testing.assert_close(rotate(q, c, s), torch.tensor([-2.0, 1.0]))
    keys = torch.tensor([[1.0, 0.0], [0.0, 1.0], [10.0, 10.0]])
    masked = torch.tensor([0.0, 0.0, -torch.inf])
    r = (q, keys, keys, c, s, masked)
    p = probabilities(Attn(), r, torch.zeros((2, 2)))
    assert torch.equal(p[0], p[1])
    assert torch.count_nonzero(p[:, 2]) == 0
    torch.testing.assert_close(p.sum(dim=-1), torch.ones(2))
