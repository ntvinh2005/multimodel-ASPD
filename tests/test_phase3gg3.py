import torch

from aspd.multimodel.v3.phase3gg3 import contribution, normalized_effect, repeat_ids


def test_clean_and_mixed_batches_share_geometry():
    clean = [1, 2, 3]
    donor = [1, 7, 3]
    x = repeat_ids(clean)
    y = repeat_ids(clean, donor)
    assert len(x) == len(y) and x[0] == y[0] and y[1] == donor
    assert all(len(row) == 3 for row in [*x, *y])


def test_signed_transport_is_invariant_to_value_factor_orientation():
    weights = torch.tensor([0.2, 0.4, 0.6, 0.8])
    write = torch.arange(1.0, 5.0)
    receiver = torch.arange(1.0, 9.0)
    a = contribution(weights, -0.75 * write, 2)
    b = contribution(weights, 0.75 * (-write), 2)
    torch.testing.assert_close(a, b)
    e, floor = normalized_effect(receiver, a, 0.25)
    assert e < 0
    assert abs(e) > 10 * floor
