import numpy as np
import torch

from experiments.toy_final_v1.run import overflow_identity, retained_overflow


def test_hybrid_preserves_both_accepted_overflow_role_scales():
    accepted = {12: torch.tensor([1., 0.]), (12, "relay"): torch.tensor([.7, 0.]), 13: torch.zeros(2)}
    candidate = {12: torch.ones(2), (12, "receiver"): torch.ones(2), 13: torch.ones(2),
                 (13, "relay"): torch.tensor([.3, .4])}
    final = retained_overflow(accepted, candidate)
    assert (12, "receiver") not in final
    assert final[12] is accepted[12] and final[12, "relay"] is accepted[12, "relay"]
    assert final[13] is candidate[13] and final[13, "relay"] is candidate[13, "relay"]


def test_bitwise_audit_distinguishes_equal_argmax_from_equal_logits():
    a = np.array([[[4., 1., -.5], [2., 4., .5]]], dtype=np.float32)
    b = a.copy()
    b[0, 0, 1] = np.nextafter(b[0, 0, 1], np.float32(2.))
    p = np.stack((a.argmax(-1), a.argmax(-1)), axis=-1)
    got = overflow_identity({"incumbent": {"overflow": a, "digits": p},
                             "hybrid": {"overflow": b, "digits": p}})
    assert got == {"inputs": 2, "identical_logits": 1, "identical_predictions": 2, "all_bit_exact": False}
