import pytest
import torch

from aspd.multimodel.v3.phase3n_native import factorial


def test_q_v_factorial_respects_both_restorations():
    base_v = torch.tensor([[0.2, 0.3], [-0.3, 0.4], [0.1, 0.2], [0.4, -0.2]])
    p0 = torch.tensor([0.7, 0.1, 0.1, 0.1])
    p1 = torch.tensor([0.1, 0.2, 0.3, 0.4])
    v_edit = torch.tensor([[0.9, -0.9], [0.5, 0.6]])
    modified = base_v.clone()
    modified[2:4] += v_edit
    obs = factorial(
        {"route": [p0, p0, p1], "message": [p0 @ base_v, p0 @ base_v, p1 @ base_v]},
        v_edit,
        v_edit,
        (0, 1),
        (2, 3),
    )
    torch.testing.assert_close(obs["joint"], p1 @ modified - p0 @ base_v)
    torch.testing.assert_close(obs["routing"], p1 @ base_v - p0 @ base_v)
    torch.testing.assert_close(obs["alternate_v"], p0 @ modified - p0 @ base_v)
    torch.testing.assert_close(obs["interaction"], (p1 - p0)[2:4] @ v_edit)
    assert float(obs["interaction"].norm()) > 0


def test_no_answer_after_reset_with_rotation():
    pytest.importorskip("transformers")
    from types import SimpleNamespace

    from transformers import LlamaConfig, LlamaForCausalLM

    from aspd.multimodel.v3.phase31b_native import routing_rows

    config = LlamaConfig(
        vocab_size=23,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
    )
    config._attn_implementation = "eager"
    unit_model = LlamaForCausalLM(config).eval()
    unit = SimpleNamespace(forward_model=unit_model, text_backbone=unit_model.model)
    output = routing_rows(
        unit, [1, 4, 6, 7], 1, 1, 3, [None, torch.arange(8).float()], device="cpu", use_deltas=True
    )
    assert torch.equal(output["message"][0], output["message"][1])
    assert torch.equal(output["route"][0], output["route"][1])
    assert not torch.equal(output["route"][1], output["route"][2])


def test_natural_projection_accepts_native_tensors():
    from aspd.multimodel.v3.phase3n_native import _direction

    assert _direction(torch.tensor([0.0, 1.0]), torch.tensor([0.0, 2.0]))[
        "signed_fraction"
    ] == pytest.approx(0.5)
