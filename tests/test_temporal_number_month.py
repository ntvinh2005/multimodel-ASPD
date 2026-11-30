"""Check A2 numerical-token alignment and recipient-fixed substitutions."""

from types import SimpleNamespace

import pytest
import torch
from transformers import Gemma2Config, Gemma2ForCausalLM

from aspd.multimodel.cli.measure_temporal_number_month import native_o_write
from aspd.multimodel.posthoc.ids import MatrixId
from aspd.multimodel.v3.temporal_attention_edges import AttentionSlice
from aspd.multimodel.v3.temporal_number_month import families, native_number_span
from aspd.multimodel.v3.temporal_number_month_attention import capture_layers, span_delta


def test_family_crosses_two_months_with_three_identical_day_choices():
    rows = next(families("discovery", 172651))
    keyed = {r["condition"]: r for r in rows}
    for day in range(3):
        a, b = keyed[f"n{day}_m0"], keyed[f"n{day}_m1"]
        assert a["day"] == b["day"]
        assert a["month"] != b["month"]
        assert len(a["prompt"][slice(*a["number_span"])]) == 2
    assert keyed["nonmonth"]["boundaries"].keys() == {"complete", "number"}


def test_native_span_handles_separate_digits_and_rejects_spill():
    assert native_number_span("12 July", [(0, 1), (1, 2), (2, 7)], [0, 2]) == [0, 1]
    assert native_number_span(" 12 July", [(0, 3), (3, 8)], [1, 3]) == [0]
    with pytest.raises(ValueError, match="overlap"):
        native_number_span("12 July", [(0, 3), (3, 7)], [3, 5])


def test_span_swap_uses_recipient_weights_not_donor_routing():
    weights = torch.tensor([[[0.4, 0.6]], [[0.25, 0.75]]]).repeat(1, 3, 1)
    rec = AttentionSlice(weights, torch.tensor([[[1.0], [2.0]]]), torch.zeros(3, 2, 1))
    donor = AttentionSlice(weights.flip(-1), torch.tensor([[[6.0], [9.0]]]), torch.zeros(3, 2, 1))
    expected = torch.tensor([[0.4 * 5 + 0.6 * 7], [0.25 * 5 + 0.75 * 7]])
    assert torch.allclose(span_delta(rec, 2, [0, 1], donor, [0, 1]), expected)
    assert not torch.count_nonzero(span_delta(rec, 2, [0, 1], rec, [0, 1]))
    with pytest.raises(ValueError, match="strict-prefix"):
        span_delta(rec, 1, [1])


def test_multilayer_native_capture_agrees_with_eager_attention():
    torch.manual_seed(19)
    net = Gemma2ForCausalLM(
        Gemma2Config(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            vocab_size=32,
        )
    ).eval()
    net.set_attn_implementation("eager")
    specs = {
        i: SimpleNamespace(
            matrix=MatrixId("gemma", i, "o"), module_path=f"model.layers.{i}.self_attn.o_proj"
        )
        for i in range(2)
    }
    rec, errors = capture_layers(net, [1, 2, 3, 4], specs, "cpu")
    donor, _ = capture_layers(net, [1, 7, 8, 4], specs, "cpu")
    assert errors == {0: 0, 1: 0}
    assert all(span_delta(rec[i], 3, [1, 2], donor[i], [1, 2]).norm() > 0 for i in specs)


def test_native_o_cast_floor_repeats_the_actual_projection():
    module = torch.nn.Linear(2, 2, bias=True, dtype=torch.bfloat16)
    trace = SimpleNamespace(head_output=torch.tensor([[[0.5, 2.0]]], dtype=torch.bfloat16))
    zero, zero_error = native_o_write(trace, 0, torch.zeros(1, 2), module)
    assert torch.equal(zero, torch.zeros(2))
    assert torch.equal(zero_error, torch.zeros(2))
    change, error = native_o_write(trace, 0, torch.tensor([[0.1, 0.07]]), module)
    actual = module(torch.tensor([[0.5, 2.0], [0.6, 2.07]], dtype=torch.bfloat16)).float()
    assert torch.equal(change, actual[1] - actual[0])
    assert torch.allclose(change - error, module.weight.float() @ torch.tensor([0.1, 0.07]))
