from datetime import date
from types import SimpleNamespace

import pytest
import torch
from transformers import Gemma2Config, Gemma2ForCausalLM, LlamaConfig, LlamaForCausalLM
from transformers.models.granite.configuration_granite import GraniteConfig
from transformers.models.granite.modeling_granite import GraniteForCausalLM

from aspd.multimodel.cli.evaluate_temporal_convergence import (
    capture,
    corridor,
    fraction,
    projection,
    render,
    value_message,
)
from aspd.multimodel.v3.temporal_receiver_paths import replay_receiver_layer


def test_span_controls_hold_the_iso_digit_string_fixed():
    cases = list(
        render(
            "heldout/00",
            "heldout",
            (date(2084, 3, 13), date(2084, 7, 13)),
            "Date: ",
            "Which month?",
            "Record: ",
        )
    )
    rows = {(r["role"], r["format"], r["label"]): r for r in cases}
    assert len(rows) == len(cases)
    for role, fmt, label in (
        ("date", "iso", 3),
        ("day_number", "iso", 3),
        ("code", "iso", 3),
        ("date", "day_first", 3),
        ("verb", "day_first", 3),
    ):
        row = rows[role, fmt, label]
        a, b = row["span"]
        assert row["prompt"][a:b].lower() == ("03" if fmt == "iso" else "march")
    assert rows["date", "iso", 3]["prompt"] != rows["day_number", "iso", 3]["prompt"]
    assert rows["numeric_answer", "iso", 3]["answers"] == ["03", "07"]


@pytest.mark.parametrize(
    "config,model_type",
    [
        (LlamaConfig, LlamaForCausalLM),
        (GraniteConfig, GraniteForCausalLM),
        (Gemma2Config, Gemma2ForCausalLM),
    ],
)
def test_receiver_isolated_source_path(config, model_type):
    cfg = config(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
    )
    cfg._attn_implementation = "eager"
    with torch.random.fork_rng():
        torch.manual_seed(17)
        native = model_type(cfg).eval().requires_grad_(False)
    unit = SimpleNamespace(forward_model=native, text_backbone=native.model)
    row = {
        "ids": [2, 3, 4, 5, 6, 7],
        "source": [1, 2],
        "positions": {"query": 5, "date_completion": 3},
    }
    clean, _, _ = capture(unit, row, 2, 2, "cpu")
    change = torch.ones(16) * 0.04
    vals, states = corridor(
        unit, row, 0, 2, 2, torch.stack([torch.zeros_like(change), change]), "cpu"
    )
    torch.testing.assert_close(vals[0], vals[1])
    torch.testing.assert_close(vals[0], clean["value"], atol=1e-6, rtol=1e-5)
    assert len(states) == 2
    delta = vals[2] - vals[0]
    routed = value_message(clean["mass"], delta)
    assert routed.norm() > 0
    restored_delta = delta.clone()
    restored_delta[-1] = 0
    restored = value_message(clean["mass"], restored_delta)
    torch.testing.assert_close(
        routed - restored, clean["mass"][-1] * delta[-1], atol=1e-7, rtol=1e-5
    )
    out = replay_receiver_layer(
        unit,
        row["ids"],
        2,
        2,
        5,
        [torch.zeros_like(routed), routed, restored],
        device="cpu",
        use_deltas=True,
    )
    torch.testing.assert_close(out["mlp_write_before"][0], out["mlp_write_before"][1])
    assert (out["mlp_write_before"][2] - out["mlp_write_before"][0]).norm() > 0


def test_projection_and_signed_fraction():
    x = torch.tensor([1.0, 2.0, 3.0])
    b = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    torch.testing.assert_close(projection(x, b), torch.tensor([1.0, 2.0, 0.0]))
    assert fraction(-x, x) == -1.0
    assert fraction(x, torch.zeros_like(x)) is None


def test_rank_one_source_intervention_and_multitoken_receiver_baseline():
    from aspd.multimodel.cli.evaluate_temporal_convergence import score
    from aspd.multimodel.cli.measure_temporal_convergence_aspd import component_corridor
    from aspd.multimodel.cli.validate_temporal_convergence_answers import patched_margins

    cfg = LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
    )
    cfg._attn_implementation = "eager"
    with torch.random.fork_rng():
        torch.manual_seed(33)
        model = LlamaForCausalLM(cfg).eval().requires_grad_(False)
    unit = SimpleNamespace(forward_model=model, text_backbone=model.model)
    row = {
        "ids": [2, 3, 4, 5, 6, 7],
        "source": [1, 2],
        "positions": {"query": 5, "date_completion": 3},
        "answers": [[19, 20], [19, 21]],
    }
    spec = SimpleNamespace(
        matrix=SimpleNamespace(layer=0),
        module_path="model.layers.0.self_attn.v_proj",
        output_slice=None,
        d_out=8,
    )
    arguments = (model, row, spec, 2, 2, (torch.ones(8) * 0.035, torch.arange(16) * 0.02))
    active = component_corridor(*arguments, True, None, "cpu", 13)
    inactive = component_corridor(*arguments, False, None, "cpu", 13)
    torch.testing.assert_close(active["values"][0], active["values"][1])
    assert (active["values"][2] - active["values"][0]).norm() > 0
    torch.testing.assert_close(
        inactive["values"], inactive["values"][:1].expand_as(inactive["values"])
    )
    scores = patched_margins(unit, row, 2, 2, torch.zeros(2, 4), "cpu")
    torch.testing.assert_close(
        scores, torch.full((2,), score(unit, row, "cpu")), atol=1e-6, rtol=1e-5
    )


def test_probe_reports_missing_training_months_separately():
    import numpy as np

    from aspd.multimodel.cli.report_temporal_convergence import probe

    labels = np.asarray([1, 1, 3, 3])
    train = np.asarray([[1.0, 0.0], [0.8, 0.0], [0.0, 1.0], [0.0, 0.8]])
    assert probe(train, labels, np.asarray([[1.0, 0.0], [0.0, 1.0]]), [1, 3], [3, 10]) == [1, None]
