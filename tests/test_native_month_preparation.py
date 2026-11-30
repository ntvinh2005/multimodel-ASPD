from types import SimpleNamespace

import pytest
import torch

from aspd.multimodel.cli.trace_native_month_preparation import (
    native_source_path,
    orthogonal_content,
    restore_native_output,
)


def test_within_family_orthogonal_control_is_algebraically_removed():
    code = torch.tensor([1.0, 0.0, 0.0])
    day = torch.tensor([1.0, 1.0, 0.0])
    raw = torch.tensor([4.0, 3.0, 2.0])
    result = orthogonal_content(raw, [code, day])
    torch.testing.assert_close(result, torch.tensor([0.0, 0.0, 2.0]))


@pytest.mark.parametrize("family", ("smol", "granite"))
def test_native_preparation_preserves_identity_and_replays_source_operations(family):
    from transformers import GraniteConfig, GraniteForCausalLM, LlamaConfig, LlamaForCausalLM

    config_type, model_type = {
        "smol": (LlamaConfig, LlamaForCausalLM),
        "granite": (GraniteConfig, GraniteForCausalLM),
    }[family]
    torch.manual_seed(31)
    cfg = config_type(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    cfg._attn_implementation = "eager"
    model = model_type(cfg).eval()
    unit = SimpleNamespace(text_backbone=model.model, forward_model=model)
    rec = {"ids": [2, 3, 9, 7, 8], "source": [1, 2], "positions": {"query": 4}}
    edit = torch.zeros(3, 16)
    edit[2, 0] = 1.0
    live = native_source_path(unit, rec, 0, 1, 3, 1, edit, mode="span")
    restored = native_source_path(unit, rec, 0, 1, 3, 1, edit, mode="span", restore=("attn", "mlp"))
    assert torch.equal(live["value"][0], live["value"][1])
    assert torch.equal(live["value"][0], restored["value"][0])
    assert not torch.equal(live["value"][2], restored["value"][2])
    assert not torch.allclose(live["value"][2], live["value"][0])
    unrelated = torch.arange(24.0).reshape(2, 4, 3)
    result = restore_native_output(unrelated, [1, 2])
    assert torch.equal(result[0, 1:3], result[1, 1:3])
    assert torch.equal(result[:, [0, 3]], unrelated[:, [0, 3]])


def test_confirmed_granite_scope_restores_only_written_receiver_arms():
    from aspd.multimodel.cli.trace_native_month_preparation import (
        GRANITE_SCOPE,
        native_restoration_arms,
    )

    actors, arms = native_restoration_arms(GRANITE_SCOPE, "day_first")
    assert actors == (("mlp",),)
    assert {"cross_content_residual", "cross_code_matched_norm", "matched_norm"} <= set(arms)
    assert native_restoration_arms(GRANITE_SCOPE, "iso")[0] == ()
