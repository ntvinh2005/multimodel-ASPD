from types import SimpleNamespace

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from aspd.multimodel.cli.trace_temporal_month import capture
from aspd.multimodel.v3.phase31b_native import routing_rows


def test_q_edit_preserves_native_peers_and_source_kv():
    config = LlamaConfig(
        vocab_size=40,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
    )
    config._attn_implementation = "eager"
    with torch.random.fork_rng():
        torch.manual_seed(431)
        model = LlamaForCausalLM(config).eval().requires_grad_(False)
    unit = SimpleNamespace(forward_model=model, text_backbone=model.model)
    values = []

    def remember(_module, _input, output):
        values.append(output[0, -1, 8:16].detach().clone())

    ids = [2, 3, 4, 5, 6]
    handle = model.model.layers[1].self_attn.q_proj.register_forward_hook(remember)
    try:
        clean, _ = capture(unit, ids, "cpu")
        capture(unit, [2, 3, 4, 9, 6], "cpu")
    finally:
        handle.remove()
    result = routing_rows(unit, ids, 1, 1, 4, values, device="cpu")
    torch.testing.assert_close(result["route"][0], clean[1].weights[1, -1])
    torch.testing.assert_close(result["message"][0], clean[1].head_output[-1, 1])
    assert torch.equal(result["route"][0], result["route"][1])
    assert float((result["route"][2] - result["route"][0]).norm()) > 0
