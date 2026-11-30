"""Native attention-message patch parity with tiny frozen model fixtures."""

from types import SimpleNamespace

import pytest
import torch
from transformers import (
    Gemma2Config,
    Gemma2ForCausalLM,
    GraniteConfig,
    GraniteForCausalLM,
    LlamaConfig,
    LlamaForCausalLM,
)

from aspd.multimodel.posthoc.ids import MatrixId
from aspd.multimodel.v3.temporal_context_attention import (
    capture_receiver,
    content_delta,
    patch_receiver,
    span_message,
)


@pytest.mark.parametrize(
    "key,config,model_type",
    [
        ("gemma", Gemma2Config, Gemma2ForCausalLM),
        ("smol", LlamaConfig, LlamaForCausalLM),
        ("granite", GraniteConfig, GraniteForCausalLM),
    ],
)
def test_receiver_local_patch_reconstructs_native_attention(key, config, model_type):
    torch.manual_seed(17)
    model = model_type(config(
        hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2,
        num_key_value_heads=1, head_dim=8, max_position_embeddings=64, vocab_size=45,
    )).eval()
    model.set_attn_implementation("eager")
    spec = SimpleNamespace(matrix=MatrixId(key, 1, "o"), module_path="model.layers.1.self_attn.o_proj")
    recipient, donor = [1, 2, 3, 4], [1, 10, 3, 4]
    clean, drift = capture_receiver(model, spec, recipient, "cpu")
    alternate, _ = capture_receiver(model, spec, donor, "cpu")
    assert drift < 1e-7
    assert torch.count_nonzero(clean.weights[:, 0, 1:]) == 0
    source = (1, 2)
    rec_message = span_message(clean, 3, source)
    donor_message = span_message(alternate, 3, source)
    cross = content_delta(rec_message, donor_message)
    assert torch.allclose(content_delta(rec_message, rec_message), torch.zeros_like(cross), atol=1e-7)
    result = patch_receiver(model, spec, recipient, 3, clean.head_output[3].flatten(),
                            torch.ones(16), {"noop": torch.zeros_like(cross), "cross": cross}, "cpu")
    assert result["noop"]["projection_delta"] == result["noop"]["applied_l2"] == 0
    assert result["cross"]["applied_l2"] > 0
    assert result["cross"]["projection_delta"] == pytest.approx(
        result["cross"]["reference_projection_delta"], abs=1e-7)
    with pytest.raises(ValueError, match="strict prefix"):
        span_message(clean, 3, (3,))
