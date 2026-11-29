import pytest
import torch

from aspd.multimodel.v3.temporal_attention_edges import AttentionSlice


def fixture():
    prob = torch.tensor([
        [[1., 0., 0.], [.25, .75, 0.], [.1, .2, .7]],
        [[1., 0., 0.], [.5, .5, 0.], [.3, .6, .1]],
    ])
    vals = torch.tensor([[[1., 2.], [4., 0.], [0., 1.]]])
    head_out = (prob @ vals).transpose(0, 1)
    return AttentionSlice(prob, vals, head_out)


def test_native_reconstruction_and_receiver_local_removal():
    snapshot = fixture()
    assert snapshot.verify() == 0.0
    replaced = snapshot.substitute(0, 2, (0, 1))
    # Independent reference retains exactly the third message.
    torch.testing.assert_close(replaced, snapshot.weights[0, 2, 2] * snapshot.values[0, 2])
    torch.testing.assert_close(snapshot.head_output, snapshot.reconstructed())
    with pytest.raises(ValueError, match="causal"):
        snapshot.message(0, 1, (2,))


def test_donor_span_swap_preserves_recipient_routing_mass_and_other_head():
    snapshot = fixture()
    clean = snapshot.head_output.clone()
    donor_message, donor_mass, _ = snapshot.message(1, 2, (0, 1))
    patch = snapshot.substitute(0, 2, (0,), (donor_message, donor_mass))
    independent = (snapshot.weights[0, 2, 0] * donor_message / donor_mass
                   + sum(snapshot.weights[0, 2, j] * snapshot.values[0, j] for j in (1, 2)))
    torch.testing.assert_close(patch, independent)
    torch.testing.assert_close(snapshot.head_output, clean)
    torch.testing.assert_close(snapshot.substitute(0, 2, (0,), strength=0), clean[2, 0])


def test_native_bridge_fails_closed_on_mismatched_output():
    s = fixture()
    with pytest.raises(ValueError, match="reconstruction"):
        AttentionSlice(s.weights, s.values, s.head_output + .1).verify()


@pytest.mark.parametrize("family", ["gemma2", "llama", "granite"])
def test_receiver_patch_matches_actual_small_attention(family):
    from importlib import import_module
    from types import SimpleNamespace

    from aspd.multimodel.cli.trace_temporal_month import backward, capture, patched

    name = {"gemma2": "Gemma2", "llama": "Llama", "granite": "Granite"}[family]
    config = getattr(import_module(f"transformers.models.{family}.configuration_{family}"), name + "Config")
    model_type = getattr(import_module(f"transformers.models.{family}.modeling_{family}"), name + "ForCausalLM")
    cfg = config(vocab_size=40, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                 num_attention_heads=4, num_key_value_heads=2, head_dim=8)
    cfg._attn_implementation = "eager"
    with torch.random.fork_rng():
        torch.manual_seed(7)
        model = model_type(cfg).eval().requires_grad_(False)
    unit = SimpleNamespace(forward_model=model, text_backbone=model.model)
    ids, answers = [2, 3, 4, 5], [[6], [7]]
    clean, logits = capture(unit, ids, "cpu")
    assert len(clean) == 2
    destination = 3
    base = clean[0].head_output[destination, 1]
    meta = {"layer": 0, "head": 1, "receiver_index": destination}
    replacement = clean[0].substitute(1, destination, (1,))
    out = list(patched(unit, ids, [(meta, base), (meta, replacement)], answers, "cpu"))
    assert out[0]["patched_margin"] == pytest.approx(float(logits[6]-logits[7]), abs=5e-6)
    assert abs(out[0]["patched_margin"] - out[1]["patched_margin"]) > 1e-8
    assert set(backward(unit, ids, answers, {"query": destination}, "cpu")) == {(0, "query"), (1, "query")}


def test_isolated_value_component_changes_exact_o_receiver_with_gqa():
    from aspd.multimodel.v3.temporal_value_receivers import isolated_value_receiver

    native = fixture()
    coeff = torch.tensor([2.0, 0.0])
    writes = torch.tensor([[0.2, 0.4], [0.7, -0.1]])
    read = torch.tensor([[1.0, -2.0, 3.0, 0.5], [-1.0, 2.0, 0.0, 1.0]])
    support = torch.tensor([True, False])
    clean, delta = isolated_value_receiver(native, 1, 2, coeff, writes, read, support)
    modified_message = native.values[:, 1] - coeff[0] * writes[0]
    replacement = []
    for head in range(2):
        base = sum(
            native.weights[head, 2, pos] * native.values[0, pos] for pos in (0, 2)
        )
        replacement.append(base + native.weights[head, 2, 1] * modified_message[0])
    expected = read[0] @ torch.cat(replacement)
    torch.testing.assert_close(clean[0] + delta[0, 0], expected)
    torch.testing.assert_close(delta[1], torch.zeros_like(delta[1]))
    torch.testing.assert_close(delta[:, 1], torch.zeros_like(delta[:, 1]))
    torch.testing.assert_close(native.head_output, native.reconstructed())
    disabled = isolated_value_receiver(native, 1, 2, coeff, writes, read, support, strength=0)
    torch.testing.assert_close(disabled[0], clean)
    torch.testing.assert_close(disabled[1], torch.zeros_like(delta))


def test_local_receiver_layer_replay_recomputes_then_restores_mlp_write():
    from types import SimpleNamespace

    from transformers import LlamaConfig, LlamaForCausalLM

    from aspd.multimodel.cli.trace_temporal_month import capture
    from aspd.multimodel.v3.temporal_receiver_paths import replay_receiver_layer

    cfg = LlamaConfig(vocab_size=40, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=8)
    cfg._attn_implementation = "eager"
    with torch.random.fork_rng():
        torch.manual_seed(7)
        model = LlamaForCausalLM(cfg).eval().requires_grad_(False)
    unit = SimpleNamespace(forward_model=model, text_backbone=model.model)
    ids, head, receiver = [2, 3, 4, 5], 1, 3
    trace, _ = capture(unit, ids, "cpu")
    here = trace[0]
    output = replay_receiver_layer(
        unit, ids, 0, head, receiver,
        [here.head_output[receiver, head], here.substitute(head, receiver, (1,))],
        device="cpu",
    )
    for key in output:
        torch.testing.assert_close(output[key][0], output[key][1])
    assert (output["mlp_write_before"][0] - output["mlp_write_before"][2]).norm() > 0
    torch.testing.assert_close(output["attention_write"][2], output["attention_write"][4])
    torch.testing.assert_close(output["mlp_write_after"][4], output["mlp_write_before"][0])
    local_mlp_delta = output["mlp_write_before"][2] - output["mlp_write_before"][0]
    torch.testing.assert_close(output["layer_write"][2] - output["layer_write"][4], local_mlp_delta)


def test_output_rank_one_write_replay_keeps_clean_arm_and_other_tokens_fixed():
    from transformers import LlamaConfig, LlamaForCausalLM

    from aspd.multimodel.v3.temporal_aspd_receiver_paths import replay_output_component

    config = LlamaConfig(vocab_size=32, hidden_size=24, intermediate_size=48, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=6)
    with torch.random.fork_rng():
        torch.manual_seed(13)
        model = LlamaForCausalLM(config).eval().requires_grad_(False)
    edit = torch.randn(24, generator=torch.Generator().manual_seed(7))
    observed = replay_output_component(
        model, [2, 3, 4, 5], 1, 2, torch.stack([torch.zeros(24), edit]), device="cpu"
    )
    for matrix in observed:
        torch.testing.assert_close(observed[matrix][0], observed[matrix][1])
    torch.testing.assert_close(observed["attn"][2]-observed["attn"][0], edit)
    assert (observed["mlp_down"][2]-observed["mlp_down"][0]).norm() > 0
