from collections import Counter

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from aspd.multimodel.posthoc.backend import ModelInputs
from aspd.multimodel.posthoc.endpoint_binding import replay_mlp_receivers, replay_receiver_input
from aspd.multimodel.posthoc.interval_isolation import MLPBoundary, RankOne, capture_mlp
from aspd.multimodel.v3.endpoint_binding import BACKGROUND, FAMILIES, examples
from aspd.multimodel.v3.temporal_aspd_receiver_paths import replay_output_component


def test_factorial_uses_independent_values_and_pairs_at_fixed_second():
    grouped = list(examples(610364089))
    assert Counter(group[0]["split"] for group in grouped) == FAMILIES
    allocated = {key: set() for key in FAMILIES}
    for group in grouped:
        split = group[0]["split"]
        assert len(group) == 24
        for row in group:
            m = row["metadata"]
            allocated[split].update(
                v
                for v in (m["first_mentioned"], m["second_mentioned"], *(m["earlier_pair"] or ()))
                if v is not None
            )
            for span in row["spans"]:
                assert row["prompt"][span["start"] : span["stop"]]
        for domain in ("temporal", "price"):
            cases = {m["condition"]: m for r in group if (m := r["metadata"])["domain"] == domain}
            a, b = cases["multi_reference"], cases["multi_swapped_first"]
            assert a["second_mentioned"] == b["second_mentioned"]
            assert a["earlier_pair"][1] == b["earlier_pair"][1]
            assert a["first_mentioned"] == b["earlier_pair"][0]
            assert b["first_mentioned"] == a["earlier_pair"][0]
            assert (
                cases["reference"]["absolute_difference"]
                == cases["translated"]["absolute_difference"]
            )
    assert allocated["discovery"].isdisjoint(allocated["heldout"])
    assert set(BACKGROUND["discovery"]).isdisjoint(BACKGROUND["heldout"])


def test_restoration_clamps_only_up_keeps_selected_gate_live():
    initial = torch.tensor([1.0, 1.0])
    hidden = torch.tensor([1.0, 2.0])
    clean = MLPBoundary(initial, initial, hidden, hidden, hidden)
    receiver = RankOne(torch.tensor([1.0, 0.0]), torch.tensor([1.0, 0.0]), True)
    gate = RankOne(torch.tensor([0.0, 1.0]), torch.tensor([1.0, 0.0]), True)
    activation = torch.nn.Identity()
    changed = torch.tensor([2.0, 3.0])
    replay = replay_mlp_receivers(clean, changed, activation, receiver, receiver, gate)
    restored = replay_mlp_receivers(
        clean, changed, activation, receiver, receiver, gate, restore_up=True
    )
    assert replay["down"][0] == 1 and replay["down"][1] == 6
    assert restored["down"][1] == 3
    assert restored["gate"][1] == replay["gate"][1]
    assert restored["up"][0] == restored["up"][1]
    no_op = replay_mlp_receivers(clean, initial, activation, receiver, receiver, gate)
    assert all(torch.equal(a, b) for a, b in no_op.values())


def test_native_llama_o_replay_matches_independent_experiment_b_hook():
    torch.manual_seed(8)
    net = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=48,
            hidden_size=16,
            intermediate_size=24,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
        )
    ).eval()
    tokens = [1, 3, 2, 4, 19]
    ids = torch.tensor([tokens])
    target = 3
    inputs = ModelInputs(ids, torch.ones_like(ids), torch.tensor([0]), torch.tensor([target]))
    root = "model.layers.0"
    opath = root + ".self_attn.o_proj"
    paths = [root + ".mlp." + name + "_proj" for name in ("gate", "up", "down")]
    clean, _ = capture_mlp(net, inputs, *paths)
    edit = torch.randn(16) * 0.2
    no_op = replay_receiver_input(net, inputs, opath, paths[1], torch.zeros_like(edit))
    intervened = replay_receiver_input(net, inputs, opath, paths[1], edit)
    reference = replay_output_component(net, tokens, 0, target, edit[None, :], device="cpu")
    assert torch.equal(no_op.mlp_input, clean.native_input)
    torch.testing.assert_close(intervened.mlp_input, reference["mlp_up"][1], rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(
        intervened.attention_write, reference["attn"][1], rtol=1e-6, atol=1e-6
    )
    assert not torch.equal(no_op.mlp_input, intervened.mlp_input)
    with pytest.raises(ValueError, match="same decoder layer"):
        replay_receiver_input(net, inputs, opath, paths[1].replace("layers.0", "layers.1"), edit)
