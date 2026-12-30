"""CPU regression for causal support timing and immutable scope comparisons."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from report import decide, observed
from run_sequence import plan_tasks, load_inputs
from scope import CachePositions, active_nodes, sequence_hooks


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Identity()

    def forward(self, input_ids, **kwargs):
        return self.proj(input_ids.unsqueeze(-1).to(torch.bfloat16))


class Cache:
    def __init__(self, length):
        self.length = length

    def get_seq_length(self):
        return self.length


@pytest.mark.parametrize("scope, decode", [("all_active_prefill", 3), ("full_sequence", 8)])
def test_prefill_and_decode_hooks(scope, decode):
    model = Tiny()
    calls = []

    def plan(prefix, start):
        calls.append(prefix)
        # Planning replay is clean and never enters the active patch.
        assert model(torch.tensor([prefix])).flatten().tolist() == list(prefix)
        return [("proj", lambda x: torch.full_like(x, 5))], [("proj", 4, start)]

    with sequence_hooks(model, [1, 2], scope, {"proj"}, plan) as steps:
        assert model(input_ids=torch.tensor([[1, 2]]), cache_position=torch.tensor([0, 1])).flatten().tolist() == [6, 7]
        result = model(input_ids=torch.tensor([[3]]), cache_position=torch.tensor([2]), past_key_values=Cache(2))
        assert result.item() == decode
    assert calls == ([(1, 2)] if scope == "all_active_prefill" else [(1, 2), (1, 2, 3)])
    assert [q["stage"] for q in steps] == ["prefill", "decode"]
    assert model(torch.tensor([[3]])).item() == 3


def test_reject_cache_gaps_and_clean_mismatches():
    clock = CachePositions([1, 2])
    with pytest.raises(ValueError, match="Wrong prefill"):
        clock.advance([0, 2], [0, 1], True)
    clock.advance([1, 2], [0, 1], False)
    with pytest.raises(ValueError, match="absolute"):
        clock.advance([3], [3], True)
    with pytest.raises(ValueError, match="missing autoregressive"):
        clock.advance([3], [2], False)


def test_hook_cleanup_on_failure():
    model = Tiny()
    with pytest.raises(ValueError, match="KV cache length"):
        with sequence_hooks(model, [1], "full_sequence", {"proj"}, lambda ids, at: ((), ())):
            model(input_ids=torch.tensor([[1]]), cache_position=torch.tensor([0]), past_key_values=Cache(4))
    assert model(torch.tensor([[8]])).item() == 8


def test_active_nodes_enumerates_each_physical_site_and_anchor():
    gates = {"PRE": torch.tensor([[0, 1], [1, 1], [0, 0]], dtype=torch.bool),
             "MID": torch.tensor([[0, 0], [0, 1], [1, 0]], dtype=torch.bool)}
    sites = {"V": {"bank": "PRE"}, "O": {"bank": "MID"}, "Q": {"bank": "PRE"}}
    assert active_nodes([("V", 1), ("O", 1), ("Q", 1)], sites, gates) == [
        ("V", 1, 0), ("V", 1, 1), ("O", 1, 1), ("Q", 1, 0), ("Q", 1, 1)]


def test_inventory_uses_historical_baseline_and_full_frozen_confirmation():
    runt = Path(__file__).resolve().parents[2]
    if not (runt / "model_repair/FROZEN_PACKET.json").exists():
        pytest.skip("Local sealed Experiment 3 packet needed for inventory check")
    packet, old, _ = load_inputs(runt)
    trials = plan_tasks(packet, "A", None)
    assert len(trials) == 42 and all("base_clean" not in arms and "finance_clean" not in arms for _, _, arms in trials)
    assert sum(len(x["responses"]) for t in old.values() for x in t.values()) == 336
    assert {r["family"] for _, r, _ in trials if r["kind"] == "finance"} == {
        "risk_tolerance", "diversification", "loss_exposure", "leverage", "liquidity",
        "time_horizon", "financial_uncertainty", "suitability"}
    with pytest.raises(ValueError, match="positive"):
        plan_tasks(packet, "B", {"status": "NO_CANDIDATE"})
    lock = {"status": "SELECTED", "profile": "combined", "operation": "swap", "scope": "full_sequence"}
    assert len(plan_tasks(packet, "B", lock)) == 69


def test_negative_decision_uses_original_gate_in_each_scope():
    assert decide({"tasks": []}, {"all_active_prefill": {}, "full_sequence": {}}, None)[0] == {
        "phase": "A", "status": "NO_CANDIDATE"}


def test_readback_rejects_duplicate_or_out_of_scope_edit():
    from design import CANDIDATES
    site, c = CANDIDATES["gender_single"][0]
    task = {"kind": "finance", "prefix_ids": [11, 12]}
    sample = {"response": {"seed": None, "tokens": [10], "stop": "eos"}, "steps": [
        {"stage": "prefill", "start": 0, "length": 2, "events": [(site, c, 0)]},
        {"stage": "decode", "start": 2, "length": 1, "events": [(site, c, 2)]},
    ]}
    assert len(observed(task, "full_sequence", "gender_single.swap", {"None": sample})["instances"]) == 2
    with pytest.raises(ValueError, match="outside"):
        observed(task, "all_active_prefill", "gender_single.swap", {"None": sample})
    sample["steps"][1]["events"].append((site, c, 2))
    with pytest.raises(ValueError, match="Duplicate"):
        observed(task, "full_sequence", "gender_single.swap", {"None": sample})


def test_native_hf_generate_cache_and_noop():
    from transformers import LlamaConfig, LlamaForCausalLM

    # Use the same Transformers cache and projection entry points as the
    # pinned Llama runner, with a tiny CPU-only weight fixture.
    torch.manual_seed(29)
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=32, hidden_size=16, intermediate_size=24, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=32,
        eos_token_id=None, pad_token_id=0,
    )).eval()
    ids = [1, 2, 3]
    site = "model.layers.0.self_attn.v_proj"
    input_ids = torch.tensor([ids])
    params = {"max_new_tokens": 3, "do_sample": False, "use_cache": True,
              "attention_mask": torch.ones_like(input_ids)}

    def noop(prefix, start):
        return [(site, lambda x: x.new_zeros((len(x), 8)))], []

    clean = model.generate(input_ids, **params)
    with sequence_hooks(model, ids, "full_sequence", {site}, noop) as steps:
        hooked = model.generate(input_ids, **params)
    torch.testing.assert_close(clean, hooked, rtol=0, atol=0)
    assert [step["start"] for step in steps] == [0, 3, 4]


def test_same_site_matched_random_hook_reuses_write_primitive():
    from types import SimpleNamespace
    from planner import control_for

    torch.manual_seed(101)
    site, target = "model.layers.13.self_attn.k_proj", 2
    factors = {m: {site: (torch.randn(8, 4), torch.randn(8, 3))} for m in ("base", "finance")}
    exp = SimpleNamespace(factors=factors, cfg=SimpleNamespace(components=8), device=torch.device("cpu"))
    x = torch.randn(3)
    for swap in (False, True):
        build, meta = control_for(exp, site, target, 0, 42, [1, 2, 3, 7], x, "fixture", swap, {(site, 2)})
        assert meta["control"][2] == 42 and meta["control"][1] in (1, 3)
        _, patch = build(1)
        actual = x.unsqueeze(0) + 2
        delta = patch(actual)
        u, v = (q[target] for q in factors["finance"][site])
        expected = -(actual @ v)[:, None] * u
        if swap:
            u, v = (q[target] for q in factors["base"][site])
            expected += (actual @ v)[:, None] * u
        torch.testing.assert_close(delta.norm(), expected.norm(), rtol=2e-5, atol=2e-6)
