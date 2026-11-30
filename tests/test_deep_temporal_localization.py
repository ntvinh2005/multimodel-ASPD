from types import SimpleNamespace

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from aspd.multimodel.cli.localize_deep_temporal import competence, observations


def test_gate_does_not_pool_explicit_control_performance():
    cases = {}
    scores = []
    for i, (form, correct) in enumerate((("implicit_month", False), ("explicit", True))):
        key = f"case-{i}"
        cases[key] = {
            "operation": "start",
            "metadata": {"form": form},
            "mode": "literal",
            "family": key,
        }
        scores.append({"example": key, "correct": correct})
    assert competence(scores, cases, "implicit_month", "start")["literal"]["mean"] == 0


def test_source_uses_a_question_free_forward_and_native_token_coordinates():
    cfg = LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
    )
    cfg._attn_implementation = "eager"
    with torch.random.fork_rng():
        torch.manual_seed(71)
        model = LlamaForCausalLM(cfg).eval().requires_grad_(False)
    unit = SimpleNamespace(forward_model=model, text_backbone=model.model)
    case = {
        "id": "a",
        "family": "a",
        "variant": "base",
        "operation": "target",
        "prefix_anchor": "p",
        "query_anchor": "q",
        "metadata": {"fit_eligible": False},
        "models": {
            "smol": {
                "ids": [2, 5, 7, 11],
                "prefix_last": 2,
                "query": 3,
                "spans": {"reference": {"indices": [0, 1], "aligned_end_anchor": "r"}},
            }
        },
    }
    obs = dict((a["role"], (a, b)) for a, b in observations(unit, [case], "smol", "cpu"))
    assert set(obs) == {"completed_source", "query", "reference"}
    assert obs["completed_source"][0]["prefix_full_forward_disagreement"] < 1e-6
    assert obs["reference"][0]["exact_anchor"] == "r"
    assert obs["reference"][0]["token_id"] == 5
    assert not obs["query"][0]["discovery_fit_allowed"]
    assert obs["query"][1].shape == (2, 16)
