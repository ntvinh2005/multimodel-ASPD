import torch
from transformers import Gemma2Config, Gemma2ForCausalLM

from aspd.multimodel.cli.trace_temporal_ab import design
from aspd.multimodel.v3.temporal_ab_corridor import ARMS, COMPONENTS, trace_ab


def test_ab_factorial_preserves_surface_role_and_numeric_controls():
    rows = list(design(10, "discovery"))
    assert len(rows) == 120
    groups = {r["group"] for r in rows}
    assert len(groups) == 10
    for group in groups:
        cohort = [r for r in rows if r["group"] == group]
        date = next(r for r in cohort if r["role"] == "date" and r["format"] == "day_first")
        code = next(
            r
            for r in cohort
            if r["role"] == "role_code"
            and r["label"] == date["label"]
            and r["format"] == "day_first"
        )
        day = next(r for r in cohort if r["role"] == "changed_day")
        year = next(r for r in cohort if r["role"] == "changed_year")
        assert date["prompt"][date["span"][0] :] == code["prompt"][code["span"][0] :]
        assert date["prompt"][date["span"][0] :] == day["prompt"][day["span"][0] :]
        assert date["prompt"][: date["span"][1]] == year["prompt"][: year["span"][1]]
        assert date["prompt"] != day["prompt"] != year["prompt"]


def test_ab_selective_restoration_preserves_clean_component_and_other_mediators():
    torch.manual_seed(7)
    cfg = Gemma2Config(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=23,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        max_position_embeddings=32,
    )
    cfg._attn_implementation = "eager"
    model = Gemma2ForCausalLM(cfg).eval()
    matrices = {c.matrix for c in COMPONENTS.values()}
    factors = {}
    for matrix in matrices:
        width = (16, 32) if matrix.matrix == "mlp_down" else (32, 16)
        if matrix.matrix == "v":
            width = (8, 16)
        factors[matrix] = tuple(torch.randn(8000, d) * 0.1 for d in width)
    rec = {"ids": [2, 4, 3, 9, 8], "source": [2], "positions": {"query": 4}}
    result, _ = trace_ab(model, rec, factors, dict.fromkeys(COMPONENTS, True), 8)
    ix = ARMS.index
    assert torch.equal(result["value"][0], result["value"][ix("restore_L22_V")])
    assert result["A"][ix("restore_A"), 2].item() == result["A"][0, 1].item()
    assert not torch.equal(result["L14_write"][ix("remove_B")], result["L14_write"][0])
    assert torch.equal(result["L14_write"][ix("restore_both")], result["L14_write"][ix("remove_B")])
    assert torch.equal(result["L19_mlp_output"][ix("restore_both")], result["L19_mlp_output"][0])
    for arm in ("remove_B_A", "remove_A"):
        assert result["A"][ix(arm), 2].item() == 0
