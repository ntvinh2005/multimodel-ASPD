import torch

from aspd.multimodel.cli.trace_month_component import families, matched_change
from aspd.multimodel.v3.temporal_month_corridor import restore_site, trace_month_corridor


def test_month_component_families_are_independent_across_splits():
    rows = list(families())
    discovery = {d for _, split, pair, _ in rows if split == "discovery" for d in pair}
    heldout = {d for _, split, pair, _ in rows if split == "heldout" for d in pair}
    assert len(discovery) == 16 and len(heldout) == 48
    assert not discovery & heldout
    assert len({d.month for d in heldout}) == 12
    assert all(
        a.day == b.day and a.year == b.year and a.month != b.month for _, _, (a, b), _ in rows
    )


def test_restoration_only_changes_the_selected_native_token():
    baseline = torch.arange(12.0).reshape(4, 3)
    current = baseline[None].expand(2, -1, -1).clone()
    current[1] += 5
    restored = restore_site(current, baseline, 1)
    torch.testing.assert_close(restored[:, 1], baseline[1].expand(2, -1))
    torch.testing.assert_close(restored[:, [0, 2, 3]], current[:, [0, 2, 3]])
    torch.testing.assert_close(
        matched_change(torch.tensor([3.0, 4.0]), 2), torch.tensor([1.2, 1.6])
    )


def test_native_gemma_corridor_clean_recovery_and_restoration():
    from transformers import Gemma2Config, Gemma2ForCausalLM

    torch.manual_seed(41)
    cfg = Gemma2Config(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=18,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        max_position_embeddings=32,
        sliding_window=8,
    )
    cfg._attn_implementation = "eager"
    model = Gemma2ForCausalLM(cfg).eval()
    rec = {"ids": [2, 4, 3, 9, 8], "source": [1, 2], "positions": {"query": 4}}
    edit = torch.zeros(3, 16)
    edit[2, 0] = 1.5
    live = trace_month_corridor(model, rec, 17, 1, edit)
    restored = trace_month_corridor(model, rec, 17, 1, edit, restore=(15, "mlp"))
    assert live["outside_v_max_delta"] == 0
    assert torch.equal(live["value"][0], live["value"][1])
    assert torch.equal(live["value"][0], restored["value"][0])
    assert not torch.allclose(live["value"][0], live["value"][2])
    assert not torch.equal(live["value"][2], restored["value"][2])
    assert torch.equal(live["value"][:, 0], live["value"][0, 0].expand(3, -1))


def test_active_month_design_uses_only_late_month_pairs():
    from aspd.multimodel.cli.trace_month_component import active_families

    groups = list(active_families())
    assert len(groups) == 32
    late_pairs = [pair for _, _, pair, *_ in groups]
    assert len({d.year for pair in late_pairs for d in pair}) == 32
    assert all(a.month in range(9, 13) and b.month in range(9, 13) for a, b in late_pairs)
    assert all(early.month <= 8 for _, _, _, _, _, early, _ in groups)
    heldout_pairs = {
        tuple(sorted(d.month for d in pair)) for _, split, pair, *_ in groups if split == "heldout"
    }
    assert len(heldout_pairs) == 6
