from datetime import date
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from transformers import Gemma2Config, Gemma2ForCausalLM, LlamaConfig, LlamaForCausalLM
from transformers.models.granite.configuration_granite import GraniteConfig
from transformers.models.granite.modeling_granite import GraniteForCausalLM

from aspd.multimodel.cli.trace_temporal_month import capture
from aspd.multimodel.v3 import deep_temporal_design as design
from aspd.multimodel.v3.deep_temporal import (
    ValueEdit,
    contrast_projection,
    joint_receiver_replay,
    nearest_target,
    paired_bootstrap,
    sequence_log_probability,
    validate_families,
)


def test_design_independent_families_and_exact_counterfactuals():
    groups = {k: list(design.generate(k)) for k in ("discovery", "heldout")}
    signatures = {x: y for k in groups for x, y in design.signatures(k).items()}
    assert [len({r["family"] for r in v}) for v in groups.values()] == [10, 24]
    validate_families([*groups["discovery"], *groups["heldout"]], signatures)
    for rows in groups.values():
        cases = {}
        for row in rows:
            assert row["options"][row["correct_index"]] == row["answer"]
            if row["mode"] == "forced":
                key = (row["family"], row["variant"], row["operation"])
                cases.setdefault(key, set()).add(row["correct_index"])
        assert all(p == {0, 1} for p in cases.values())


def test_scoring_uses_every_token_and_family_resampling():
    z = torch.tensor([[0.0, 3.0, 1.0], [1.0, 2.0, 4.0]])
    result = sequence_log_probability(z, [1, 2])
    assert result == pytest.approx(
        sum(float(x.log_softmax(0)[i]) for x, i in zip(z, [1, 2], strict=True))
    )
    x = paired_bootstrap([*([("a", 1.0)] * 20), ("b", 0.0)])
    assert x["mean"] == 0.5 and x["n"] == 2
    assert (
        contrast_projection([0.0, 2.0], np.array([0.0, 0.0]), [0.0, 1.0], noise_floor=0.01)[
            "signed_fraction"
        ]
        == 2.0
    )
    assert (
        nearest_target(
            [2, 1], {"a": [0, 1], "r": [2, 0], "o": [0, 2], "joint": [2, 1]}, noise_floor=0.1
        )["winner"]
        == "joint"
    )
    assert (
        nearest_target([2, 1], {"a": [2, 1.001], "joint": [2, 1]}, noise_floor=0.1)["winner"]
        is None
    )


@pytest.mark.parametrize(
    "cls, lm",
    [
        (LlamaConfig, LlamaForCausalLM),
        (Gemma2Config, Gemma2ForCausalLM),
        (GraniteConfig, GraniteForCausalLM),
    ],
)
def test_fixed_routing_operand_recombination_and_restoration(cls, lm):
    cfg = cls(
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
        torch.manual_seed(73)
        model = lm(cfg).eval().requires_grad_(False)
    unit = SimpleNamespace(forward_model=model, text_backbone=model.model)
    ids = [2, 3, 4, 5, 6]
    attention = capture(unit, ids, "cpu")[0][1]
    q = 4
    a = ValueEdit(2, (1,), attention.message(2, q, (1,))[0] + 0.15)
    b = ValueEdit(2, (2,), attention.message(2, q, (2,))[0] - 0.05)
    record, error = joint_receiver_replay(unit, ids, 1, q, attention, a, b, "cpu")
    assert error < 1e-6
    for key in ("attention_write", "mlp_write", "block_output"):
        torch.testing.assert_close(record["reference_only"][key], record["restore_offset"][key])
        torch.testing.assert_close(record["offset_only"][key], record["restore_reference"][key])
    clean = record["clean"]["attention_write"]
    torch.testing.assert_close(
        record["joint"]["attention_write"] - clean,
        record["reference_only"]["attention_write"]
        + record["offset_only"]["attention_write"]
        - 2 * clean,
        atol=1e-6,
        rtol=1e-5,
    )
    with pytest.raises(ValueError, match="overlap"):
        joint_receiver_replay(unit, ids, 1, q, attention, a, a, "cpu")


def test_t1_inclusive_dates():
    if not design.EXPERIMENT.startswith("t1"):
        pytest.skip("T1-specific fixture")
    assert design.month_interval(2024, 2)[1] == date(2024, 2, 29)
    assert design.month_interval(2100, 2)[1] == date(2100, 2, 28)
    rows = [
        r
        for r in design.generate("discovery")
        if r["family"] == "t1-discovery-00"
        and r["operation"] == "duration"
        and r["mode"] == "literal"
    ]
    values = {r["variant"]: r["metadata"] for r in rows}
    assert values["day_at_start-words"]["duration"] == 1
    assert values["implicit_month-iso"]["interval"] == values["explicit_base-iso"]["interval"]
    a, b = values["explicit_base-iso"]["interval"]
    assert values["explicit_start_edit-iso"]["interval"][1] == b
    assert values["explicit_end_edit-iso"]["interval"][0] == a


def test_t2_joint_is_reserved():
    if not design.EXPERIMENT.startswith("t2"):
        pytest.skip("T2-specific fixture")
    for split in ("discovery", "heldout"):
        rows = list(design.generate(split))
        assert not any(r["metadata"].get("cell") == "joint" for r in design.fitting_rows(rows))
        blocks = {}
        for row in rows:
            if row["metadata"].get("form") == "relative":
                assert (
                    design.fmt(
                        date.fromisoformat(row["metadata"]["target"]), row["metadata"]["format"]
                    )
                    not in row["prefix"]
                )
                if row["operation"] == "target" and row["mode"] == "literal":
                    key = row["family"], row["metadata"]["format"]
                    blocks.setdefault(key, {})[row["metadata"]["cell"]] = row["metadata"]
        for block in blocks.values():
            joint = block["joint"]["target"]
            assert joint not in {
                block[arm][key]
                for arm in ("reference_only", "offset_only")
                for key in ("reference", "target")
            }
            assert block["base"]["target"] == block["equivalent_target"]["target"]


def test_temporal_direction_cannot_determine_the_correct_target_order():
    for split in ("discovery", "heldout"):
        balance = {}
        for row in design.generate(split):
            m = row["metadata"]
            if (
                row["operation"] == "target"
                and row["mode"] == "literal"
                and m.get("form") == "relative"
            ):
                key = (row["family"], m["cell"], m["format"])
                balance.setdefault(key, []).append(m["foil_delta"])
        assert balance and all(sorted(x) == [-1, 1] for x in balance.values())
