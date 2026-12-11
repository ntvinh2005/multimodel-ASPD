from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from aspd.multimodel.cli.experiment_c2 import verify_native_boundaries
from aspd.multimodel.v3.experiment_c2 import (
    CaptureBoundaryBridge,
    change_capture_boundaries,
    ordered_anchor_sha256,
)
from aspd.multimodel.v3.hooks import freeze_backbone
from aspd.multimodel.v3.production_stream import ModelPoolInputs
from tests.test_multimodel_v3_2b import _tiny_registry


@pytest.mark.parametrize("restore_mid", (False, True))
def test_paired_native_boundary_and_matrix_invariance(restore_mid):
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=32,
            hidden_size=4,
            intermediate_size=6,
            num_hidden_layers=1,
            num_attention_heads=1,
            num_key_value_heads=1,
        )
    )
    freeze_backbone(model)
    after = replace(
        _tiny_registry()["smol"],
        layers=(0,),
        num_hidden_layers=1,
        residual_pre_suffix="self_attn.q_proj",
        residual_mid_suffix="mlp.gate_proj",
        output_projection_pre=True,
    )
    before = change_capture_boundaries(after, restore_mid=restore_mid)
    pool = ModelPoolInputs(((1, 5, 6), (8, 7, 4)), ((1, 1, 1),) * 2, (0, 0, 1, 1), (0, 1, 0, 1))
    a, b = verify_native_boundaries(
        model, before, after, pool, pad_id=0, device=torch.device("cpu")
    )
    assert a.residual_pre[0].shape == b.residual_pre[0].shape == (1, 4, 4)
    assert not torch.equal(a.residual_pre[0], b.residual_pre[0])
    assert torch.equal(a.residual_mid[0], b.residual_mid[0]) == (not restore_mid)
    for old, new in zip(after.targets(), before.targets(), strict=True):
        assert new == replace(old, grounding_module_candidates=new.grounding_module_candidates)
        if old.logical_name == "o":
            assert new.grounding_kind == "residual_pre"


def test_reference_initialization_and_runtime_fail_closed():
    expected = [{"model": "smol", "sha256": "test"}]
    bridge = object.__new__(CaptureBoundaryBridge)
    bridge.matched = SimpleNamespace(
        reference_manifest={
            "initial_common_state_by_rank": expected,
            "runtime": {"backend": "indexed"},
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
        },
        reference_review={"experiment_c1": {"shared_encoder_initial_sha256": "shared"}},
    )
    bridge.verify_initialization(expected, "shared", {"backend": "indexed"})
    with pytest.raises(PermissionError, match="initialization or execution"):
        bridge.verify_initialization(expected, "changed", {"backend": "indexed"})
    with pytest.raises(PermissionError, match="initialization or execution"):
        bridge.verify_initialization(expected, "shared", {"backend": "dense"})


def test_ordered_step_identity_rejects_reordering_and_join_collision():
    assert ordered_anchor_sha256(("a", "bc")) != ordered_anchor_sha256(("ab", "c"))
    bridge = object.__new__(CaptureBoundaryBridge)
    bridge.matched = SimpleNamespace(
        reference_rows=[{"ordered_anchor_ids_sha256": ordered_anchor_sha256(("a", "bc"))}],
    )
    bridge.verify_order(1, ("a", "bc"))
    with pytest.raises(ValueError, match="differ from C1-A"):
        bridge.verify_order(1, ("bc", "a"))
