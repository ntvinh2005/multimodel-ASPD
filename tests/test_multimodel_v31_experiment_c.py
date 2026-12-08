from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import Olmo2ForCausalLM
from transformers.models.olmo2.modeling_olmo2 import apply_rotary_pos_emb

from aspd.multimodel.v3.experiment_c import ORDER, ExperimentC, resource_projection
from aspd.multimodel.v3.experiment_c_circuit import (
    ComponentEdit,
    edit_component_writes,
    frozen_support_replacement,
)
from aspd.multimodel.v3.experiment_c_data import related_count
from aspd.multimodel.v3.experiment_c_native import recovery
from aspd.multimodel.v3.hooks import freeze_backbone, logical_weight_bias
from aspd.multimodel.v3.model_owned import LocalCaptureBatch, ModelOwnedMain2B
from aspd.multimodel.v3.model_owned_checkpoint import ModelOwnedCheckpoint
from aspd.multimodel.v3.olmo2 import normalize_config, olmo_layout
from aspd.multimodel.v3.production_stream import ModelPoolInputs
from aspd.multimodel.v3.reconstruction import RankOneMatrixBank
from aspd.multimodel.v3.training_capture import capture_family_pool

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/multimodel/aspd_v3/experiment_c_olmo_milsub.yaml"


def _tiny(num_layers=2, initializer_range=0.02):
    config = normalize_config(
        {
            "model_type": "olmo2",
            "hidden_size": 16,
            "initializer_range": initializer_range,
            "intermediate_size": 24,
            "num_hidden_layers": num_layers,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "vocab_size": 64,
            "rope_parameters": {"rope_type": "default", "rope_theta": 500000},
            "attention_dropout": 0.0,
            "rms_norm_eps": 1e-6,
        }
    )
    config._attn_implementation = "eager"
    layouts = {
        key: olmo_layout(key, key, "1" * 40, config, tuple(range(num_layers))) for key in ORDER
    }
    model = Olmo2ForCausalLM(config)
    freeze_backbone(model)
    return config, model, layouts


def test_review_config_fails_all_training_stages_and_counts():
    config = ExperimentC.load(CONFIG)
    for mode in ("preflight", "pilot", "production"):
        with pytest.raises(PermissionError, match="is not authorized"):
            config.training_admission(
                mode, {}, git_sha="a" * 40, config_sha="b" * 64, evidence={}, steps=4
            )
    projection = resource_projection(config, used_bytes=0, exposures=100_007_936)
    assert projection["rank_one_parameters"] == 6_174_015_488
    assert config.selected_layers == tuple(range(7, 15))
    assert config.architecture["layer_mask_probability"] == 0
    assert sum(related_count(i) for i in range(5)) == 1024


def test_olmo_raw_projection_capture_and_exact_native_layer_replay():
    torch.manual_seed(0)
    cfg, model, registry = _tiny()
    layout = registry[ORDER[0]]
    ids = torch.tensor([[3, 4, 5, 6]])
    grid = ModelPoolInputs(((3, 4, 5, 6),), ((1, 1, 1, 1),), (0, 0, 0, 0), (0, 1, 2, 3))
    captured = capture_family_pool(model, layout, grid, pad_token_id=0, device=torch.device("cpu"))
    for target in layout.targets():
        weight, bias, _ = logical_weight_bias(model, target)
        expected = torch.nn.functional.linear(captured.matrix_inputs[target.key], weight, bias)
        torch.testing.assert_close(
            expected, captured.matrix_outputs[target.key], atol=1e-7, rtol=1e-6
        )
        assert (target.grounding_kind == "residual_pre") == (
            target.logical_name in ("q", "k", "v", "o")
        )
    layer = model.model.layers[0]
    with torch.inference_mode():
        x = model.model.embed_tokens(ids)
        pos = torch.arange(ids.shape[1]).unsqueeze(0)
        rope = model.model.rotary_emb(x, pos)
        attn = layer.self_attn

        def reshape(z):
            return z.view(1, 4, 2, 8).transpose(1, 2)

        q = reshape(attn.q_norm(attn.q_proj(x)))
        k = reshape(attn.k_norm(attn.k_proj(x)))
        v = reshape(attn.v_proj(x))
        q, k = apply_rotary_pos_emb(q, k, *rope)
        mask = torch.zeros(4, 4).masked_fill(torch.ones(4, 4, dtype=torch.bool).triu(1), -torch.inf)
        p = ((q @ k.transpose(-1, -2)) * (8**-0.5) + mask).softmax(-1)
        o = attn.o_proj((p @ v).transpose(1, 2).reshape(1, 4, 16))
        mid = x + layer.post_attention_layernorm(o)
        fp = layer.mlp.down_proj(
            torch.nn.functional.silu(layer.mlp.gate_proj(mid)) * layer.mlp.up_proj(mid)
        )
        expected = mid + layer.post_feedforward_layernorm(fp)
        result = model(ids, output_hidden_states=True, use_cache=False)
    assert cfg.rope_theta == 500000
    torch.testing.assert_close(captured.residual_pre[0], x, atol=1e-7, rtol=1e-6)
    torch.testing.assert_close(captured.residual_mid[0], mid, atol=1e-7, rtol=1e-6)
    torch.testing.assert_close(expected, result.hidden_states[1], atol=1e-7, rtol=1e-6)
    assert not torch.allclose(q, reshape(attn.q_proj(x)), atol=1e-5)


def test_fixed_support_replacement_and_causal_restore():
    _, model, registry = _tiny()
    target = registry[ORDER[0]].targets()[0]
    comp = RankOneMatrixBank((target,), 16)
    operator = next(iter(comp.components.values()))
    weight, _, _ = logical_weight_bias(model, target)
    with torch.no_grad():
        operator.V.copy_(torch.eye(16))
        operator.U.copy_(weight.T)
    ids = torch.tensor([[1, 4, 2]])
    baseline = model(ids, use_cache=False).logits
    valid = torch.ones(1, 3, dtype=torch.bool)
    with frozen_support_replacement(
        model,
        targets=(target,),
        factors=comp,
        support={"pre": torch.ones(1, 3, 16, dtype=torch.bool)},
        valid_anchors=valid,
    ):
        exact = model(ids, use_cache=False).logits
    torch.testing.assert_close(exact, baseline, atol=1e-7, rtol=1e-6)
    edit = ComponentEdit(target, 1, 0, torch.tensor(2.0), torch.eye(16)[0])
    restore = ComponentEdit(target, 1, 0, torch.tensor(-2.0), torch.eye(16)[0])
    with edit_component_writes(model, (edit,)):
        changed = model(ids, use_cache=False).logits
    assert not torch.allclose(changed[:, 1:], baseline[:, 1:])
    torch.testing.assert_close(changed[:, :1], baseline[:, :1], rtol=0, atol=0)
    with edit_component_writes(model, (edit, restore)):
        torch.testing.assert_close(
            model(ids, use_cache=False).logits, baseline, atol=1e-7, rtol=1e-6
        )
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())


def test_recovery_is_undefined_for_null_native_margin():
    row = dict(native_a=0.0, native_b=0.0, aspd_a=0.0, aspd_b=0.4)
    rows = [dict(row, family=k) for k in ("a", "b")]
    assert recovery(rows, minimum_native=0.01)["recovery"] is None
    rows = [{**r, "native_b": 0.2} for r in rows]
    assert recovery(rows, minimum_native=0.01)["recovery"] == pytest.approx(2)


def _distributed_worker(rank: int, init_file: str):
    import torch.distributed as dist

    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=f"file://{init_file}")
    try:
        torch.manual_seed(0)
        _, model, registry = _tiny(num_layers=8, initializer_range=0.2)
        key = ORDER[rank]
        config = SimpleNamespace(
            architecture=SimpleNamespace(
                model_order=ORDER,
                dictionary_size=16,
                batch_topk_k=2,
                pool_tokens=2,
                latent_tokens_per_model=2,
                packed_token_width=8,
                intra_model_layers=1,
                intra_model_heads=2,
                cross_model_layers=1,
                cross_model_heads=2,
                cross_model_width=8,
                feature_readout="mean",
            ),
            objective=SimpleNamespace(activation_objective_mode="full_only"),
            fingerprint=lambda: "synthetic-two-olmo",
        )
        owner = ModelOwnedMain2B(config, registry, key)
        owner.synchronize_shared_state_()
        assert owner.matrix_counts == {"pre": 64, "mid": 48}
        assert owner.shared_encoders["pre"].input_adapter.in_features == 11
        inputs = ModelPoolInputs(((2 + rank, 4, 6),), ((1, 1, 1),), (0, 0), (1, 2))
        captures = capture_family_pool(
            model, registry[key], inputs, device=torch.device("cpu"), pad_token_id=0
        )
        batch = LocalCaptureBatch(
            key,
            {"pre": captures.residual_pre, "mid": captures.residual_mid},
            captures.matrix_inputs,
            captures.matrix_outputs,
            torch.ones(1, 2, dtype=torch.bool),
        )
        _, sparse, _, binary = owner.encode(batch, update_statistics=False)
        for s in sparse.values():
            active = s.values > 0
            peers = [torch.empty_like(active) for _ in ORDER]
            dist.all_gather(peers, active)
            assert torch.equal(*peers)
        optimizer = torch.optim.Adam(owner.parameters(), lr=3e-4, betas=(0.9, 0.99))
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)

        def update():
            optimizer.zero_grad(set_to_none=True)
            terms = list(owner.internal_loss_terms(batch, binary))
            sum(loss * weight for _, _, loss, weight in terms).backward()
            assert any(p.grad is not None for p in owner.matrix_bank.parameters())
            assert all(p.grad is None for p in owner.shared_encoders.parameters())
            assert all(p.grad is None for p in model.parameters())
            scores, sparse_current, continuous, _ = owner.encode(batch, update_statistics=False)
            activation_terms = list(
                owner.activation_loss_terms(
                    batch,
                    scores,
                    sparse_current,
                    continuous,
                    auxk_may_be_active=False,
                )
            )
            sum(
                weight * (loss + 0.03125 * aux) for _, loss, aux, weight in activation_terms
            ).backward()
            owner.all_reduce_shared_gradients_()
            optimizer.step()
            scheduler.step()

        update()
        checkpoint = ModelOwnedCheckpoint(Path(init_file).parent / "olmo-checkpoints")
        common = {
            "model": owner,
            "optimizer": optimizer,
            "scheduler": scheduler,
            "config_fingerprint": config.fingerprint(),
            "config_file_sha256": "a" * 64,
            "dataset_manifest_sha256": "b" * 64,
        }
        saved = checkpoint.save(
            step=1, model_key=key, runtime_state={"accepted_exposures": 2}, **common
        )
        assert saved["status"] == "COMPLETE" and saved["world_size"] == 2
        update()
        expected = {name: value.clone() for name, value in owner.state_dict().items()}
        runtime, _ = checkpoint.load(
            path=checkpoint.root / "step-000000001", expected_model_key=key, **common
        )
        assert runtime["accepted_exposures"] == 2
        update()
        for name, value in owner.state_dict().items():
            assert torch.equal(value, expected[name]), name
    finally:
        dist.destroy_process_group()


def test_two_rank_olmo_support_and_internal_gradient(tmp_path):
    import torch.multiprocessing as mp

    mp.spawn(_distributed_worker, args=(str(tmp_path / "init"),), nprocs=2, join=True)


@pytest.mark.parametrize("binary", [True, False])
def test_olmo_indexed_dense_forward_and_gradient_parity(binary):
    from aspd.multimodel.v3.sparse_support import prepare_sparse_support

    torch.manual_seed(20261208)
    _, _, layouts = _tiny()
    target = next(t for t in layouts[ORDER[0]].targets() if t.logical_name == "mlp_down")
    bank = RankOneMatrixBank((target,), 16)
    x = torch.randn(2, 5, target.d_in, requires_grad=True)
    raw_code = torch.rand(2, 5, 16, requires_grad=True)
    support_mask = torch.rand_like(raw_code) > 0.7
    valid = torch.ones(2, 5, dtype=torch.bool)
    valid[-1, -1] = False
    probe = torch.randn(2, 5, target.d_out)
    observations = []
    for backend in ("indexed", "dense"):
        code = raw_code * support_mask
        y = bank.reconstruct(
            target.key,
            x,
            code,
            valid,
            code_semantics="binary_support" if binary else "continuous",
            support=prepare_sparse_support(code, valid, binary=binary),
            sparse_backend=backend,
        )
        parameters = (x, *bank.parameters()) if binary else (x, raw_code, *bank.parameters())
        observations.append((y, torch.autograd.grad((y * probe).sum(), parameters)))
    for indexed, dense in zip(
        (observations[0][0], *observations[0][1]),
        (observations[1][0], *observations[1][1]),
        strict=True,
    ):
        torch.testing.assert_close(indexed, dense, rtol=1e-5, atol=2e-6)
