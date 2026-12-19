from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from aspd.multimodel.v3.model_owned import SharedSiteEncoder
from aspd.multimodel.v3.model_owned_checkpoint import ModelOwnedCheckpoint
from aspd.multimodel.v3.staged_aspd import DenseWarmup, dense_losses, encoder_modules, gram_rank


def test_dense_difference_uses_common_coordinates_and_both_gradients():
    first = torch.tensor([[[1.0]], [[3.0]]], requires_grad=True)
    second = torch.tensor([[[0.5]], [[1.5]]], requires_grad=True)
    truth = first.detach().clone()
    target = truth - 1
    _, native, delta = dense_losses(
        first, truth, second, target, weight=0.1, relative_floor=1e-6, world=2,
    )
    torch.testing.assert_close(native, torch.tensor(0.0))
    torch.testing.assert_close(delta, torch.tensor(0.125))
    a, b = torch.autograd.grad(delta, (first, second))
    torch.testing.assert_close(a, -b)
    assert torch.count_nonzero(a) == 2
    assert gram_rank(torch.ones(4, 2), centered=True) == 0
    assert gram_rank(torch.ones(4, 2), centered=False) == pytest.approx(1)
    assert gram_rank(torch.eye(4), centered=True) == pytest.approx(3)
    assert gram_rank(torch.eye(4), centered=False) == pytest.approx(4)


class TinyLocal(nn.Linear):
    def forward(self, activations):
        return super().forward(activations[0]).unsqueeze(2)


def two_owner_round_trip(rank, rendezvous, root):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=rendezvous)
    try:
        torch.manual_seed(7)
        model = nn.Module()
        model.layout = SimpleNamespace(hidden_size=4)
        model.layer_count = 1
        model.model_order = ("reference", "target")
        model.local_model_key = key = model.model_order[rank]
        config = SimpleNamespace(
            architecture=SimpleNamespace(
                packed_token_width=4, cross_model_width=4, encoder_mixer="hierarchical_linear",
                dictionary_size=8, feature_readout="mean",
            ),
            optimization=SimpleNamespace(
                seed=0, encoder_lr=1e-3, activation_decoder_lr=1e-3, betas=(0.9, 0.99), weight_decay=0.0,
            ),
        )
        model.local_encoders = nn.ModuleDict({site: TinyLocal(4, 4) for site in ("pre", "mid")})
        model.shared_encoders = nn.ModuleDict({
            site: SharedSiteEncoder(config, model_order=model.model_order, device="cpu", dtype=torch.float32)
            for site in ("pre", "mid")
        })
        model.physical = nn.Linear(4, 4)
        sparse = torch.optim.Adam(model.parameters())
        dense = DenseWarmup(model, config, {"dense_difference_weight": 0.1, "dense_energy_relative_floor": 1e-6})
        values = torch.randn(1, 4, 4) + 0.1 * rank
        capture = SimpleNamespace(
            valid_anchors=torch.ones(1, 4, dtype=torch.bool), activations={"pre": (values,), "mid": (values + 2,)},
        )
        result = dense.backward(capture, pool_scale=1.0)
        assert result["dense_difference"] > 0
        assert model.physical.weight.grad is None
        assert all(site.readout.output.weight.grad is None for site in model.shared_encoders.values())
        assert model.local_encoders["pre"].weight.grad.norm() > 0
        assert dense.heads["pre"].weight.grad.norm() > 0
        dense.optimizer.step()
        dense.optimizer.zero_grad(set_to_none=True)
        assert not sparse.state
        dense.finish()
        encoders = nn.ModuleList(encoder_modules(model))
        frozen = {name: value.clone() for name, value in encoders.state_dict().items()}
        for site in model.shared_encoders.values():
            site.readout.output(values).square().mean().backward()
        model.physical(values).square().mean().backward()
        sparse.step()
        for name, value in encoders.state_dict().items():
            assert torch.equal(value, frozen[name])
        assert all(parameter.grad is None for parameter in encoders.parameters())
        scheduler = torch.optim.lr_scheduler.LambdaLR(sparse, lambda _: 1)
        common = {"config_fingerprint": "staged-test", "config_file_sha256": "c" * 64,
                  "dataset_manifest_sha256": "d" * 64}
        for model_only in (True, False):
            manager = ModelOwnedCheckpoint(f"{root}/{model_only}", verified_rolling=True, model_only=model_only)
            manager.save(step=2, model=model, optimizer=sparse, scheduler=scheduler, model_key=key,
                         runtime_state={"dense_steps": 1, "sparse_steps": 1}, **common)
            checkpoint, = manager.complete_checkpoints()
            runtime, manifest = manager.load_model_only(path=checkpoint, model=model,
                                                       expected_model_key=key, **common)
            assert runtime["sparse_steps"] == 1
            if model_only:
                assert manifest["checkpoint_kind"] == "MODEL_ONLY"
                with pytest.raises(ValueError, match="cannot resume"):
                    manager.load(path=checkpoint, model=model, optimizer=sparse, scheduler=scheduler,
                                 expected_model_key=key, **common)
    finally:
        dist.destroy_process_group()


def test_two_owner_warmup_freezing_and_checkpoints(tmp_path):
    mp.spawn(two_owner_round_trip, args=(f"file://{tmp_path}/rdzv", str(tmp_path)), nprocs=2)


def test_staged_continuation_requires_both_matches_and_faithfulness():
    import copy

    from aspd.multimodel.v3.staged_aspd import compare_heldout

    criteria = {
        "minimum_relative_dictionary_gain": 0.1, "maximum_fvu_increase": 0.02,
        "maximum_relative_delta_error_increase": 0.05, "maximum_delta_cosine_decrease": 0.01,
        "maximum_logit_kl_relative_increase": 0.05,
    }
    def arm(size, top10, fvu, error):
        bank = {
            "median_effective_dictionary_size": size, "top_10_firing_share": top10,
            "activation_fvu": fvu, "internal_fvu": fvu, "delta_error": error, "delta_cosine": 0.25,
        }
        return {
            "pools": [{"ordered_anchors_sha256": "same", "models": [{"logit_faithfulness": [
                {"kl_native_to_reconstructed_sum": 1.0, "next_token_rows": 32},
            ]}]}],
            "banks": {"pre": dict(bank), "mid": dict(bank)}, "dictionary_health": {"passed": size >= 1024},
        }

    control_pair = {"sparse": arm(1000, .81, .5, 1.0), "exposure": arm(1050, .80, .5, 1.0)}
    result = compare_heldout(arm(1300, .75, .51, 1.04), control_pair, criteria)
    assert result["classification"] == "COLLAPSE_MITIGATED" and result["extend_sparse_training"]
    result = compare_heldout(arm(1300, .75, .55, 1.04), control_pair, criteria)
    assert result["classification"] == "DIVERSITY_RECONSTRUCTION_TRADEOFF"
    assert not result["extend_sparse_training"]
    invalid = copy.deepcopy(control_pair)
    invalid["sparse"]["pools"][0]["ordered_anchors_sha256"] = "different"
    with pytest.raises(ValueError, match="orders differ"):
        compare_heldout(arm(1300, .75, .51, 1.04), invalid, criteria)
