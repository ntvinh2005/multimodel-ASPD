from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from aspd.multimodel.v3.model_owned import ModelOwnedMain2B
from aspd.multimodel.v3.staged_aspd import representation_ranks
from aspd.multimodel.v3.uab_aspd import (
    BusWarmup,
    OwnedBus,
    difference_error,
    install_interface,
    interface_parameter_counts,
    local_info_nce,
    transition_decision,
)

DESIGN = {
    "bus_width": 8, "trunk_blocks": 2, "normalizer_relative_floor": 0.001,
    "temperature": 0.07, "cross_weight": 1.0, "nce_weight": 0.1, "difference_weight": 0.1,
    "maximum_native_layer_fvu": 1.0, "maximum_cross_mean_fvu": 1.0,
    "maximum_difference_relative_error": 1.0,
}


def test_shapes_normalization_and_layer_order():
    bus = OwnedBus(2, 5, 8, 2)
    data = torch.randn(9, 2, 5)
    bus.fit_statistics(data, 0.001)
    torch.testing.assert_close(bus.native_output(bus.normalize(data)), data)
    assert bus.encode(data).shape == (9, 8)
    assert bus.decode_normalized(bus.encode(data)).shape == data.shape
    second = data.clone()
    second[:, 1] += 3
    a, b = bus.encoder(bus.normalize(data)), bus.encoder(bus.normalize(second))
    torch.testing.assert_close(a[:, 0], b[:, 0], rtol=0, atol=0)
    assert not torch.equal(a[:, 1], b[:, 1])
    assert sum(p.numel() for p in bus.parameters()) == interface_parameter_counts(
        2, 5, 8, 2, 8,
    )["dense_parameters_per_rank"] // 2


def baseline_loss(truths, buses):
    latents = [bus.encode(truth) for bus, truth in zip(buses, truths, strict=True)]
    predictions = [bus.decode_normalized(latent) for bus, latent in zip(buses, latents, strict=True)]
    native = [bus.native_output(prediction) for bus, prediction in zip(buses, predictions, strict=True)]
    result = 0
    for rank, bus in enumerate(buses):
        target = bus.normalize(truths[rank])
        loss_self = (predictions[rank] - target).square().mean()
        loss_cross = (bus.decode_normalized(latents[1 - rank]) - target).square().mean()
        contrast, _ = local_info_nce(latents[rank], latents[1 - rank], DESIGN["temperature"])
        delta, _, _ = difference_error(native[rank], truths[rank], native[1 - rank], truths[1 - rank])
        result += (loss_self + loss_cross + 0.1 * contrast + 0.1 * delta) / 2
    return result


def run_owner(rank, rendezvous):
    torch.set_num_threads(1)
    from tests.loopback_f import backend
    dist.init_process_group(backend(), rank=rank, world_size=2, init_method=rendezvous)
    try:
        order = ("reference", "target")
        owner = nn.Module()
        owner.model_order = order
        owner.local_model_key = order[rank]
        owner.layout = SimpleNamespace(hidden_size=5)
        owner.layer_count = 2
        owner.reconstruction_log_scale = None
        owner.physical = nn.Linear(5, 5)
        config = SimpleNamespace(
            architecture=SimpleNamespace(dictionary_size=8),
            objective=SimpleNamespace(gate_logit_normalization="per_anchor_feature_zscore",
                                      gate_logit_normalization_epsilon=1e-5),
            optimization=SimpleNamespace(seed=0, encoder_lr=1e-4, activation_decoder_lr=3e-4,
                                         betas=(0.9, 0.99), weight_decay=0),
        )
        install_interface(owner, config, DESIGN)
        ModelOwnedMain2B.synchronize_shared_state_(owner)
        warmup = BusWarmup(owner, config, DESIGN)
        truths = [torch.randn(7, 2, 5, generator=torch.Generator().manual_seed(i)) for i in range(2)]
        valid = torch.ones(1, 7, dtype=torch.bool)
        capture = SimpleNamespace(
            valid_anchors=valid,
            activations={site: tuple(x[None, :] for x in truths[rank].unbind(1)) for site in ("pre", "mid")},
        )
        # Rebuild a single-device reference using the actual initialized tensors.
        state = [None, None]
        dist.all_gather_object(state, owner.local_encoders["pre"].state_dict())
        reference = [OwnedBus(2, 5, 8, 2), OwnedBus(2, 5, 8, 2)]
        for r, bus in enumerate(reference):
            bus.load_state_dict(state[r])
            bus.fit_statistics(truths[r], DESIGN["normalizer_relative_floor"])
        baseline_loss(truths, reference).backward()
        outcome = warmup.backward(capture, pool_scale=1.0)
        for parameter in ModelOwnedMain2B.shared_parameters(owner):
            if parameter.requires_grad:
                dist.all_reduce(parameter.grad)
        for name, parameter in owner.local_encoders["pre"].named_parameters():
            peers = [dict(bus.named_parameters())[name].grad for bus in reference]
            expected = sum(peers) if name.startswith(("phi_in.", "phi_out.")) else peers[rank]
            torch.testing.assert_close(parameter.grad, expected * 0.5, rtol=2e-5, atol=2e-6)
        assert outcome["dense_difference"] > 0
        assert owner.physical.weight.grad is None
        assert owner.shared_encoders["pre"].readout.output.weight.grad is None
        warmup.optimizer.step()
        warmup.optimizer.zero_grad(set_to_none=True)
        warmup.finish()

        local = owner.local_encoders["pre"](capture.activations["pre"]).contiguous()
        gathered = [torch.empty_like(local) for _ in order]
        dist.all_gather(gathered, local)
        with representation_ranks(owner, valid, 4) as ranks:
            scores, _ = owner.shared_encoders["pre"].forward_with_logits(dict(zip(order, gathered, strict=True)), valid)
        assert any("latent_difference" in name for name in ranks)
        detached_support = (scores.detach() > 0).float()
        (owner.physical(torch.ones(1, 5)) * detached_support[..., :5]).sum().backward()
        assert owner.shared_encoders["pre"].readout.output.weight.grad is None
        scores.sum().backward()
        assert owner.shared_encoders["pre"].readout.output.weight.grad is not None
        assert all(p.grad is None and not p.requires_grad for p in owner.local_encoders.parameters())
    finally:
        dist.destroy_process_group()


def test_distributed_matches_single_process_gradients_and_freezes(tmp_path):
    mp.spawn(run_owner, args=((tmp_path/"uab-rdv").as_uri(),), nprocs=2)


def test_dense_gate_rejects_loss_of_model_difference():
    point = {
        "native_self_fvu_by_layer": [0.5, 0.8],
        "cross_fvu_by_layer": [0.5, 0.8],
        "difference_relative_error": 0.99, "difference_cosine": 0.2,
    }
    pools = [{"models": [{"pre": point}]}]
    assert transition_decision(pools, DESIGN)
    point["difference_relative_error"] = 1.01
    assert not transition_decision(pools, DESIGN)


def test_pilot_replay_checks_tensor_bits_without_loading_state_into_model(tmp_path):
    import torch.distributed.checkpoint as dcp

    from aspd.multimodel.v3.uab_aspd import compare_replayed_owner

    model = nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        model.weight.zero_()
    dcp.save({"model": model.state_dict()}, checkpoint_id=tmp_path / "rank-00000/dcp", no_dist=True)
    assert compare_replayed_owner(model, tmp_path, 0)["mismatches"] == []
    with torch.no_grad():
        model.weight[0, 0] = -0.0
    assert compare_replayed_owner(model, tmp_path, 0)["mismatches"] == ["weight"]
    assert model.weight[0, 0].signbit()


def test_resume_preserves_sparse_adam_with_the_pretrained_bus_frozen(tmp_path):
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict

    from aspd.multimodel.v3.staged_aspd import freeze_representation

    def make_owner():
        owner = nn.Sequential()
        owner.add_module("local_encoders", nn.Linear(3, 4))
        owner.add_module("sparse_readout", nn.Linear(4, 2))
        owner.uab_interface = True
        optimizer = torch.optim.Adam(owner.parameters(), lr=0.001)
        freeze_representation(owner)
        return owner, optimizer

    def update(owner, optimizer, anchors):
        optimizer.zero_grad(set_to_none=True)
        owner(anchors).square().mean().backward()
        optimizer.step()

    anchors = torch.arange(12, dtype=torch.float32).reshape(4, 3) / 10
    original, original_adam = make_owner()
    update(original, original_adam, anchors)
    model_state, adam_state = get_state_dict(original, original_adam)
    assert set(adam_state["state"]) == {"sparse_readout.weight", "sparse_readout.bias"}
    checkpoint = tmp_path / "frozen-bus"
    dcp.save({"model": model_state, "optimizer": adam_state}, checkpoint_id=checkpoint, no_dist=True)

    resumed, resumed_adam = make_owner()
    model_state, adam_state = get_state_dict(resumed, resumed_adam)
    state = {"model": model_state, "optimizer": adam_state}
    dcp.load(state, checkpoint_id=checkpoint, no_dist=True)
    set_state_dict(
        resumed, resumed_adam, model_state_dict=state["model"], optim_state_dict=state["optimizer"],
    )
    assert all(parameter.grad is None for parameter in resumed.local_encoders.parameters())
    for owner, optimizer in ((original, original_adam), (resumed, resumed_adam)):
        update(owner, optimizer, anchors.flip(0))
    for left, right in zip(original.parameters(), resumed.parameters(), strict=True):
        assert torch.equal(left, right)
    assert all(parameter.grad is None for parameter in resumed.local_encoders.parameters())
