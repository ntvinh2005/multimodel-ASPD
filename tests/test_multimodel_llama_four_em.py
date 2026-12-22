from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from aspd.multimodel.v3.delta_aspd import DELTA_EPSILON
from aspd.multimodel.v3.llama_four import (
    ORDER,
    frozen_parameter_action,
    joint_latent,
    reference_star_delta,
    warmup_bank,
)
from aspd.multimodel.v3.model_owned_checkpoint import ModelOwnedCheckpoint
from aspd.multimodel.v3.uab_aspd import OwnedBus, difference_error, local_info_nce


def test_slot_information_and_weight_difference():
    values = {m: torch.tensor([i, 2*i], dtype=torch.float64) for i, m in enumerate(ORDER)}
    sections = joint_latent(values).chunk(4)
    ref = sections[0] - sum(sections[1:])/4
    assert torch.equal(ref, values["base"])
    assert all(torch.equal(ref+d, values[m]) for m, d in zip(ORDER[1:], sections[1:], strict=True))
    x = torch.tensor([[1.0, -2.0]]).requires_grad_()
    a = torch.tensor([[2.0, 4.0]]).requires_grad_()
    b = torch.tensor([[4.0, 3.0]]).requires_grad_()
    y = frozen_parameter_action(x, a, b)
    assert y.item() == 4 and not y.requires_grad


def _owner(rank, temp):
    torch.set_num_threads(1)
    from tests.loopback_f import backend
    dist.init_process_group(backend(), init_method=(Path(temp)/"rdzv").as_uri(), rank=rank, world_size=4)
    try:
        initial = [torch.arange(6, dtype=torch.float32).reshape(3, 2)*0.1 + 0.17*i for i in range(4)]
        valid = torch.tensor([True, False, True])
        energies, weights = [0, 4, 2, 3], [0, .11, .18, .3]
        native = [torch.full((3, 2), i*.08) for i in range(4)]
        symbols = [v.clone().requires_grad_() for v in initial]
        expected = sum(
            weights[i]*((symbols[i]-symbols[0]-native[i])[valid]).square().sum()
            /(valid.sum()*(energies[i]+DELTA_EPSILON)) for i in range(1, 4)
        )
        expected.backward()
        mine = initial[rank].clone().requires_grad_()
        observed = reference_star_delta(mine, native[rank], valid, energies[rank], weights[rank])
        observed.backward()
        torch.testing.assert_close(observed, expected)
        torch.testing.assert_close(mine.grad, symbols[rank].grad)

        design = {"temperature": .2, "cross_weight": 1.0, "nce_weight": .1, "difference_weight": .1}
        torch.manual_seed(9)
        buses = [OwnedBus(2, 3, 4, 1) for _ in ORDER]
        truths = [torch.randn(5, 2, 3) + i*.5 for i in range(4)]
        for bus, truth in zip(buses, truths, strict=True):
            bus.fit_statistics(truth, 0.001)
        local_bus = OwnedBus(2, 3, 4, 1)
        local_bus.load_state_dict(buses[rank].state_dict())
        local_loss = warmup_bank(local_bus, truths[rank], design, rank)
        local_loss.backward()
        latents = [b.encode(t) for b, t in zip(buses, truths, strict=True)]
        norm = [b.decode_normalized(z) for b, z in zip(buses, latents, strict=True)]
        predictions = [b.native_output(q) for b, q in zip(buses, norm, strict=True)]
        self_losses = [(q-b.normalize(t)).square().mean() for q, b, t in zip(norm, buses, truths, strict=True)]
        directions = [(i, j) for i in range(4) for j in range(4) if i != j and 0 in (i, j)]
        cross = [(buses[i].decode_normalized(latents[j])-buses[i].normalize(truths[i])).square().mean()
                 for i, j in directions]
        nce = [local_info_nce(latents[i], latents[j], design["temperature"])[0] for i, j in directions]
        diff = [difference_error(predictions[i], truths[i], predictions[0], truths[0])[0] for i in range(1, 4)]
        (sum(self_losses)/4 + sum(cross)/6 + .1*sum(nce)/6 + .1*sum(diff)/3).backward()
        for local, global_ref in zip(local_bus.parameters(), buses[rank].parameters(), strict=True):
            torch.testing.assert_close(local.grad, global_ref.grad, rtol=1e-5, atol=1e-6)

        model = nn.Linear(3, 2)
        optimizer = torch.optim.Adam(model.parameters(), lr=.003)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.)

        def update():
            optimizer.zero_grad(set_to_none=True)
            model(truths[rank]).square().mean().backward()
            optimizer.step()
            scheduler.step()

        update()
        cp = ModelOwnedCheckpoint(Path(temp) / "checkpoints")
        common = {"model": model, "optimizer": optimizer, "scheduler": scheduler, "config_fingerprint": "0"*64,
                  "config_file_sha256": "1"*64, "dataset_manifest_sha256": "2"*64}
        manifest = cp.save(step=1, model_key=ORDER[rank], runtime_state={"accepted_exposures": 8192}, **common)
        assert manifest["world_size"] == 4 and manifest["status"] == "COMPLETE"
        update()
        target = {k: v.detach().clone() for k, v in model.state_dict().items()}
        state, _ = cp.load(path=cp.root / "step-000000001", expected_model_key=ORDER[rank], **common)
        assert state["accepted_exposures"] == 8192
        update()
        assert all(torch.equal(v, target[k]) for k, v in model.state_dict().items())
    finally:
        dist.destroy_process_group()


def test_four_owner_delta_uab_and_checkpoint_replay(tmp_path):
    mp.spawn(_owner, args=(str(tmp_path),), nprocs=4, join=True)
