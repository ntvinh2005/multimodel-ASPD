"""Independent numerical oracles and end-to-end CPU recovery tests."""

import copy
import os
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn import functional as F

from aspd.multimodel.llama_four.data import Corpus, build_store, mixture_cycle, write_example
from aspd.multimodel.llama_four.native import load_native, source_layouts
from aspd.multimodel.llama_four.recovery import Recovery
from aspd.multimodel.llama_four.run import optimizer_and_scheduler
from aspd.multimodel.llama_four.settings import Settings
from aspd.multimodel.llama_four.trainer import (
    ORDER,
    SITES,
    Owner,
    energy_weights,
    joint_inverse,
    select,
)
from aspd.multimodel.v3.delta_aspd import DELTA_EPSILON
from aspd.multimodel.v3.llama_four import joint_latent
from aspd.multimodel.v3.sparse_support import prepare_sparse_support

CONFIG = "configs/llama_four_aspd/legacy_partitioned/tiny_cpu.json"


def dense_physical(component, x, gate):
    # Deliberately materialize each full rank-one matrix in the independent oracle.
    operators = torch.einsum("co,ci->coi", component.U, component.V)
    return torch.einsum("bac,coi,bai->bao", gate, operators, x)


def fvu(prediction, truth):
    centered = truth - truth.mean(dim=(0, 1), keepdim=True)
    return (prediction - truth).square().sum() / centered.square().sum()


def oracle_select(scores, shared, delta, k_shared, k_delta):
    mask = torch.zeros_like(scores)
    for group, k in ((shared, k_shared), (delta, k_delta)):
        rows = [(a, j) for a in range(scores.shape[1]) for j in group]
        rows.sort(key=lambda pair: float(-scores[0, pair[0], pair[1]].detach()))
        for a, j in rows[: scores.shape[1] * k]:
            if scores[0, a, j] > 0:
                mask[0, a, j] = 1
    return mask


def test_pool_slots_and_joint_invariants():
    torch.manual_seed(3)
    values = {key: torch.randn(2, 6, dtype=torch.float64) for key in ORDER}
    for key, restored in joint_inverse(joint_latent(values)).items():
        torch.testing.assert_close(restored, values[key], rtol=1e-15, atol=1e-15)
    scores = torch.tensor(
        [[[1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 0.0, 0.0], [3.0, 2.0, 0.0, 0.0]]], requires_grad=True
    )
    groups = (torch.arange(2), torch.arange(2, 4))
    mask = select(scores, groups, (1, 1))
    assert mask.sum(-1).tolist() == [[2, 0, 2]]
    (scores * mask).sum().backward()
    assert torch.equal(scores.grad.bool(), mask)
    assert not select(torch.zeros_like(scores), groups, (1, 1)).any()
    support = prepare_sparse_support(scores * mask, torch.ones(1, 3, dtype=torch.bool), binary=True)
    assert support.n_active == 4 and not support.coefficient.requires_grad


def test_mixture_and_frozen_energy_floors(tmp_path):
    from collections import Counter

    assert Counter(mixture_cycle((80, 5, 5, 5, 5))) == {
        "general": 80,
        "medical": 5,
        "financial": 5,
        "sports": 5,
        "instruction": 5,
    }
    weights = energy_weights(
        {key: {"q": 0, "o": 1e-3 if key == "finance" else 0} for key in ORDER[1:]},
        {"q": "pre", "o": "mid"},
    )
    assert weights["finance"] == {"q": 0, "o": 1 / 6}
    assert all(weight == 0 for weight in weights["sports"].values())
    settings = Settings.read(CONFIG)
    raw = tmp_path / "input.jsonl"
    write_example(raw)
    path = tmp_path / "docs.sqlite"
    build_store(raw, path, None, settings, None)
    corpus = Corpus(path, settings)
    reader = corpus.reader("train")
    reader.pool(15)
    assert reader.state()["positions"]["general"][1] != 0
    checkpoint = reader.state()
    assert reader.pool(23) == corpus.reader("train", checkpoint).pool(23)
    with pytest.raises(ValueError, match="requires"):
        corpus.capacity("train", 10**8)
    corpus.close()


def test_rank_one_fp64_and_bf16():
    from aspd.multimodel.components import RankOneComponents

    rng = torch.Generator().manual_seed(90)
    x = torch.randn(1, 2, 3, dtype=torch.float64, generator=rng)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(91)
        comp = RankOneComponents(3, 3, 2, dtype=torch.float64)
    gate = torch.tensor(
        [[[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]]], dtype=torch.float64, requires_grad=True
    )
    valid = torch.ones(1, 2, dtype=torch.bool)
    support = prepare_sparse_support(gate, valid, binary=True)
    actual = comp.forward_sparse(x, support.position, support.feature, support.coefficient)
    expected = dense_physical(comp, x, gate.detach())
    absolute = float((actual - expected).detach().abs().max())
    torch.testing.assert_close(actual, expected, rtol=1e-14, atol=1e-14)
    grad = torch.autograd.grad(actual.square().sum(), comp.V)[0]
    dense_grad = torch.autograd.grad(expected.square().sum(), comp.V)[0]
    torch.testing.assert_close(grad, dense_grad, rtol=1e-14, atol=1e-14)
    # Central difference through a physical factor at fixed support.
    x0 = comp.V[1, 0].item()
    with torch.no_grad():
        comp.V[1, 0] = x0 + 1e-6
        right = dense_physical(comp, x, gate.detach()).square().sum().item()
        comp.V[1, 0] = x0 - 1e-6
        left = dense_physical(comp, x, gate.detach()).square().sum().item()
        comp.V[1, 0] = x0
    residual = abs((right - left) / 2e-6 - grad[1, 0].item())
    assert residual < 1e-9
    bf16 = (
        comp.forward_sparse(
            x, support.position, support.feature, support.coefficient, compute_dtype=torch.bfloat16
        )
        .detach()
        .float()
    )
    amp = float((bf16 - expected.detach().float()).abs().max())
    assert amp < 0.02
    print(
        f"fp64_forward_max_abs={absolute:.3e} fp64_finite_difference_abs={residual:.3e} bf16_max_abs={amp:.3e}"
    )


def gather_objects(value):
    gathered = [None] * 4
    dist.all_gather_object(gathered, value)
    return gathered


def dense_baseline(captures, buses, settings):
    result = 0
    for p in SITES:
        truth = [torch.stack(getattr(cap, f"residual_{p}"), dim=-2)[0] for cap in captures]
        local = [bus[p] for bus in buses]
        z = [bus.encode(t) for bus, t in zip(local, truth, strict=True)]
        normalized = [bus.decode_normalized(vec) for bus, vec in zip(local, z, strict=True)]
        predictions = [bus.native_output(q) for bus, q in zip(local, normalized, strict=True)]
        self_loss = (
            sum(
                (q - bus.normalize(t)).square().mean()
                for q, bus, t in zip(normalized, local, truth, strict=True)
            )
            / 4
        )
        cross, nce, difference = 0, 0, 0
        for i in range(1, 4):
            for a, b in ((0, i), (i, 0)):
                cross += (
                    local[a].decode_normalized(z[b]) - local[a].normalize(truth[a])
                ).square().mean() / 6
                left = z[a] / z[a].norm(dim=-1, keepdim=True)
                right = z[b] / z[b].norm(dim=-1, keepdim=True)
                logits = left @ right.T / settings.temperature
                nce += (logits.logsumexp(-1) - logits.diagonal()).mean() / 6
            target = truth[i] - truth[0]
            err = predictions[i] - predictions[0] - target
            floor = ((truth[i].square() + truth[0].square()).mean((0, 2)) * 5e-7).clamp_min(1e-38)
            difference += (
                err.square().mean((0, 2)) / target.square().mean((0, 2)).maximum(floor)
            ).mean() / 3
        result += (
            self_loss
            + settings.cross_weight * cross
            + settings.nce_weight * nce
            + settings.difference_weight * difference
        ) / 2
    return result


def sparse_baseline(captures, owners, reference_weights, settings, cal, delta_records):
    act = internal = delta = 0
    for site in SITES:
        with torch.no_grad():
            z = [
                owner.bus[site].encode(torch.stack(getattr(cap, f"residual_{site}"), dim=-2))
                for owner, cap in zip(owners, captures, strict=True)
            ]
            pair = torch.cat((sum(z) / 4, *(value - z[0] for value in z[1:])), dim=-1)
        score = F.relu(
            F.layer_norm(
                owners[0].readout[site].readout.output(pair),
                (settings.components,),
                eps=settings.zscore_epsilon,
            )
        )
        p = settings.components * 3 // 4
        support = (
            oracle_select(score, range(settings.components), (), settings.top_k, 0)
            if settings.unified
            else oracle_select(
                score, range(p), range(p, settings.components), settings.shared_k, settings.delta_k
            )
        )
        d = support.clone()
        if not settings.unified:
            d[..., :p] = 0
        for owner, capture in zip(owners, captures, strict=True):
            for decoder, truth in zip(
                owner.decoders[site], getattr(capture, f"residual_{site}"), strict=True
            ):
                unit = truth / truth.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                act += fvu(F.linear(score * support, decoder.weight, decoder.bias), unit) / 64
        for target in owners[0].targets:
            suffix = target.key.split(".", 1)[1]
            if owners[0].banks[suffix] != site:
                continue
            common = captures[0].matrix_inputs[f"base.{suffix}"]
            predictions = []
            for owner, cap in zip(owners, captures, strict=True):
                key = f"{owner.layout.key}.{suffix}"
                factor = owner.factors.components[key.replace(".", "__dot__")]
                internal += fvu(
                    dense_physical(factor, cap.matrix_inputs[key], support), cap.matrix_outputs[key]
                ) / (8 * owner.bank_counts[site])
                predictions.append(dense_physical(factor, common, d))
            for i in range(1, 4):
                key = ORDER[i]
                if settings.unified:
                    native = F.linear(
                        common, reference_weights[i][suffix] - reference_weights[0][suffix]
                    )
                    diff = predictions[i] - predictions[0]
                    delta_records[(key, suffix)] = {
                        "error": float((diff - native).square().sum().detach()),
                        "native_energy": float(native.square().sum()),
                        "prediction_energy": float(diff.square().sum().detach()),
                        "dot": float((diff * native).sum().detach()),
                    }
                    continue
                weight = cal["weights"][key][suffix]
                if weight:
                    native = F.linear(
                        common, reference_weights[i][suffix] - reference_weights[0][suffix]
                    )
                    error = (predictions[i] - predictions[0] - native).square().sum(-1).mean()
                    delta += weight * error / (cal["energies"][key][suffix] + DELTA_EPSILON)
    return act, internal, delta


def fixture_owner(tmp, rank, config):
    settings = Settings.read(config)
    _, layouts = source_layouts(settings)
    device = torch.device("cpu")
    layout = layouts[ORDER[rank]]
    native, reference = load_native(
        settings, layout, {}, device, keep_reference=not settings.unified
    )
    owner = Owner(settings, layout, native, reference, device, enable_sparse=False)
    return settings, owner, Corpus(tmp / "docs.sqlite", settings, verify=False)


def compare(actual, expected, errors):
    torch.testing.assert_close(actual, expected, rtol=6e-5, atol=6e-6)
    error = (actual.detach() - expected.detach()).abs()
    errors[0] = max(errors[0], float(error.max()))
    errors[1] = max(errors[1], float((error / expected.detach().abs().clamp_min(1e-5)).max()))


def _test_process(rank, directory, config):
    from pathlib import Path

    tmp = Path(directory)
    torch.set_num_threads(1)
    from tests.loopback_f import backend

    dist.init_process_group(backend(), init_method=(tmp / "rdzv").as_uri(), rank=rank, world_size=4)
    try:
        _verify_full_run(tmp, rank, config)
    finally:
        dist.destroy_process_group()


def _verify_full_run(tmp, rank, config):
    settings, owner, corpus = fixture_owner(tmp, rank, config)
    errors = [0.0, 0.0]
    reader = corpus.reader("train")
    calibration = corpus.reader("calibration")
    owner.fit(
        owner.capture(calibration.pool(settings.pool)[0]) for _ in range(settings.calibration_pools)
    )
    train_pool, _ = reader.pool(settings.pool)
    capture = owner.capture(train_pool)
    caps = gather_objects(capture)
    a, a_sched = optimizer_and_scheduler(owner, "A")
    buses = [copy.deepcopy(owner.bus) for _ in ORDER]
    for model, state in zip(buses, gather_objects(owner.bus.state_dict()), strict=True):
        model.load_state_dict(state)
    expected = dense_baseline(caps, buses, settings)
    expected.backward()
    sum_shared = {
        name: sum(dict(bus.named_parameters())[name].grad for bus in buses)
        for name, _ in owner.bus.named_parameters()
        if ".phi_" in name
    }
    dense_metrics = owner.dense_pool(capture, 1)
    compare(torch.tensor(dense_metrics["dense_objective"]), expected, errors)
    owner.finish_update(a, "A")
    for name, parameter in owner.bus.named_parameters():
        grad = (
            sum_shared[name]
            if name in sum_shared
            else dict(buses[rank].named_parameters())[name].grad
        )
        compare(parameter.grad, grad, errors)
        compare(a.state[parameter]["exp_avg"], 0.1 * grad, errors)
        if ".phi_" in name:
            for peer in gather_objects(parameter.detach()):
                assert torch.equal(parameter, peer)
    identity = {
        "config_fingerprint": "0" * 64,
        "config_file_sha256": "1" * 64,
        "dataset_manifest_sha256": "2" * 64,
    }
    a_cp = Recovery(tmp, identity, stage="A")
    a_path, _ = a_cp.save(owner, a, a_sched, {"stage": "A", "update": 1, "cursor": reader.state()})
    frozen = {key: value.clone() for key, value in owner.bus.state_dict().items()}
    with torch.no_grad():
        next(owner.bus.parameters()).zero_()
    state = a_cp.load(a_path, owner, a, a_sched)
    assert state["cursor"] == reader.state()
    assert all(torch.equal(value, owner.bus.state_dict()[key]) for key, value in frozen.items())
    owner.enable_sparse()
    b, scheduler = optimizer_and_scheduler(owner, "B")
    assert all(
        parameter.grad is None and not parameter.requires_grad
        for parameter in owner.bus.parameters()
    )
    cal = None if settings.unified else owner.calibrate((owner.capture(train_pool),), (capture,))
    checkpoint = Recovery(tmp, identity, stage="B")
    b_path, _ = checkpoint.save(
        owner,
        b,
        scheduler,
        {"stage": "B", "update": 1, "cursor": reader.state(), "calibration": cal},
    )
    starting = {key: value.clone() for key, value in owner.state_dict().items()}
    ref_owners = []
    states = gather_objects(starting)
    for i in range(4):
        data = {key: value for key, value in states[i].items()}
        local = SimpleNamespace(
            layout=SimpleNamespace(key=ORDER[i]),
            banks=owner.banks,
            targets=owner.targets,
            bank_counts=owner.bank_counts,
            readout=copy.deepcopy(owner.readout),
            bus=copy.deepcopy(owner.bus),
            decoders=copy.deepcopy(owner.decoders),
            factors=copy.deepcopy(owner.factors),
        )
        for attr in ("readout", "bus", "decoders", "factors"):
            state = {
                key.split(".", 1)[1]: value
                for key, value in data.items()
                if key.startswith(attr + ".")
            }
            if attr == "factors":
                state = {
                    key.replace(
                        f"components.{ORDER[i]}__dot__", f"components.{owner.layout.key}__dot__", 1
                    ): value
                    for key, value in state.items()
                }
            getattr(local, attr).load_state_dict(state)
            if attr == "factors":
                bank = local.factors.components
                original = list(bank.keys())
                for key in original:
                    new = key.replace(f"{owner.layout.key}__dot__", f"{ORDER[i]}__dot__", 1)
                    if key != new:
                        bank[new] = bank.pop(key)
        ref_owners.append(local)
    reference = gather_objects({k: w.detach() for k, w in owner.native_weights.items()})
    model_rows, ordered = reader.pool(settings.pool)
    next_capture = owner.capture(model_rows)
    captures = gather_objects(next_capture)
    delta_records = {}
    activation, internal, delta = sparse_baseline(
        captures, ref_owners, reference, settings, cal, delta_records
    )
    objective = activation + internal
    if not settings.unified:
        objective += cal["coefficient"] * delta
    objective.backward()
    # Unit-write tangent projection is part of the production optimizer semantics.
    ref_owners[rank].factors.project_write_decoder_gradients_()
    if settings.unified:
        from unittest.mock import patch

        assert not owner.reference and not hasattr(owner, "partitions")
        moment_before = copy.deepcopy(b.state_dict())
        with (
            patch.object(Owner, "delta_term", side_effect=AssertionError("Delta graph")),
            patch.object(Owner, "calibrate", side_effect=AssertionError("Delta calibration")),
            patch.object(Owner, "common_input", side_effect=AssertionError("Common Delta input")),
        ):
            observed = owner.sparse_pool(next_capture, backward_scale=1)
        assert "delta_loss" not in observed and not any(
            key.startswith("full_dictionary_delta") for key in observed
        )
        # Validation must not change parameters, optimizer state or accumulated gradients.
        from tests.test_llama_four_production_cpu import compare_trees

        gradients = {
            key: p.grad.detach().clone()
            for key, p in owner.named_parameters()
            if p.grad is not None
        }
        evaluation_state = copy.deepcopy(owner.state_dict())
        with torch.no_grad():
            evaluation = owner.sparse_pool(next_capture, evaluate_delta=True)
        assert len([key for key in evaluation if key.startswith("full_dictionary_delta/")]) == (
            56 if rank else 0
        )
        for (key, suffix), expected in delta_records.items():
            if key == owner.layout.key:
                actual = evaluation[f"full_dictionary_delta/{suffix}"]
                for term in expected:
                    compare(torch.tensor(actual[term]), torch.tensor(expected[term]), errors)
        compare_trees(owner.state_dict(), evaluation_state)
        compare_trees(b.state_dict(), moment_before)
        for key, p in owner.named_parameters():
            assert torch.equal(p.grad, gradients[key]) if key in gradients else p.grad is None
    else:
        observed = owner.sparse_pool(next_capture, cal, 1, gradient_probe=True)
        probe = observed["factor_gradient_probe"]
        assert probe["internal_gradient_norm"] > 0 and probe["delta_gradient_norm"] > 0
        assert -1 <= probe["cosine"] <= 1
        assert probe["weighted_delta_to_internal_ratio"] == pytest.approx(
            cal["coefficient"] * probe["raw_delta_to_internal_ratio"]
        )
        compare(torch.tensor(observed["delta_loss"]), delta, errors)
    for key, exp in (("activation_fvu", activation), ("internal_fvu", internal)):
        compare(torch.tensor(observed[key]), exp, errors)
    owner.finish_update(b, "B")
    scheduler.step()
    reference_modules = {
        "readout": ref_owners[0].readout,
        "decoders": ref_owners[rank].decoders,
        "factors": ref_owners[rank].factors,
    }
    for name, parameter in owner.named_parameters():
        if not parameter.requires_grad:
            continue
        module, parameter_name = name.split(".", 1)
        expected_grad = dict(reference_modules[module].named_parameters())[parameter_name].grad
        if expected_grad is None:
            assert parameter.grad is None
        else:
            actual = torch.zeros_like(parameter) if parameter.grad is None else parameter.grad
            compare(actual, expected_grad, errors)
            compare(b.state[parameter]["exp_avg"], 0.1 * expected_grad, errors)
            compare(b.state[parameter]["exp_avg_sq"], 0.01 * expected_grad.square(), errors)
        source = starting[name]
        if expected_grad is not None:
            lr = (
                settings.encoder_lr
                if module == "readout"
                else settings.activation_lr
                if module == "decoders"
                else settings.rank_one_lr
            )
            source = source - lr * expected_grad / (expected_grad.abs() + 1e-8)
        if name.endswith(".U"):
            source = F.normalize(source, dim=-1)
        torch.testing.assert_close(parameter.detach(), source, rtol=3e-3, atol=2e-4)
    expected_next = {key: value.clone() for key, value in owner.state_dict().items()}
    next_moments = copy.deepcopy(b.state_dict())
    next_gradients = {
        key: value.grad.clone() if value.grad is not None else None
        for key, value in owner.named_parameters()
    }
    with torch.no_grad():
        owner.sparse_pool(next_capture, cal)
    assert all(torch.equal(value, owner.state_dict()[key]) for key, value in expected_next.items())
    assert all(torch.equal(value, owner.bus.state_dict()[key]) for key, value in frozen.items())
    state = checkpoint.load(b_path, owner, b, scheduler)
    restored = corpus.reader("train", state["cursor"])
    rows, order = restored.pool(settings.pool)
    assert order == ordered and rows == model_rows
    b.zero_grad(set_to_none=True)
    replay = owner.sparse_pool(owner.capture(rows), state["calibration"], 1, details=False)
    assert all(
        replay[key] == observed[key]
        for key in ("activation_fvu", "internal_fvu", "auxk", "delta_loss", "total")
        if key in observed
    )
    owner.finish_update(b, "B")
    scheduler.step()
    assert all(torch.equal(value, owner.state_dict()[key]) for key, value in expected_next.items())
    for key, parameter in owner.named_parameters():
        want = next_gradients[key]
        assert parameter.grad is None if want is None else torch.equal(parameter.grad, want)
    for key, moments in b.state_dict()["state"].items():
        assert all(
            torch.equal(value, next_moments["state"][key][name]) for name, value in moments.items()
        )
    # Damage a single payload without repairing its inventory, after exact-next-update testing.
    if rank == 0:
        payload = next((b_path / "rank-00000" / "dcp").glob("*.distcp"))
        with payload.open("ab") as output:
            output.write(b"corrupt")
    dist.barrier()
    with pytest.raises(ValueError, match="payload mismatch"):
        checkpoint.verify(b_path)
    a_cp.verify(a_path)
    print(
        f"owner={rank} max_abs={errors[0]:.3e} max_relative_floor_1e-5={errors[1]:.3e}", flush=True
    )
    corpus.close()


@pytest.mark.skipif(
    os.getenv("ASPD_RUN_GLOO") != "1", reason="requires four local Gloo CPU processes"
)
@pytest.mark.parametrize(
    "config", (CONFIG, "configs/llama_four_aspd/tiny_cpu.json"), ids=("partitioned", "unified")
)
def test_four_owner_stage_transition_checkpoint_and_independent_gradients(tmp_path, config):
    settings = Settings.read(config)
    write_example(tmp_path / "docs.jsonl")
    build_store(tmp_path / "docs.jsonl", tmp_path / "docs.sqlite", None, settings, None)
    mp.start_processes(
        _test_process,
        args=(str(tmp_path), config),
        nprocs=4,
        join=True,
        start_method="spawn" if os.name == "nt" else "fork",
    )
