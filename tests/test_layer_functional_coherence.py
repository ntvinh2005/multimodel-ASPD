from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from aspd.multimodel.discovery.layer_coherence import (
    MODELS,
    coherence,
    document_bootstrap,
    readout,
    replace_layer,
    score_summary,
    sensitivity_from_sums,
)
from aspd.multimodel.v3.gating import V3BatchTopK
from aspd.multimodel.v3.model_owned import LocalSiteEncoder, SharedSiteEncoder


def make_encoder():
    torch.manual_seed(85)
    config = SimpleNamespace(
        architecture=SimpleNamespace(
            latent_tokens_per_model=2,
            packed_token_width=4,
            encoder_mixer="hierarchical_linear",
            cross_model_width=8,
            dictionary_size=7,
            feature_readout="mean",
        ),
        objective=SimpleNamespace(gate_logit_normalization="per_anchor_feature_zscore"),
    )
    locals = {
        m: LocalSiteEncoder(2, config, device="cpu", dtype=torch.float32).eval() for m in MODELS
    }
    shared = SharedSiteEncoder(config, model_order=MODELS, device="cpu", dtype=torch.float32).eval()
    gate = V3BatchTopK(7, 2, pool_anchors=5)
    owner = SimpleNamespace(shared_encoders={"pre": shared}, gates={"pre": gate})
    inputs = {m: tuple(torch.randn(1, 5, 2) for _ in range(8)) for m in MODELS}
    return owner, locals, inputs, torch.ones((1, 5), dtype=torch.bool)


def test_only_one_layer_replaced_before_projection_and_native_readout_parity():
    owner, locals, inputs, valid = make_encoder()
    model = MODELS[0]
    before = {m: tuple(x.clone() for x in rows) for m, rows in inputs.items()}
    tokens = {m: locals[m](rows) for m, rows in inputs.items()}
    state = {k: v.clone() for k, v in owner.gates["pre"].named_buffers()}
    clean = readout(owner, "pre", tokens, valid)
    official_scores = owner.shared_encoders["pre"](tokens, valid)
    official_code = owner.gates["pre"](official_scores, valid, update_statistics=False)
    assert torch.equal(clean.code, official_code.values)
    changed = replace_layer(inputs[model], 3)
    captured = []
    hook = locals[model].packer.projection.register_forward_pre_hook(
        lambda _, args: captured.append(args[0].clone())
    )
    perturbed = {**tokens, model: locals[model](changed)}
    hook.remove()
    for i in range(8):
        result = captured[0][..., i * 2 : (i + 1) * 2]
        assert torch.equal(result, inputs[model][i] if i != 3 else torch.zeros_like(result))
        if i != 3:
            assert changed[i] is inputs[model][i]
    assert all(perturbed[m] is tokens[m] for m in MODELS[1:])
    edited = readout(owner, "pre", perturbed, valid)
    assert int(edited.support.sum()) == clean.code.shape[1] * 2
    assert not torch.equal(edited.raw, clean.raw)
    assert all(torch.equal(v, state[k]) for k, v in owner.gates["pre"].named_buffers())
    assert all(
        torch.equal(old, new) for m in MODELS for old, new in zip(before[m], inputs[m], strict=True)
    )


def test_isolated_anchor_keeps_companion_scores_and_true_top_k():
    owner, locals, inputs, valid = make_encoder()
    model = MODELS[1]
    tokens = {m: locals[m](rows) for m, rows in inputs.items()}
    clean = readout(owner, "pre", tokens, valid)
    mean = torch.tensor([0.1, 0.2])
    replaced = replace_layer(inputs[model], 1, mean=mean, anchor=2)
    for i in (0, 1, 3, 4):
        assert torch.equal(replaced[1][0, i], inputs[model][1][0, i])
    assert torch.equal(replaced[1][0, 2], mean)
    masked = readout(
        owner, "pre", {**tokens, model: locals[model](replaced)}, valid, clean=clean, anchor=2
    )
    for clean_stage, masked_stage in zip(clean.stages()[:3], masked.stages()[:3], strict=True):
        assert torch.equal(clean_stage[0, [0, 1, 3, 4]], masked_stage[0, [0, 1, 3, 4]])
    assert torch.equal(
        masked.support, owner.gates["pre"](masked.scores, valid, update_statistics=False).gate
    )
    summary, data = score_summary(
        clean, masked, F.one_hot(torch.tensor([0, 0, 1, 1, 1])).T.float(), 1e-8
    )
    assert summary["active_clean"] == summary["active_masked"] == 10
    assert summary["activated"] == summary["deactivated"]
    assert np.allclose(data["normalized_document_sums"].sum(0), data["stages"][1, 2])
    assert data["normalization_split"].shape == (8, 7)


def test_coherence_unobserved_gate_and_document_uncertainty():
    n = np.array([4, 2, 0])
    sums = np.zeros((24, 3))
    sums[0, 0] = 3
    sums[:, 1] = 1e-8
    sensitivity = sensitivity_from_sums(sums, n)
    result = coherence(sensitivity, 1e-6)
    assert result[0] == 1 and np.isnan(result[1:]).all()
    sums[:, 1] = 2
    s = np.stack((sums, sums * 2)).astype("f")
    counts = np.asarray([n, n * 2], dtype="f")
    ci = document_bootstrap(s, counts, 1e-6, repeats=10, seed=11)
    assert np.allclose(ci[0][1], [12.5, 12.5])


def test_original_sparse_reconstruction_matches_dense_replay():
    from aspd.multimodel.components import RankOneComponents
    from aspd.multimodel.v3.objective import full_activation_fvu, masked_fvu
    from aspd.multimodel.v3.reconstruction import ActivationDecoder
    from aspd.multimodel.v3.sparse_support import prepare_sparse_support

    torch.manual_seed(75)
    shape = (1, 5)
    valid = torch.ones(shape, dtype=torch.bool)
    values = torch.rand(*shape, 7)
    values = values.masked_fill(values < 0.7, 0)
    target = torch.randn(*shape, 3)
    decoder = ActivationDecoder(7, 3)
    continuous = prepare_sparse_support(values, valid, binary=False)
    csr_fvu, csr_output = full_activation_fvu(
        values, decoder, target, valid, support=continuous, sparse_backend="csr"
    )
    dense_fvu, dense_output = full_activation_fvu(values, decoder, target, valid)
    torch.testing.assert_close(csr_fvu, dense_fvu)
    torch.testing.assert_close(csr_output, dense_output)

    inputs = torch.randn(*shape, 2)
    ranks = RankOneComponents(7, 2, 3)
    binary = prepare_sparse_support(values, valid, binary=True)
    csr = ranks.forward_sparse_csr(
        inputs, binary.crow_indices, binary.feature, binary.coefficient, compute_dtype=torch.float32
    )
    dense = ranks(inputs, (values > 0).float(), valid)
    torch.testing.assert_close(csr, dense)
    torch.testing.assert_close(masked_fvu(csr, target, valid), masked_fvu(dense, target, valid))


def test_measured_cohort_report_preserves_bank_and_missingness(tmp_path):
    from aspd.multimodel.cli.report_aspd_layer_coherence import run_report
    from aspd.multimodel.discovery.open_ended_cache import seal, sha, write_json

    run = tmp_path / "raw"
    run.mkdir()
    config = tmp_path / "spec.yaml"
    config.write_text(
        "pools: {canary: 2}\nminimum_numeric_floor: 0.0000001\n"
        "resolution_multiplier: 10\nlow_support_display_count: 20\n"
        "bootstrap_replicates: 12\nseed: 2\n"
    )
    mask_arms = [
        {"model": model, "layer": layer, "protocol": "zero", "fvu": {"gemma.L09.activation": 0.3}}
        for model in MODELS
        for layer in range(9, 17)
    ]
    stage = np.zeros((4, 4, 2), dtype=np.float32)
    stage[:, :, 0] = 0.25
    for pool in range(2):
        metadata = {
            "documents": [f"doc-{pool}"],
            "anchors": [f"anchor-{pool}"],
            "document_anchor_counts": [1],
            "contexts": [],
            "banks": {
                site: {
                    "baseline_fvu": {"gemma.L09.activation": 0.2},
                    "arms": mask_arms,
                    "examples": [],
                }
                for site in ("pre", "mid")
            },
        }
        write_json(run / f"pool-{pool:03d}.json", metadata)
        raw = {
            "active_by_doc": np.array([[1, 0]]),
            "numeric_floor": np.zeros((4, 2)),
            "normalized_document_sums": np.broadcast_to([0.25, 0], (1, 24, 2)),
            "contribution_sum": np.array([1.0, 0]),
        }
        for arm in range(24):
            raw[f"stages_{arm}"] = stage
            raw[f"fvu_document_delta_{arm}"] = np.array([[0.1]])
            raw[f"normalization_split_{arm}"] = np.zeros((8, 2))
            for key in ("relative", "relative_active", "fires", "new_fires", "lost_fires"):
                raw[f"{key}_{arm}"] = np.array([1, 0])
        for site in ("pre", "mid"):
            np.savez(run / f"pool-{pool:03d}-{site}.npz", **raw)
    seal(
        run,
        {
            "config_sha256": sha(config),
            "lane": "canary",
            "documents": ["doc-0", "doc-1"],
            "checkpoint_sha256": "fixture",
        },
        sorted(p.name for p in run.iterdir()),
    )
    report = run_report(run, config, tmp_path / "release")
    assert report["poolCount"] == 2
    pre, mid = (report["banks"][site] for site in ("pre", "mid"))
    assert pre == mid
    assert pre["unobserved"] == 1
    assert pre["distribution"]["median"] == 24
    assert pre["bootstrap"]["globalThenModels"][0][1] == [24, 24]
