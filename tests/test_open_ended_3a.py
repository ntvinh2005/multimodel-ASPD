"""Deterministic invariants for the open-ended discovery pipeline."""

import numpy as np
import pytest
import torch
from scipy import sparse

from aspd.multimodel.cli.cluster_open_ended import find_best, nominal_view_masks
from aspd.multimodel.cli.open_ended_review_release import cross_view_examples
from aspd.multimodel.cli.profile_open_ended import audit_ablations
from aspd.multimodel.discovery.open_ended_cache import open_manifest, seal
from aspd.multimodel.discovery.open_ended_clustering import (
    MODELS,
    membership,
    nmf,
    spherical,
    split_sign,
    unit,
)
from aspd.multimodel.discovery.open_ended_data import discovery_split, pack, prefix_pool_records
from aspd.multimodel.discovery.open_ended_features import trace_rows
from aspd.multimodel.discovery.open_ended_measure import batched_reads, sparse_support


def test_signed_gradient_matches_component_removal():
    x = torch.tensor([[1.0, 2.0], [2.0, 3.0]])
    v = torch.tensor([[0.5, -1.0], [-0.25, 1.0]])
    u = torch.tensor([[2.0, -1.0], [-2.0, 1.0]])
    g = torch.tensor([[1.0, 3.0], [2.0, -3.0]])
    indices = (torch.tensor([0, 0, 1]), torch.tensor([0, 1, 1]))
    coefficient, attr = batched_reads(x, g, u, v, indices)
    expected = torch.stack([x[i] @ v[j] for i, j in zip(*indices, strict=True)])
    actual_removal = torch.stack([-(g[i] @ (e * u[j])) for (i, j), e in zip(zip(*indices, strict=True), expected, strict=True)])
    torch.testing.assert_close(coefficient, expected)
    torch.testing.assert_close(attr, -actual_removal)
    assert min(attr) < 0 < max(attr)


def test_cache_seal_can_leave_confirmation_unopened(tmp_path):
    (tmp_path / "development.jsonl").write_text("data")
    (tmp_path / "confirmation.jsonl").write_text("sealed")
    seal(tmp_path, {"split": "development"}, ["development.jsonl", "confirmation.jsonl"])
    (tmp_path / "confirmation.jsonl").unlink()
    assert open_manifest(tmp_path, ["development.jsonl"])[0]["split"] == "development"
    with pytest.raises(FileNotFoundError):
        open_manifest(tmp_path)


def test_gate_sparse_roundtrip_distinguishes_zero_and_inactive():
    binary = np.array([[True, True, False], [False, False, True]])
    continuous = np.array([[.2, .1, 0], [0, 0, .3]])
    _, ids, offsets, value = sparse_support(binary, continuous)
    raw = {"anchor_offsets": np.array([0, 2]), "pre_ids": ids, "pre_offsets": offsets,
           "pre_activation": value, "gemma.L09.q__e": np.array([0., 1., 3.]),
           "gemma.L09.q__a": np.array([0., -4., 0.])}
    r = {"alignment": {"anchors": ["a", "b"]}}
    traces = trace_rows(r, 0, raw, ["gemma.L09.q/0", "gemma.L09.q/1", "gemma.L09.q/2"], {"pre": ["gemma.L09.q"]},
                        {"pre": np.array([[2., 2., 2.]])})
    assert traces["gemma.L09.q/0"] == [[0, .2, 0., 0., 0.]]
    assert traces["gemma.L09.q/2"] == [[1, .3, 3., 6., 0.]]


def test_pool_covers_all_anchors_and_removes_future_input():
    row = {"models": {m: {"last_context": 1, "input_ids": [1, 2, 3], "attention_mask": [1, 1, 1]} for m in MODELS},
           "alignment": {"anchors": [{"character_boundary": 7}, {"character_boundary": 13}]}}
    assert [len(p) for p in pack([row] * 5, 4)] == [2, 2, 1]
    assert next(prefix_pool_records([row]))["models"]["gemma"]["input_ids"] == [1, 2]
    assert discovery_split("document") == discovery_split("document")


def test_nmf_preserves_signed_channels_and_masks_private_views():
    base = np.array([[1., -2.], [3., 0.], [1., -2.], [.3, 2.], [0., 0.]], dtype=np.float32)
    x = unit(sparse.csr_matrix(base))
    sign = split_sign(x)
    np.testing.assert_allclose((sign[:, :2] - sign[:, 2:]).toarray(), x.toarray())
    views = {m: sign for m in MODELS}
    scores, dictionaries, groups = nmf(views, np.arange(4), 7, 8, 2, .02, shared_private=True)
    assert all(np.count_nonzero(dictionaries[m][i]) == 0
               for i, group in enumerate(groups) for m in MODELS if m not in group)
    assert np.all(scores[-1] == 0)
    assert {len(g) for g in groups} == {1, 2, 3}


def test_overlaps_and_spherical_zero_rows():
    fit = np.array([0, 1, 2])
    valid = np.array([True, True, True, True, False])
    values = np.array([[1, 0], [0, 1], [.1, .1], [1.1, 1.1], [0, 0.]])
    member, thresholds = membership(values, fit, valid, overlapping=True, quantile=.9)
    assert member[3].all() and not member[4].any()
    assert thresholds[0] < 1
    score, center = spherical(unit(sparse.csr_matrix(values)), fit, 2, 6, 4)
    assert np.isfinite(score).all() and np.all(score[4] == 0)
    np.testing.assert_allclose(np.linalg.norm(center, axis=1), 1, atol=1e-6)


def test_multiview_independent_recovery_does_not_use_development_fits():
    x = unit(sparse.csr_matrix(np.tile([[2., 0., 0.], [0., 3., 0.], [0., 0., 1.]], (5, 1))))
    views = {m: x for m in MODELS}
    fit, dev = np.arange(9), np.arange(9, 15)
    cfg = {"ranks": [3], "iterations": 5, "repeats": 2, "association_quantile": .9}
    ((score, basis, groups, mask, cut), stability), trials = find_best(views, fit, dev, cfg, 33, "E4")
    by_view, agreement, recovered = nominal_view_masks(score, basis, groups, mask, cut, views, fit, dev, cfg, 33, "E4")
    assert len(trials) == 2 and len(stability) == 3
    assert set(by_view) == set(agreement) == set(recovered) == set(MODELS)
    assert all(np.all(results == 1) for results in recovered.values())


def test_canary_fails_unresolved_ablations():
    records = [{"model": m, "matrix": m + ".L01.q", "gradient_times_write": -j,
                "prediction_ablation": j, "ablation_delta": j * .99,
                "central_difference": -j, "floor": .001}
               for m in MODELS for j in range(1, 8)]
    settings = {"floor_multiplier": 10, "min_resolved_fraction": .75, "min_same_sign": .8, "min_spearman": .7}
    assert all(v["qualified"] for v in audit_ablations(records, settings).values())
    assert all(not v["qualified"] for v in audit_ablations(records, {**settings, "floor_multiplier": 10_000}).values())

def test_disagreement_compares_only_eligible_views():
    group = {"ordinal": 1, "views": ["gemma", "granite"]}
    def sample(ident, g, r):
        return {"id": ident, "split": "development", "scores": [0, 1],
                "viewMemberships": {"gemma": g, "granite": r, "smol": []}}
    run = {"samples": [sample("agreed", [1], [1]), sample("split", [], [1])]}
    assert cross_view_examples(run, group) == ["split"]
    assert not cross_view_examples(run, {**group, "views": ["gemma"]})
