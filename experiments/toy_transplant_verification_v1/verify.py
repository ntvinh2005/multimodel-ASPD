"""Recount the sealed verification results without additional model forwards."""
import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.toy_amplify_v1.cases import STRATA, targets
from experiments.toy_completion_v1.audit import sha256
from experiments.toy_completion_v1.cases import case_id
from experiments.toy_completion_v1.core import legacy_modules
from experiments.toy_distributed_v1.run import load_json
from experiments.toy_m4_circuit_v1.common import write

from .run import ARMS, CELLS, GROUPS, history


def audit(run, archive):
    lock, result = (load_json(run / f) for f in ("frozen.json", "result.json"))
    assert not lock["smoke"] and not result["smoke"]
    assert lock["strength"] == .1 and lock["bias"] == result["bias"]
    assert sha256(run / "frozen.json") == result["frozen_sha256"]
    assert set(result["restoration_bit_exact"]) == set(GROUPS)
    for name, checksum in (lock["calibration_sha256"] | result["holdout_sha256"]).items():
        assert sha256(run / name) == checksum
    assert sha256(Path(lock["receipt"]["checkpoint_path"])) == lock["receipt"]["checkpoint"]["weights_sha256"]
    seen, hashes = history()
    assert hashes == lock["receipt"]["history"]
    pipeline, _ = legacy_modules(archive / "code")
    data = pipeline.taskdef.data
    cases = {}
    for label, split in (("calibration", "validation"), ("matched", "confirmation"),
                         ("general", "confirmation")):
        with np.load(run / f"{label}_inputs.npz", allow_pickle=False) as archive_:
            cases[label] = case = dict(archive_)
        operands = torch.tensor(case["operands"]).long().reshape(-1, 5, 2)
        d, e = operands.unbind(-1)
        assert data.in_split(d, e, split).all()
        if label == "general":
            assert data.in_split(e, d, split).all()
        ids = {case_id(a, b) for a, b in zip(d, e, strict=True)}
        assert len(ids) == len(d) and not ids.intersection(seen)
        seen.update(ids)
        truth, prop, _ = targets(data, operands)
        assert np.array_equal(data.tokens(d, e), case["tokens"])
        assert np.array_equal(truth, case["truth"].reshape(-1, 6))
        assert np.array_equal(prop, case["prop"].reshape(-1, 6))
    with np.load(run / "calibration_shifts.npz", allow_pickle=False) as calibration:
        assert lock["bias"] == calibration["delta"].astype(np.float64).mean()
    case = cases["matched"]
    operands = case["operands"].reshape(512, 2, 3, 5, 2)
    assert (operands[:, :, :, 1:4].sum(-1) == 9).all()
    assert (operands[:, :, :, 1:4] == operands[:, :1, :1, 1:4]).all()
    assert (operands[:, :, :, 4].sum(-1) == [8, 9, 10]).all()
    assert (operands[:, 0, :, 4] == operands[:, 1, :, 4]).all()
    assert (operands[:, :, :, 0] == operands[:, :, :1, 0]).all()
    assert ((operands[:, :, :, 0].sum(-1) >= 10).astype(int) == [[[0], [1]]]).all()
    assert np.array_equal(case["truth"][:, :, 0], np.tile([0, 0, 1, 0, 1, 1], (512, 1)))
    assert case["source_changed_d"].sum() == 256
    with np.load(run / "matched_predictions.npz", allow_pickle=False) as matched:
        with np.load(run / "general_predictions.npz", allow_pickle=False) as general:
            for part, arrays in (("matched", matched), ("general", general)):
                change = arrays["bias_overflow_logits"] - arrays["native_overflow_logits"]
                expected = np.zeros_like(change)
                expected[..., 1] = lock["bias"]
                np.testing.assert_allclose(change, expected, atol=3e-6)
                a, b = arrays["full_norms"], arrays["random_norms"]
                nz = a > 1e-9
                assert int(nz.sum()) == result["norm_match"][part]["nonzero"]
                assert int((nz & (np.abs(a-b) <= .01*a)).sum()) == result["norm_match"][part]["within_1pct"]

            margin_interactions = {}
            for arm in ARMS:
                logits = matched[f"{arm}_overflow_logits"]
                pred = matched[f"{arm}_digits"]
                assert np.array_equal(logits.argmax(-1), pred[:, :, 0])
                gap = logits[:, :, 1] - logits[:, :, 0]
                at9 = gap[:, 4] - gap[:, 1]
                v = {"8": at9 - (gap[:, 3] - gap[:, 0]), "10": at9 - (gap[:, 5] - gap[:, 2])}
                margin_interactions[arm] = v
                for state, values in v.items():
                    np.testing.assert_allclose(values.mean(),
                        result["factorial"]["arms"][arm]["interaction"][state]["mean"], atol=2e-6)
                for i, cell in enumerate(CELLS):
                    assert np.isclose((pred[:, i, 0] == case["truth"][:, i, 0]).mean(),
                                      result["factorial"]["arms"][arm]["cells"][cell]["overflow"]["mean"])
                labels = cases["general"]["truth"]
                old = (general["native_digits"] == labels).all(1)
                new = (general[f"{arm}_digits"] == labels).all(1)
                category = cases["general"]["category"]
                strata = {name: category == i for i, name in enumerate(STRATA)}
                strata["carry"] = category > 0
                for k, mask in strata.items():
                    metrics = result["general"][arm][k]
                    assert int((mask & new & ~old).sum()) == metrics["corrected"]
                    assert int((mask & ~new & old).sum()) == metrics["corrupted"]
            for pair, stats in result["factorial"]["comparisons"].items():
                first, second = pair.split("_vs_")
                for state in ("8", "10"):
                    delta = margin_interactions[first][state] - margin_interactions[second][state]
                    np.testing.assert_allclose(delta.mean(), stats["interaction"][state]["mean"], atol=2e-6)
    return {"status": "PASS", "distinct_ordered_inputs": {k: len(c["tokens"]) for k, c in cases.items()},
            "tuples": 512, "matched_cells": 6, "arms": list(ARMS),
            "paired_interactions_recounted": True, "norm_matching_recounted": True,
            "corrections_and_corruptions_recounted": True, "all_input_and_raw_array_digests_verified": True}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ("run", "archive", "out"):
        ap.add_argument(arg, type=Path)
    args = ap.parse_args()
    result = audit(args.run, args.archive)
    write(args.out, result)
    print(result)
