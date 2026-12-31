"""Audit frozen-file hashes and recount held-out arithmetic without model forwards."""
from __future__ import annotations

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

from .fit import STUDY, history
from .run import ARMS, CELLS, factorial_stats, general_stats, ratios, select, success


def arrays(file):
    with np.load(file, allow_pickle=False) as payload:
        return dict(payload)


def verify(raw, archive):
    fit, lock, result = (load_json(raw / f) for f in ("fit_receipt.json", "freeze.json", "result.json"))
    assert fit["status"] == "FIT_COMPLETE" and not result["smoke"]
    assert fit["source_commit"] == lock["source_commit"]
    assert lock["choice"] == result["settings"] and lock["bias"] == result["bias"]
    assert sha256(STUDY / "PROTOCOL.md") == fit["protocol_sha256"]
    assert sha256(raw / "fit_receipt.json") == lock["fit_receipt_sha256"]
    assert sha256(raw / "freeze.json") == result["frozen_sha256"]
    assert sha256(raw / "fit_inputs.npz") == fit["fit_inputs_sha256"]
    assert sha256(raw / "recipient_fit.pt") == fit["fit_sha256"]
    assert sha256(Path(fit["weak"]["checkpoint_path"])) == fit["weak"]["checkpoint"]["weights_sha256"]
    assert sha256(Path(fit["lineage"]["checkpoint"])) == fit["lineage"]["checkpoint_sha256"]
    for filename, checksum in fit["lineage"]["archive"].items():
        assert sha256(Path(filename)) == checksum
    for name, digest in (lock["discovery_sha256"] | result["holdout_sha256"]).items():
        assert sha256(raw / name) == digest

    seen, checksums = history()
    assert checksums == fit["prior_input_hashes"]
    pipeline, _ = legacy_modules(archive / "code")
    data = pipeline.taskdef.data

    def check_rows(operands, split, reverse=False, reserve_reverse=False):
        d, e = torch.tensor(operands).reshape(-1, 5, 2).long().unbind(-1)
        assert data.in_split(d, e, split).all()
        if reverse:
            assert data.in_split(e, d, split).all()
        ordered = {case_id(a, b) for a, b in zip(d, e, strict=True)}
        reversed_ids = {case_id(b, a) for a, b in zip(d, e, strict=True)}
        assert len(ordered) == len(d) and not ordered.intersection(seen)
        seen.update(ordered | reversed_ids if reserve_reverse else ordered)
        return d, e

    fit_inputs = arrays(raw / "fit_inputs.npz")
    assert len(fit_inputs["operands"]) == fit["batches"] * fit["batch_size"] == 3072
    assert len(fit_inputs["faithfulness_operands"]) == 256
    check_rows(fit_inputs["operands"], "discovery", reserve_reverse=True)
    check_rows(fit_inputs["faithfulness_operands"], "validation", reserve_reverse=True)
    assert all(len(fit_inputs[c]) == 32 for c in CELLS)
    cases = {}
    for label, split in (("discovery", "validation"), ("calibration", "validation"),
                         ("general", "confirmation"), ("matched", "confirmation")):
        cases[label] = case = arrays(raw / f"{label}_inputs.npz")
        d, e = check_rows(case["operands"], split, label == "general")
        truth, prop, _ = targets(data, torch.stack((d, e), -1))
        assert np.array_equal(data.tokens(d, e), case["tokens"])
        assert np.array_equal(truth, case["truth"].reshape(-1, 6))
        assert np.array_equal(prop, case["prop"].reshape(-1, 6))
        assert np.array_equal(truth != data.by_position(data.labels(d, e, "nocarry")),
                              case["dependent"].reshape(-1, 6))
    assert np.array_equal(np.bincount(cases["general"]["category"]), np.repeat(1024, len(STRATA)))
    n = result["n_factorial_tuples"]
    assert n == 128
    case = cases["matched"]
    operands = case["operands"].reshape(n, 2, 3, 5, 2)
    assert (operands[:, :, :, 1:4].sum(-1) == 9).all()
    assert (operands[:, :, :, 1:4] == operands[:, :1, :1, 1:4]).all()
    assert (operands[:, :, :, 4].sum(-1) == [8, 9, 10]).all()
    assert (operands[:, 0, :, 4] == operands[:, 1, :, 4]).all()
    assert (operands[:, :, :, 0] == operands[:, :, :1, 0]).all()
    assert ((operands[:, :, :, 0].sum(-1) >= 10) == [[[False], [True]]]).all()
    assert np.array_equal(case["truth"][:, :, 0], np.tile([0, 0, 1, 0, 1, 1], (n, 1)))
    assert case["orientation"].sum() == n // 2

    discovery = arrays(raw / "discovery_predictions.npz")
    d_truth, d_cat = cases["discovery"]["truth"], cases["discovery"]["category"]
    for row in lock["discovery"]:
        for arm in ARMS[:-1]:
            ok = (discovery[f'{row["lambda"]}_{arm}'] == d_truth).all(1)
            assert row[arm] == {"carry": ok[d_cat > 0].mean(), "no_carry": ok[d_cat == 0].mean()}
    for arm in ARMS[1:-1]:
        assert np.array_equal(discovery[f"0.0_{arm}"], discovery["0.0_native"])
    assert select(lock["discovery"], lock["discovery"][0]["native"]["no_carry"]) == lock["choice"]
    assert arrays(raw / "calibration_shifts.npz")["delta"].astype(np.float64).mean() == lock["bias"]
    general = arrays(raw / "general_predictions.npz")
    matched = arrays(raw / "matched_predictions.npz")
    for scored in (general, matched):
        delta = scored["bias_overflow"] - scored["native_overflow"]
        expected = np.zeros_like(delta)
        expected[..., 1] = lock["bias"]
        np.testing.assert_allclose(delta, expected, atol=3e-6)
        for arm in ARMS:
            assert np.array_equal(scored[f"{arm}_overflow"].argmax(-1), scored[f"{arm}_digits"][..., 0])
    assert general_stats(general, cases["general"]) == result["general"]
    assert factorial_stats(matched, case) == result["matched"]
    budget = {"general": ratios(general), "matched": ratios(matched)}
    assert budget == result["norm_audits"]
    assert success(result["general"], budget["general"]) == result["extend"]
    return {"status": "PASS", "execution_commit": lock["source_commit"],
            "raw_hashes_validated": True, "checkpoint_and_source_hashes_validated": True,
            "all_fresh_splits_verified": True, "six_state_design_verified": True,
            "no_op_and_scalar_control_verified": True, "summary_metrics_recounted": True,
            "distinct_ordered_inputs": {k: len(c["tokens"]) for k, c in cases.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("raw", "archive", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    verdict = verify(args.raw, args.archive)
    write(args.out, verdict)
    print(verdict)
