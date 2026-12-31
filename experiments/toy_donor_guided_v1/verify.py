"""Recount from sealed arrays and check the physical interface and split contracts."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.toy_amplify_v1.cases import STRATA, targets
from experiments.toy_completion_v1.audit import sha256
from experiments.toy_completion_v1.cases import case_id
from experiments.toy_distributed_v1.run import load_json
from experiments.toy_m4_circuit_v1.common import write
from experiments.toy_mechanism_v1.stats import draws, summary
from experiments.toy_recipient_adaptation_v1.verify import arrays
from experiments.toy_transplant_verification_v1.run import interactions, load

from .causal import EDGES
from .fit import BANKS, HERE, PREVIOUS, history, remember
from .run import (
    ARMS,
    audit_budget,
    decision,
    discovery_row,
    factorial_stats,
    general_stats,
    select,
)


def rows_array(case):
    return torch.as_tensor(case).long().reshape(-1, 5, 2)


def identities(operands):
    return [case_id(a, b) for a, b in zip(*rows_array(operands).unbind(-1), strict=True)]


def inputs(data, case, split, seen, *, reverse=False):
    operands = rows_array(case["operands"])
    d, e = operands.unbind(-1)
    assert data.in_split(d, e, split).all()
    if reverse:
        assert data.in_split(e, d, split).all()
    ids = identities(operands)
    assert len(set(ids)) == len(ids) and not seen.intersection(ids)
    seen.update(ids)
    truth, prop, _ = targets(data, operands)
    assert np.array_equal(data.tokens(d, e), case["tokens"])
    assert np.array_equal(truth, case["truth"].reshape(-1, 6))
    assert np.array_equal(prop, case["prop"].reshape(-1, 6))
    assert np.array_equal(truth != data.by_position(data.labels(d, e, "nocarry")), case["dependent"].reshape(-1, 6))


def recount_causal(raw, mode, item, case, general_case, factorial, general):
    if "causal" not in item:
        return False
    arm = item["choice"]["treatment"]
    g = arrays(raw / f"{mode}_general_causal.npz")
    f = arrays(raw / f"{mode}_matched_causal.npz")
    causal = item["causal"]
    boot = draws(case["orientation"], seed=101409)
    honest = general_case["category"] > 0
    truth = case["truth"][:, 4, 0]
    full = (general[f"{arm}_digits"] == general_case["truth"]).all(-1)
    m = factorial[f"{arm}_overflow"][..., 1] - factorial[f"{arm}_overflow"][..., 0]
    for key, row in causal["group_omissions"].items():
        new = (g[f"without_{key}_digits"] == general_case["truth"]).all(-1)
        assert row["exact_carry"] == new[honest].mean()
        assert row["full_only_carry"] == int((honest & full & ~new).sum())
        assert row["omitted_only_carry"] == int((honest & new & ~full).sum())
        target = ((factorial[f"{arm}_digits"][:, 4, 0] == truth).astype(float) -
                  (f[f"without_{key}_digits"][:, 4, 0] == truth))
        assert row["full_minus_omitted_target"] == summary(target, boot)
        effect = interactions(m - f[f"without_{key}_margin"][..., 0])
        assert row["full_minus_omitted_interaction"] == {k: summary(v, boot) for k,v in effect.items()}
    expected = {}
    for parent, child in EDGES:
        key = f"{parent}_to_{child}"
        delta = f[f"{key}_child_write_change"][:, 4, 0] - f[f"{key}_random_child_write_change"][:, 4, 0]
        replay = interactions(f[f"{key}_child_replay_margin"][..., 0])
        expected[key] = {"child_write_change_minus_random": summary(delta, boot),
                         "replay_interaction": {k: summary(v, boot) for k,v in replay.items()}}
    assert expected == causal["dependencies"]
    together = all(row["child_write_change_minus_random"]["ci95"][0] > 0
                   and all(x["ci95"][0] > 0 for x in row["replay_interaction"].values())
                   for row in expected.values())
    assert together == causal["passes_dependencies"]
    return together


def audit(raw, archive, weak_run):
    torch.set_num_threads(4)
    fit, lock, result = [load_json(raw / f) for f in ("fit_receipt.json", "freeze.json", "result.json")]
    assert not fit["smoke"] and not result["smoke"]
    assert fit["source_commit"] == lock["source_commit"] and fit["weights_unchanged"]
    assert sha256(HERE / "PROTOCOL.md") == fit["protocol_sha256"]
    assert sha256(raw / "fit_receipt.json") == lock["fit_receipt_sha256"]
    assert sha256(raw / "freeze.json") == result["frozen_sha256"]
    for file, digest in (fit["artifacts"] | lock["files"] | result["artifact_sha256"]).items():
        assert sha256(raw / file) == digest
    assert sha256(Path(fit["lineage"]["checkpoint"])) == fit["lineage"]["checkpoint_sha256"]
    assert sha256(Path(fit["weak"]["checkpoint_path"])) == fit["weak"]["checkpoint"]["weights_sha256"]
    for file, digest in fit["lineage"]["archive"].items():
        assert sha256(Path(file)) == digest
    data, _, direct, rand, _, _ = load(archive, weak_run)
    calibrated = arrays(raw / "calibration_inputs.npz")
    old = {name: arrays(PREVIOUS / f"{name}_inputs.npz")["operands"] for name in ("fit", "calibration")}
    reuse = set(identities(old["fit"][:768])) | set(identities(old["calibration"]))
    seen, provenance = history()
    assert fit["historical_inputs"] == provenance
    ids = identities(calibrated["operands"])
    cut = fit["fit_sequences"]
    assert cut == 2304 and fit["validation_sequences"] == 768 and len(ids) == 3072
    assert len(set(ids)) == len(ids) and not seen.intersection(ids[cut:])
    assert seen.intersection(ids[:cut]) == reuse
    assert np.array_equal(np.bincount(calibrated["context"][:cut]), [768]+[256]*6)
    assert np.array_equal(np.bincount(calibrated["context"][cut:]), [192]+[96]*6)
    assert np.array_equal(calibrated["split"], np.arange(len(ids)) >= cut)
    d, e = rows_array(calibrated["operands"][cut:]).unbind(-1)
    assert data.in_split(d, e, "validation").all()
    remember(seen, calibrated["operands"], reverse=True)
    raw_bank = arrays(raw / "calibration_activations.npz")
    adapters = torch.load(raw / "adapters.pt", weights_only=True, map_location="cpu")
    slots = [tuple(x) for x in fit["slots"]]
    assert slots == list(direct) and set(slots) == set(rand)
    assert all(len(x) == len(ids) for k,x in raw_bank.items() if not k.endswith("_donor_u"))
    for i, site in enumerate(slots):
        b, _, _ = adapters["alignment"][site[:2]]
        torch.testing.assert_close(b.T @ b, torch.eye(len(b)), atol=2e-6, rtol=0.)
        for bank, original in zip(BANKS, (direct, rand), strict=True):
            operator = original[site]
            u = torch.from_numpy(raw_bank[f"{i}_{bank}_donor_u"])
            torch.testing.assert_close(u, operator.u, atol=0., rtol=0.)
            x = torch.from_numpy(raw_bank[f"{i}_dx"])
            torch.testing.assert_close(x @ operator.v.T, torch.from_numpy(raw_bank[f"{i}_{bank}_read"]),
                                       atol=2e-6, rtol=2e-5)
            torch.testing.assert_close(u @ b, adapters["banks"][bank][site]["u"], atol=2e-6, rtol=2e-5)
            assert raw_bank[f"{i}_{bank}_gate"].dtype == np.bool_

    cases = {}
    for phase, split in (("discovery", "validation"), ("bias", "validation"),
                         ("general", "confirmation"), ("matched", "confirmation")):
        cases[phase] = case = arrays(raw / f"{phase}_inputs.npz")
        inputs(data, case, split, seen, reverse=phase == "general")
    assert np.array_equal(np.bincount(cases["general"]["category"]), [1024]*len(STRATA))
    assert np.array_equal(np.bincount(cases["discovery"]["category"]), [256]*len(STRATA))
    assert len(cases["bias"]["tokens"]) == 384
    nf = result["n_factorial_tuples"]
    assert nf == 512 and cases["matched"]["orientation"].sum() == nf//2
    case = cases["matched"]
    x = case["operands"].reshape(nf, 2, 3, 5, 2)
    assert (x[:, :, :, 1:4].sum(-1) == 9).all()
    assert (x[:, :, :, 1:4] == x[:, :1, :1, 1:4]).all()
    assert (x[:, :, :, 4].sum(-1) == [8, 9, 10]).all()
    assert (x[:, 0, :, 4] == x[:, 1, :, 4]).all()
    assert (x[:, :, :, 0] == x[:, :, :1, 0]).all()
    assert ((x[:, :, :, 0].sum(-1) >= 10) == [[[False], [True]]]).all()
    assert np.array_equal(case["truth"][:, :, 0], np.tile([0, 0, 1, 0, 1, 1], (nf, 1)))

    baselines = []
    transfer = False
    for mode, item in result["modes"].items():
        frozen = lock["modes"][mode]
        assert frozen["choice"] == item["choice"] == select(frozen["discovery"])
        assert arrays(raw / f"{mode}_bias_delta.npz")["delta"].mean() == frozen["bias"]
        prediction = arrays(raw / f"{mode}_discovery_predictions.npz")
        for i, row in enumerate(frozen["discovery"]):
            dose = row["lambda"]
            prefix = f"{dose}_"
            part = {k[len(prefix):]: v for k,v in prediction.items() if k.startswith(prefix)}
            if not i:
                assert dose == 0 and all(np.array_equal(v, part["native_digits"]) for v in part.values())
            assert discovery_row(part, cases["discovery"], dose) == row
        general = arrays(raw / f"{mode}_general_predictions.npz")
        factorial = arrays(raw / f"{mode}_matched_predictions.npz")
        for measured in (general, factorial):
            expected = np.zeros_like(measured["bias_overflow"])
            expected[..., 1] = frozen["bias"]
            np.testing.assert_allclose(measured["bias_overflow"]-measured["native_overflow"],
                                       expected, atol=4e-6)
            for arm in ARMS:
                assert np.array_equal(measured[f"{arm}_overflow"].argmax(-1), measured[f"{arm}_digits"][..., 0])
        baselines.append([(raw_[f"{arm}_digits"], raw_[f"{arm}_overflow"])
                          for raw_ in (general, factorial) for arm in ("native", "direct_reference")])
        arm = item["choice"]["treatment"]
        assert general_stats(general, cases["general"], arm) == item["general"]
        assert factorial_stats(factorial, case, arm) == item["matched"]
        assert item["budgets"] == {"general": audit_budget(general), "matched": audit_budget(factorial)}
        assert decision(item["choice"], item["general"], item["matched"]) == item["decision"]
        assert ("causal" in item) == item["decision"]["run_omissions"]
        connected = recount_causal(raw, mode, item, case, cases["general"], factorial, general)
        transfer |= mode == "matched" and item["decision"]["capability"] and item["decision"]["conditional_specificity"] and connected
    assert transfer == result["complete_mechanism_transfer_supported"]
    for pair_a, pair_b in zip(*baselines, strict=True):
        assert all(np.array_equal(a, b) for a, b in zip(pair_a, pair_b, strict=True))
    return {"status": "PASS", "source_commit": fit["source_commit"],
            "all_artifacts_hash_verified": True, "frozen_checkpoint_checks": True,
            "read_targets_and_write_rotation_verified": True, "historical_and_current_splits_disjoint": True,
            "allowed_calibration_reuse": len(reuse), "paired_statistics_recounted": True,
            "budget_checks_recounted": True, "direct_reference_same_across_regimes": True,
            "omissions_and_replay_recounted": True,
            "n_confirmation": {k: len(cases[k]["tokens"]) for k in ("general", "matched")}}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("raw", "archive", "weak-run", "out"):
        p.add_argument(f"--{key}", type=Path, required=True)
    args = p.parse_args()
    result = audit(args.raw, args.archive, args.weak_run)
    write(args.out, result)
    print(result)
