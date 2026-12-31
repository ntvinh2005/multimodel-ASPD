"""Independently recount a sealed direct-transplant run from saved predictions."""
import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.toy_amplify_v1.cases import targets
from experiments.toy_completion_v1.audit import sha256
from experiments.toy_completion_v1.cases import case_id
from experiments.toy_completion_v1.core import legacy_modules
from experiments.toy_distributed_v1.run import load_json
from experiments.toy_m4_circuit_v1.common import write
from experiments.toy_transplant_v1.run import reverse_heldout

from .cases import CELLS, NAMES, masks
from .run import earlier_inputs


def verify(run, archive):
    identity = load_json(run / "provenance.json")
    result = load_json(run / "result.json")
    frozen = load_json(run / "frozen.json")
    assert not result["smoke"] and result["lambda_zero_exact"]
    assert sha256(run / "frozen.json") == result["frozen_sha256"]
    assert sha256(run / "provenance.json") == frozen["provenance_sha256"]
    assert sha256(run / "operators.pt") == frozen["operator_sha256"]
    for name, checksum in (frozen["discovery_sha256"] | result["confirmation_sha256"]).items():
        assert sha256(run / name) == checksum
    for name, checksum in identity["receipts"].items():
        assert sha256(Path(name)) == checksum
    assert sha256(Path(identity["checkpoint"])) == identity["checkpoint_sha256"]
    for receipt in identity["weak"].values():
        path = Path(identity["weak_run"])
        assert sha256(path / receipt["weights"]) == receipt["weights_sha256"]
        assert sha256(path / receipt["trajectory_checkpoint"]) == receipt["trajectory_sha256"]

    pipeline, _ = legacy_modules(archive / "code")
    data = pipeline.taskdef.data
    seen, hashes = earlier_inputs()
    assert hashes == identity["history"]
    count = {}
    for label, split in (("discovery", "validation"), ("confirmation", "confirmation")):
        with np.load(run / f"{label}_inputs.npz", allow_pickle=False) as f:
            case = dict(f)
        operands = torch.tensor(case["operands"]).long()
        d, e = operands.unbind(-1)
        assert data.in_split(d, e, split).all()
        if label == "confirmation":
            assert reverse_heldout(data).in_split(d, e, split).all()
        ids = {case_id(a, b) for a, b in zip(d, e, strict=True)}
        assert len(ids) == len(d) and not ids.intersection(seen)
        seen.update(ids)
        count[label] = len(ids)
        assert np.array_equal(data.tokens(d, e), case["tokens"])
        truth, prop, _ = targets(data, operands)
        assert np.array_equal(truth, case["truth"]) and np.array_equal(prop, case["prop"])
        assert np.array_equal(truth != data.by_position(data.labels(d, e, "nocarry")),
                              case["dependent"])
        idx = masks(case)
        for cell in CELLS:
            keep = idx[cell]
            sums = d[keep] + e[keep]
            assert ((sums[:, 0] >= 10) == bool(int(cell[1]))).all()
            assert (sums[:, 1:4] == 9).all() and (sums[:, 4] == int(cell[3:])).all()
        assert all(idx[k].any() for k in NAMES)
        for seed, row in result["recipients"].items():
            with np.load(run / f"{label}-{seed}.npz", allow_pickle=False) as raw:
                base = (raw["native"] == case["truth"]).all(1)
                if label == "discovery":
                    for key in raw.files:
                        if "_0.0_" in key:
                            assert np.array_equal(raw[key], raw["native"])
                    continue
                for scope, arm in row["confirmation"].items():
                    assert arm["setting"] == frozen["choices"][seed]["scopes"][scope]
                    for metric in ("shared", "random"):
                        good = (raw[f"{scope}_{metric}"] == case["truth"]).all(1)
                        for category, mask in idx.items():
                            r = arm[metric][category]
                            assert int((mask & ~base & good).sum()) == r["corrected"]
                            assert int((mask & base & ~good).sum()) == r["corrupted"]
                            assert np.isclose(good[mask].mean(), r["edited"]["exact"])
                    a, b = (raw[f"{scope}_{kind}_norm"] for kind in ("shared", "random"))
                    nz = a > 1e-9
                    assert arm_match(a, b, nz) == arm["norm_matching"]

    return {"status": "PASS", "samples": count, "recipients": len(result["recipients"]),
            "all_receipts_and_array_hashes_verified": True,
            "checkpoint_weights_verified": True, "no_input_overlap": True,
            "exact_counts_and_norm_matches_recounted": True}


def arm_match(target, observed, nonzero):
    return {
        "nonzero": int(nonzero.sum()),
        "matched_within_1pct": int((nonzero & (np.abs(target - observed) <= .01 * target)).sum()),
        "missing_direction": int((nonzero & (observed <= 1e-9)).sum()),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "archive", "out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    result = verify(a.run, a.archive)
    write(a.out, result)
    print(result)
