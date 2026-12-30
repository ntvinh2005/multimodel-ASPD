"""Independent data, metric and checkpoint recount for the completed toy run."""
from hashlib import file_digest
import json
from pathlib import Path
import sys

import numpy as np

from experiments.toy_amplify_v1.cases import STRATA


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_text())


def operands(arrays):
    x = arrays["operands"].astype("int64")
    powers = 10 ** np.arange(5)
    a, b = (x[:, :, i] @ powers for i in (0, 1))
    return a, b


def unordered(a, b):
    return np.minimum(a, b) * 100000 + np.maximum(a, b)


def compare(a, b):
    assert a is None and b is None or a is not None and b is not None and np.isclose(a, b, atol=1e-12), (a, b)


def rates(p, truth, prop, units):
    correct = p == truth
    masks = {"exact": correct.all(1), "digits": correct, "overflow": correct[:, 0],
             "propagation": correct[prop], "units_propagation": correct[units]}
    return {k: float(v.mean()) if v.size else None for k, v in masks.items()}


def recount(payload, held, path):
    with np.load(path, allow_pickle=False) as array:
        for key in held:
            assert np.array_equal(held[key], array[key]), key
        truth = array["truth"]
        rows = array["category"]
        values = {k.removeprefix("prediction_"): array[k] for k in array.files if k.startswith("prediction_")}
        regions = {name: rows == i for i, name in enumerate(STRATA)}
        regions["carry"] = rows != 0
        checked = 0
        for name, result in payload["comparisons"].items():
            target, opponent = name.split("_vs_", 1) if "_vs_" in name else (name, "weak")
            for group, m in regions.items():
                rep = result[group]
                parts = {k: q[m] for k, q in values.items()}
                a, b, c = ((parts[k] == truth[m]).all(1) for k in (target, "weak", opponent))
                assert rep["n"] == int(m.sum())
                assert rep["corrected"] == int((a & ~b).sum()) and rep["corrupted"] == int((b & ~a).sum())
                assert rep["comparison_wins"] == int((a & ~c).sum()) and rep["comparison_losses"] == int((c & ~a).sum())
                assert rep["native_errors"] == int((~b).sum())
                compare(rep["relative_error_reduction"], float((a.sum()-b.sum())/(~b).sum()) if (~b).any() else None)
                for key, prediction in (("edited", target), ("comparison", opponent), ("native", "weak")):
                    vals = rates(parts[prediction], truth[m], array["prop"][m], array["units"][m])
                    for metric, value in vals.items():
                        compare(rep[key][metric], value)
                for metric in rep["edited"]:
                    a_rate = rep["edited"][metric]
                    compare(rep["difference"][metric], a_rate - rep["comparison"][metric] if a_rate is not None else None)
                checked += 1
        slots = [key.removeprefix("norm_shared_") for key in array.files if key.startswith("norm_shared_")]
        baseline = np.stack([array["norm_shared_" + slot] for slot in slots])
        valid = baseline > 1e-9
        for c in ("random", "local"):
            norms = np.stack([array[f"norm_{c}_" + slot] for slot in slots])
            assert np.isfinite(baseline).all() and np.isfinite(norms).all()
            rec = payload["norm_matching"][c]
            assert rec == {"nonzero_slots": int(valid.sum()),
                           "within_1pct": int((valid & (abs(baseline - norms) <= .01 * baseline)).sum()),
                           "zero_control_with_nonzero_target": int((valid & (norms <= 1e-9)).sum())}
        return checked


def verify_screen(row, path):
    design = row["design"]
    with np.load(path, allow_pickle=False) as array:
        c = array["category"] != 0
        for cell in design["screen"]:
            name = f'{cell["scope"]}_{cell["lambda"]}'
            if cell["aligned"]:
                name = "aligned_" + name
            exact = (array[name] == array["truth"]).all(1)
            compare(float(exact[c].mean()), cell["carry"])
            compare(float(exact[~c].mean()), cell["no_carry"])
    options = [x for x in design["screen"] if not x["aligned"] and x["lambda"] > 0
               and (row["eligibility"][x["scope"]] or not any(row["eligibility"].values()))]
    baseline = design["baseline"]["no_carry"]["metrics"]["exact"]
    safe = [x for x in options if x["no_carry"] >= baseline - .01]
    best = max(safe or options, key=lambda x: (x["carry"], x["no_carry"], -x["lambda"], x["scope"] == "sender"))
    assert design["selection"] == {key: best[key] for key in ("scope", "lambda", "aligned")}


def expected_success(row, kind):
    rep = row[kind]
    checks = rep["comparisons"]
    matching = rep["norm_matching"]["random"]
    return bool(row["eligibility"][row["design"]["selection"]["scope"]]
                and checks["shared"]["carry"]["difference"]["exact"] >= .02
                and checks["shared"]["carry"]["ci95"]["exact"][0] > 0
                and checks["shared_vs_random"]["carry"]["ci95"]["exact"][0] > 0
                and checks["shared"]["no_carry"]["ci95"]["exact"][0] >= -.01
                and matching["nonzero_slots"] and matching["within_1pct"] / matching["nonzero_slots"] >= .95)


def main(root, receipt):
    result = load(root / "result.json")
    frozen = load(root / "frozen.json")
    assert result["frozen_sha256"] == digest(root / "frozen.json")
    assert {int(row["seed"]) for row in result["rows"].values()} == {3001, 3002, 3003}
    assert frozen["strengths"] == [0., .25, .5, 1.]
    assert frozen["minimum_gain"] == .02 and frozen["no_carry_tolerance"] == .01 and frozen["min_trajectories"] == 2
    held = {}
    path = root / "confirmation_inputs.npz"
    if path.is_file():
        with np.load(path, allow_pickle=False) as array:
            held = {k: array[k] for k in array.files}
        a, b = operands(held)
        actual = (a + b)[:, None] // 10 ** np.arange(5, -1, -1) % 10
        assert np.array_equal(actual, held["truth"])
        assert np.array_equal(np.bincount(held["category"]), np.full(7, 2048))
        h = unordered(a, b)
        for name in ("monitor", "discovery", "calibration"):
            with np.load(root / f"{name}_inputs.npz", allow_pickle=False) as array:
                assert not np.isin(h, unordered(*operands(array))).any()
        assert (root / "frozen.json").stat().st_mtime_ns <= path.stat().st_mtime_ns
    compared, checkpoints, variants = 0, 0, 0
    for owner, row in result["rows"].items():
        for which in ("weak", "strong"):
            entry = row.get(which + "_receipt")
            if entry:
                assert digest(root / entry["weights"]) == entry["weights_sha256"]
                assert digest(root / entry["trajectory_checkpoint"]) == entry["trajectory_sha256"]
                checkpoints += 1
        design = row.get("design")
        if design:
            assert design == frozen["rows"][owner]["design"]
            assert digest(root / f"interventions-{owner}.pt") == design["operator_bundle_sha256"]
            assert design["zero_logits_equal"]
            verify_screen(row, root / f"discovery-{owner}.npz")
        for kind, name in (("confirmation", "confirmation"), ("alignment_confirmation", "alignment")):
            if kind in row:
                compared += recount(row[kind], held, root / f"{name}-{owner}.npz")
                variants += 1
                check = "success" if name == "confirmation" else "alignment_success"
                assert row.get(check) == expected_success(row, kind)
        if "confirmation" in row:
            assert row["recipient_weights_verified"]
    assert result["lineages_confirmed"] == sum("confirmation" in r for r in result["rows"].values())
    assert result["replications"] == sum(r.get("success", False) for r in result["rows"].values())
    out = {"status": "PASS", "job": result["job"], "terminal_sha256": digest(root / "result.json"),
           "frozen_sha256": result["frozen_sha256"], "checkpoint_pairs_files_verified": checkpoints,
           "confirmation_rows": int(len(held.get("truth", []))), "confirmation_variants_recounted": variants,
           "arm_by_cohort_comparisons_recounted": compared}
    receipt.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
