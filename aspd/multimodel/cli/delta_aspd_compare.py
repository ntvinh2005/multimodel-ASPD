"""Pair held-out document evidence across completed Delta-ASPD arms."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from aspd.multimodel.v3.delta_aspd import ARMS, reconstruction_metrics
from aspd.multimodel.v3.delta_aspd_training import END_STEP
from aspd.multimodel.v3.experiment_c import sha256

# Freeze before opening the independent Delta-ASPD test pools.
MIN_RELATIVE_ERROR_IMPROVEMENT = 0.05
MIN_COSINE_GAIN = 0.01
MAX_ACTIVATION_FVU_INCREASE = 0.05
MAX_INTERNAL_FVU_INCREASE = 0.05
BOOTSTRAP_DRAWS = 2000

METRICS = ("native_squared_norm", "reconstructed_squared_norm", "error_squared_norm", "inner_product")


def key_rows(receipt):
    docs = defaultdict(lambda: defaultdict(lambda: np.zeros(4, dtype=np.float64)))
    for pool in receipt["pools"]:
        for physical in pool["parameter_delta"].values():
            bank = physical["bank"]
            for reference, modes in physical["reference_inputs"].items():
                for mode, measurements in modes.items():
                    if mode == "shared_delta_cross_term":
                        continue
                    for document, domain, measure in zip(
                        pool["document_ids"], pool["document_domains"], measurements, strict=True,
                    ):
                        moments = np.array([measure[key] for key in METRICS], dtype=np.float64)
                        if moments[0] == 0 and moments[1] == 0:
                            continue
                        for bank_scope in (bank, "all"):
                            docs[(reference, domain, bank_scope, mode)][document] += moments
    return docs


def metrics(moments):
    return reconstruction_metrics(dict(zip(METRICS, moments.tolist(), strict=True)))


def interval(changed, baseline):
    """Paired document bootstrap of R_delta difference, with original energy weighting."""
    if changed.shape != baseline.shape or changed.shape[0] < 2:
        return None
    rng = np.random.default_rng(0)
    draws = rng.integers(0, len(changed), size=(BOOTSTRAP_DRAWS, len(changed)))
    c, b = changed[draws].sum(axis=1), baseline[draws].sum(axis=1)
    valid = (c[:, 0] > 0) & (b[:, 0] > 0)
    if not valid.all():
        return None
    return np.quantile(c[:, 2] / c[:, 0] - b[:, 2] / b[:, 0], [0.025, 0.975]).tolist()


def compare(receipts):
    if not receipts or "DA0" not in receipts:
        raise ValueError("Matched DA0 measurements are required")
    base = receipts["DA0"]
    conditions = ("source_checkpoint_manifest_sha256", "calibration_sha256", "alignment_sha256", "design_sha256")
    pool_ids = [pool["ordered_anchors_sha256"] for pool in base["pools"]]
    for arm, row in receipts.items():
        if (
            row["scope"] != "delta_aspd_matched_heldout" or row["split"] != "test"
            or row["delta_aspd"]["arm"] != arm or row["optimizer_steps"] != END_STEP
            or row["unique_test_anchors"] != 8192 or row["dataset_sha256"] != base["dataset_sha256"]
            or [pool["ordered_anchors_sha256"] for pool in row["pools"]] != pool_ids
            or any(row["delta_aspd"][key] != base["delta_aspd"][key] for key in conditions)
        ):
            raise ValueError(f"Unmatched checkpoint or held-out anchor schedule in {arm}")
    baseline = key_rows(base)
    outcome = {}
    baseline_banks = base["dictionary_health"]["banks"]
    for arm, row in receipts.items():
        estimates, primary = [], []
        for (reference, domain, bank, mode), documents in sorted(key_rows(row).items()):
            values = np.stack(list(documents.values()))
            summary = metrics(values.sum(axis=0))
            reference_rows = baseline.get((reference, domain, bank, "full"))
            ci = None
            if reference_rows is not None and set(reference_rows) == set(documents):
                reference_values = np.stack([reference_rows[doc] for doc in documents])
                ci = interval(values, reference_values)
                reference_summary = metrics(reference_values.sum(axis=0))
                if arm != "DA0" and bank == "all" and mode == "full":
                    primary.append(bool(
                        ci and ci[1] < 0
                        and summary["r_delta"] <= reference_summary["r_delta"] * (1 - MIN_RELATIVE_ERROR_IMPROVEMENT)
                        and summary["cosine"] is not None and reference_summary["cosine"] is not None
                        and summary["cosine"] >= reference_summary["cosine"] + MIN_COSINE_GAIN
                    ))
            estimates.append({
                "reference": reference, "domain": domain, "bank": bank, "mode": mode,
                "documents": len(documents), **summary, "error_squared_norm": float(values[:, 2].sum()),
                "r_delta_difference_ci95_vs_full_da0": ci,
            })
        banks = row["dictionary_health"]["banks"]
        fvu_ok = all(
            banks[bank]["fvu_mean_by_objective"][key]
            <= baseline_banks[bank]["fvu_mean_by_objective"][key] + maximum
            for bank in ("pre", "mid")
            for key, maximum in (("activation_fvu", MAX_ACTIVATION_FVU_INCREASE),
                                 ("internal_fvu", MAX_INTERNAL_FVU_INCREASE))
        )
        outcome[arm] = {
            "reconstruction_criteria_met": len(primary) == 4 and all(primary),
            "ordinary_fvu_criteria_met": fvu_ok, "dictionary_health": row["dictionary_health"],
            "parameter_delta": estimates,
            "causal_specificity": "PENDING",
        }
    return outcome


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", action="append", nargs=2, metavar=("ARM", "JSON"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    refs = {arm: Path(path) for arm, path in args.receipt}
    if len(refs) != len(args.receipt) or not set(refs) <= set(ARMS):
        raise ValueError("Expected unique Delta-ASPD arms")
    measured = {arm: json.loads(path.read_bytes()) for arm, path in refs.items()}
    result = {
        "scope": "delta_aspd_matched_comparison",
        "receipt_sha256": {arm: sha256(path) for arm, path in refs.items()},
        "arms": compare(measured),
        "pending_arms": [arm for arm in ARMS if arm not in refs],
    }
    with args.output.open("x") as handle:
        json.dump(result, handle, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
