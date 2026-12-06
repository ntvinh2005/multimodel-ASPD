"""Reanalyze Experiment A from sealed CPU-readable artifacts."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import yaml

from aspd.multimodel.cli.report_aspd_layer_coherence import interpretability, scalar
from aspd.multimodel.discovery.layer_coherence import (
    BANKS,
    MODELS,
    coherence,
    distribution,
    sensitivity_from_sums,
)
from aspd.multimodel.discovery.open_ended_cache import open_manifest, seal, sha, write_json

SOURCE_COMMIT = "b6d891c9fb6949b11b6242a2230ea5507751d077"
CHECKPOINT = "735cd57374090db7c0145315d01d9f447799a77a37941d66e4bbeafa412b4969"
STAGES = ("raw", "normalized", "relative_code", "binary", "fixed_normalization")
SCOPES = ("global", *MODELS)
CODE_EPSILON = 1e-8
TIE_TOLERANCE = 1e-10


def sensitivities(archive):
    fires = archive["clean_firing_counts"]
    absolute = archive["clean_active_stage_abs_signed"][:, :, 0]
    return np.stack(
        [
            absolute[:, 0],
            absolute[:, 1],
            archive["relative_code_clean_active"],
            sensitivity_from_sums(archive["deactivated"], fires),
            sensitivity_from_sums(archive["normalization_split_sums"][:, 4], fires),
        ]
    )


def scope_indices(conditions):
    return {
        "global": list(range(len(conditions))),
        **{
            model: [i for i, (name, _) in enumerate(conditions) if name == model]
            for model in MODELS
        },
    }


def describe(values):
    result = distribution(values)
    result.pop("le2")
    return result


def paired(first, second, population):
    valid = population & np.isfinite(first) & np.isfinite(second)
    delta = (second - first)[valid]
    return {
        "common_gates": int(valid.sum()),
        "excluded_first_only_undefined": int(
            (population & ~np.isfinite(first) & np.isfinite(second)).sum()
        ),
        "excluded_second_only_undefined": int(
            (population & np.isfinite(first) & ~np.isfinite(second)).sum()
        ),
        "excluded_both_undefined": int(
            (population & ~np.isfinite(first) & ~np.isfinite(second)).sum()
        ),
        "first_median": scalar(np.median(first[valid])) if valid.any() else None,
        "second_median": scalar(np.median(second[valid])) if valid.any() else None,
        "delta": describe(delta),
        "higher": int((delta > TIE_TOLERANCE).sum()),
        "lower": int((delta < -TIE_TOLERANCE).sum()),
        "tied": int((np.abs(delta) <= TIE_TOLERANCE).sum()),
    }


def summarize_scope(values, floors, populations):
    scores = coherence(values, floors)
    maxima = values.max(axis=-2)
    result = {}
    for name, member in populations.items():
        result[name] = {
            "population": int(member.sum()),
            "stages": {
                stage: {
                    **distribution(scores[i, member]),
                    "max_sensitivity": describe(maxima[i, member]),
                    "observed_no_change": int((member & (maxima[i] == 0)).sum()),
                    "positive_at_or_below_floor": int(
                        (member & (maxima[i] > 0) & (maxima[i] <= floors[i])).sum()
                    ),
                    "unavailable_sensitivity": int((member & ~np.isfinite(maxima[i])).sum()),
                }
                for i, stage in enumerate(STAGES)
            },
            "paired": {
                key: paired(scores[first], scores[second], member)
                for key, first, second in (
                    ("normalized_minus_raw", 0, 1),
                    ("fixed_minus_raw", 0, 4),
                    ("normalized_minus_fixed", 4, 1),
                    ("relative_code_minus_normalized", 1, 2),
                    ("binary_minus_normalized", 1, 3),
                )
            },
        }
    return result, scores, maxima


def example_sensitivities(clean, edited):
    if (clean[:, 3] <= 0).any():
        raise ValueError("anchor example includes a non-clean-active gate")
    delta = np.abs(edited - clean)
    return np.stack(
        [
            delta[:, :, 0],
            delta[:, :, 1],
            delta[:, :, 3] / (clean[:, 3] + CODE_EPSILON),
            (edited[:, :, 3] <= 0).astype(float),
        ]
    )


def aggregation(values, counts, floor):
    """Compare both orders on identical resolved units, using clean-active weights."""
    per_unit = coherence(values, floor)
    included = np.isfinite(per_unit) & (counts > 0)
    weights = np.where(included, counts, 0)
    total_weight = weights.sum(axis=0)
    averaged_first = sensitivity_from_sums(
        np.where(included[:, None, :], values * weights[:, None, :], 0).sum(axis=0),
        total_weight,
    )
    coherence_first = sensitivity_from_sums(
        (np.where(included, per_unit, 0) * weights).sum(axis=0), total_weight
    )
    enough = included.sum(axis=0) >= 2
    average_first = coherence(averaged_first, floor)
    owner = np.argmax(values, axis=1)
    min_owner = np.where(included, owner, values.shape[1]).min(axis=0)
    max_owner = np.where(included, owner, -1).max(axis=0)
    return {
        "per_unit": distribution(per_unit[counts > 0]),
        "all_active_unit_gate_pairs": int((counts > 0).sum()),
        "gates_with_one_resolved_unit": int((included.sum(axis=0) == 1).sum()),
        "gates_with_multiple_resolved_units": int(enough.sum()),
        "different_dominant_layer": int((enough & (min_owner != max_owner)).sum()),
        "units_le2_aggregate_gt2": int(
            (enough & ((per_unit <= 2) & included).any(axis=0) & (average_first > 2)).sum()
        ),
        "average_sensitivity_first_minus_coherence_first": paired(
            coherence_first, average_first, enough
        ),
        "average_sensitivity_first": distribution(average_first[enough]),
        "coherence_first": distribution(coherence_first[enough]),
    }


def normalization_and_competition(archive, bank_metadata):
    fires = archive["clean_firing_counts"]
    absolute, signed = archive["clean_active_stage_abs_signed"].transpose(2, 0, 1, 3)
    split = archive["normalization_split_sums"]
    fixed_abs, fixed_signed, rebase_abs, rebase_signed = [
        sensitivity_from_sums(split[:, i], fires) for i in range(4, 8)
    ]
    penalty = signed[:, 2] - signed[:, 3]
    residue = float(np.nanmax(np.abs(signed[:, 1] - fixed_signed - rebase_signed)))
    if residue > 1e-7 or np.nanmin(penalty) < -1e-7:
        raise ValueError("normalization or signed BatchTopK decomposition failed")
    arms = [arm for bank in bank_metadata for arm in bank["arms"] if arm["protocol"] == "zero"]
    total = sum(arm["active_clean"] for arm in arms)
    strict = sum(arm["retained_strictly_above_clean_threshold"] for arm in arms)
    ties = sum(arm["clean_active_tied_at_clean_threshold"] for arm in arms)
    return {
        "signed_split_max_closure_error": residue,
        "max_fixed_absolute_per_gate": describe(fixed_abs.max(axis=0)),
        "max_rebase_absolute_per_gate": describe(rebase_abs.max(axis=0)),
        "mean_absolute_by_stage_weighted_by_clean_firings": {
            name: float(np.nansum(values * fires) / (len(arms) / len(bank_metadata) * fires.sum()))
            for name, values in (
                ("raw", absolute[:, 0]),
                ("fixed_normalization", fixed_abs),
                ("rebasing", rebase_abs),
                ("normalized", absolute[:, 1]),
                ("post_relu", absolute[:, 2]),
                ("continuous_code", absolute[:, 3]),
                ("additional_score_removed_by_batchtopk", penalty),
            )
        },
        "full_pool_clean_active_retention": sum(arm["retained"] for arm in arms) / total,
        "fixed_clean_threshold_retention_bounds": [strict / total, (strict + ties) / total],
        "observed_active_features_in_pool": [
            arm.get("observed_active_features_in_pool", arm.get("effective_dictionary_size"))
            for arm in arms
        ],
        "observed_active_features_across_pools_by_layer": (archive["masked_firing_rate"] > 0)
        .sum(axis=1)
        .tolist(),
    }


def summarize_bank(run, review, pools, site, config, evidence):
    bank_metadata = [pool["banks"][site] for pool in pools]
    old_bank = json.loads((review / f"{site}.json").read_text())
    conditions = old_bank["conditions"]
    if len({tuple(c) for c in conditions}) != 24 or any(
        [[arm["model"], arm["layer"]] for arm in bank["arms"] if arm["protocol"] == "zero"]
        != conditions
        for bank in bank_metadata
    ):
        raise ValueError("layer arm order changed")
    if any(sum(name == model for name, _ in conditions) != 8 for model in MODELS):
        raise ValueError("an expected model is missing its eight layers")
    with np.load(review / f"{site}-stage-summary.npz") as stored:
        archive = dict(stored)
    fires = archive["clean_firing_counts"]
    observed = fires > 0
    if len(fires) != 8192 or fires.sum() != len(pools) * 2048 * 32:
        raise ValueError("unexpected original natural support population")
    if not np.array_equal(fires, [row["fires"] for row in old_bank["gates"]]):
        raise ValueError("stage and gate ledgers disagree on clean support")
    contribution = np.asarray(
        [
            np.nan if row["contribution"] is None else row["contribution"]
            for row in old_bank["gates"]
        ]
    )
    values = sensitivities(archive)
    populations = {"observed": observed, "at_least_20": fires >= 20}
    scopes = scope_indices(conditions)
    docs = sorted({doc for pool in pools for doc in pool["documents"]})
    doc_sums = np.zeros((len(docs), 24, len(fires)))
    doc_counts = np.zeros((len(docs), len(fires)))
    repeat = np.zeros((4, len(fires)))
    snapshots, snapshot_counts = [], []
    for k, (pool, metadata) in enumerate(zip(pools, bank_metadata, strict=True)):
        with np.load(run / f"pool-{k:03d}-{site}.npz") as data:
            repeat = np.maximum(repeat, data["numeric_floor"])
            ids = [docs.index(doc) for doc in pool["documents"]]
            np.add.at(doc_sums, ids, data["normalized_document_sums"])
            np.add.at(doc_counts, ids, data["active_by_doc"])
        for snapshot in metadata["examples"]:
            if [[arm["model"], arm["layer"]] for arm in snapshot["zero"]] != conditions:
                raise ValueError("snapshot layer arm order changed")
            ids = np.asarray(snapshot["gates"])
            clean = np.asarray(snapshot["clean"])
            edited = np.asarray([arm["readouts"] for arm in snapshot["zero"]])
            padded = np.full((4, 24, len(fires)), np.nan)
            padded[:, :, ids] = example_sensitivities(clean, edited)
            snapshots.append(padded)
            snapshot_counts.append(np.isin(np.arange(len(fires)), ids).astype(int))
    if not np.array_equal(doc_counts.sum(axis=0), fires):
        raise ValueError("document sums disagree with bank support")
    # These archived replays are exact. A nonzero repeat would require appropriate
    # stage-level bound arrays, including fixed-standardization and binary support.
    if repeat.any():
        raise ValueError("this canary adapter requires exact archived clean stage repeats")
    floors = np.zeros((len(STAGES), len(fires)))
    floors[1] = config["minimum_numeric_floor"] * config["resolution_multiplier"]

    by_scope, scores, maxima = {}, [], []
    for scope, indices in scopes.items():
        summary, score, maximum = summarize_scope(values[:, indices], floors, populations)
        by_scope[scope] = summary
        scores.append(score)
        maxima.append(maximum)
    scores = np.stack(scores)
    maxima = np.stack(maxima)
    cutpoints = np.unique(
        np.quantile(contribution[np.isfinite(contribution)], [0, 0.25, 0.5, 0.75])
    )
    contribution_strata = []
    for index, lower in enumerate(cutpoints):
        upper = cutpoints[index + 1] if index + 1 < len(cutpoints) else np.inf
        eligible = observed & (contribution >= lower) & (contribution < upper)
        summary, _, _ = summarize_scope(values, floors, {"eligible": eligible})
        contribution_strata.append(
            {"lower": float(lower), "upper_exclusive": scalar(upper), **summary["eligible"]}
        )

    snapshots = np.stack(snapshots)
    snapshot_counts = np.stack(snapshot_counts)
    doc_means = sensitivity_from_sums(doc_sums, doc_counts[:, None])
    by_snapshot = {
        scope: {
            stage: aggregation(snapshots[:, j, indices, :], snapshot_counts, floors[j])
            for j, stage in enumerate(STAGES[:4])
        }
        for scope, indices in scopes.items()
    }
    correlations = {}
    for j, stage in enumerate(STAGES):
        rows = [
            {"global": scalar(score), "fires": int(count), "contribution": scalar(magnitude)}
            for score, count, magnitude in zip(scores[0, j], fires, contribution, strict=True)
        ]
        correlations[stage] = interpretability(evidence, rows, site)
    gates = {
        "firingCounts": fires.astype(int).tolist(),
        "contribution": json_array(contribution),
        "coherence": json_array(scores),
        "maxSensitivity": json_array(maxima),
    }
    return {
        "conditions": conditions,
        "observed_gates": int(observed.sum()),
        "unobserved_gates": int((~observed).sum()),
        "low_support_gates": int((observed & (fires < 20)).sum()),
        "scopes": by_scope,
        "physical_contribution_strata_global": contribution_strata,
        "physical_contribution_unavailable_observed": int(
            (observed & ~np.isfinite(contribution)).sum()
        ),
        "interpretability_global": correlations,
        "normalization_and_competition": normalization_and_competition(archive, bank_metadata),
        "example_anchor_count": len(snapshot_counts),
        "snapshot_aggregation": by_snapshot,
        "normalized_document_aggregation": {
            scope: aggregation(doc_means[:, indices], doc_counts, floors[1])
            for scope, indices in scopes.items()
        },
        "normalized_document_bootstrap_original": old_bank["bootstrap"],
    }, gates


def json_array(values):
    return np.where(np.isfinite(values), values, None).tolist()


def run_reanalysis(run, review, evidence_path, config_path, output):
    source, source_seal = open_manifest(run)
    stage_archive, review_seal = open_manifest(review)
    if (
        source["checkpoint_sha256"] != CHECKPOINT
        or source["lane"] != "canary"
        or source["qualified"] is not False
        or source["pool_indices"] != [512, 513]
        or stage_archive["measurement_sha256"] != source_seal
        or stage_archive["evidence_sha256"] != sha(evidence_path)
        or stage_archive["config_sha256"] != sha(config_path)
        or source["config_sha256"] != stage_archive["config_sha256"]
    ):
        raise ValueError(
            "Experiment A configuration, precision verdict, or artifact lineage mismatch"
        )
    evidence = json.loads(evidence_path.read_text())
    if evidence["checkpoint_sha256"] != CHECKPOINT:
        raise ValueError("interpretability evidence checkpoint mismatch")
    config = yaml.safe_load(config_path.read_text())
    pools = [
        json.loads((run / f"pool-{index:03d}.json").read_text())
        for index in range(len(source["pool_indices"]))
    ]
    if any(len(pool["anchors"]) != 2048 for pool in pools):
        raise ValueError("expected complete original BatchTopK pools")
    summary = {
        "schemaVersion": 1,
        "sourceCommit": SOURCE_COMMIT,
        "checkpointSha256": CHECKPOINT,
        "sourceMeasurementSeal": source_seal,
        "sourceStageArchiveSeal": review_seal,
        "poolIndices": source["pool_indices"],
        "anchors": sum(len(pool["anchors"]) for pool in pools),
        "documents": len({doc for pool in pools for doc in pool["documents"]}),
        "crossPrecisionQualified": source["qualified"],
        "stages": list(STAGES),
        "scopes": list(SCOPES),
        "banks": {},
    }
    output.mkdir(parents=True, exist_ok=False)
    files = ["summary.json"]
    for site in BANKS:
        summary["banks"][site], gates = summarize_bank(
            run, review, pools, site, config, evidence["rows"]
        )
        file = f"{site}-gates.json.gz"
        payload = json.dumps(gates, allow_nan=False, separators=(",", ":"))
        (output / file).write_bytes(gzip.compress(payload.encode(), mtime=0))
        files.append(file)
    write_json(output / "summary.json", summary)
    seal(
        output,
        {
            "source_commit": SOURCE_COMMIT,
            "checkpoint_sha256": CHECKPOINT,
            "measurement_sha256": source_seal,
            "stage_archive_sha256": review_seal,
            "background_pool_sha256": source["source_pools_sha256"],
            "evidence_sha256": stage_archive["evidence_sha256"],
            "config_sha256": stage_archive["config_sha256"],
            "source_slurm_job_id": source["slurm_job_id"],
            "analysis_device": "cpu",
        },
        files,
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "review", "evidence", "config", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    summary = run_reanalysis(args.run, args.review, args.evidence, args.config, args.output)
    print(f"Reanalyzed {summary['anchors']} anchors across {summary['documents']} documents")


if __name__ == "__main__":
    main()
