"""Produce sealed Experiment A research summaries and a measured Workbench payload."""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml
from scipy.stats import rankdata

from aspd.multimodel.discovery.layer_coherence import (
    BANKS,
    MODELS,
    STAGES,
    coherence,
    distribution,
    document_bootstrap,
    sensitivity_from_sums,
)
from aspd.multimodel.discovery.open_ended_cache import open_manifest, seal, sha, write_json


def scalar(value):
    return float(value) if np.isfinite(value) else None


def rows_json(value):
    return [scalar(x) for x in value]


def stratify(score, measure, valid):
    bounds = np.unique(np.quantile(measure[valid], [0, 0.25, 0.5, 0.75, 1])) if valid.any() else []
    result = []
    for i, (low, hi) in enumerate(zip(bounds[:-1], bounds[1:], strict=True)):
        upper = measure <= hi if i == len(bounds) - 2 else measure < hi
        result.append(
            {
                "lower": float(low),
                "upper": float(hi),
                **distribution(score[valid & (measure >= low) & upper]),
            }
        )
    return result


def interpretability(records, gate_rows, site):
    available = defaultdict(list)
    for entry in records:
        if entry["site"] != site:
            continue
        i = entry["gate"]
        if isinstance(i, int) and 0 <= i < len(gate_rows):
            available[entry["metric"], entry["evidence_status"]].append(
                (entry["value"], gate_rows[i])
            )
    result = []
    for (metric, status), values in sorted(available.items()):
        rows = [
            (v, r["global"], r["fires"], r["contribution"])
            for v, r in values
            if isinstance(v, (int, float)) and np.isfinite(v) and r["global"] is not None
        ]
        measure, partial = None, None
        if len(rows) >= 6:
            ranks = rankdata(np.asarray(rows), axis=0)
            if all(ranks[:, i].std() > 0 for i in range(2)):
                measure = float(np.corrcoef(ranks[:, :2].T)[0, 1])
                design = np.c_[np.ones(len(ranks)), ranks[:, 2:]]
                residual = (
                    ranks[:, :2] - design @ np.linalg.lstsq(design, ranks[:, :2], rcond=None)[0]
                )
                if all(np.linalg.norm(residual[:, i]) > 1e-8 for i in range(2)):
                    partial = scalar(np.corrcoef(residual.T)[0, 1])
        result.append(
            {
                "metric": metric,
                "evidence_status": status,
                "eligible_gates": len(rows),
                "spearman": measure,
                "partial_spearman_frequency_and_contribution": partial,
            }
        )
    return result


def summarize_bank(run, meta, manifest, site, spec, interpretability_rows):
    documents = sorted(set(manifest["documents"]))
    doc_indices = {doc: i for i, doc in enumerate(documents)}
    by_doc = None
    numeric = None
    active = None
    stats = None
    rate_rows = defaultdict(list)
    fvu_rows = defaultdict(list)
    reconstruction_doc = defaultdict(dict)
    context_index = defaultdict(list)
    diagnostic_rows = []
    anchor_count = 0
    conditions = None
    for index, pool in enumerate(meta):
        bank = pool["banks"][site]
        baseline = bank["baseline_fvu"]
        labels = [(a["model"], a["layer"]) for a in bank["arms"] if a["protocol"] == "zero"]
        if len(labels) != 24 or len(set(labels)) != 24:
            raise ValueError("bank is missing a prescribed layer intervention")
        if stats is not None and conditions != labels:
            raise ValueError("ordered bank arm registry changed across pools")
        conditions = labels
        anchor_count += len(pool["anchors"])
        scope = [doc_indices[d] for d in pool["documents"]]
        with np.load(run / f"pool-{index:03d}-{site}.npz") as arrays:
            docs = arrays["normalized_document_sums"]
            fires = arrays["active_by_doc"]
            if by_doc is None:
                n_features = docs.shape[-1]
                by_doc = np.zeros((len(documents), 24, n_features), dtype=np.float32)
                active = np.zeros((len(documents), n_features), dtype=np.float32)
                numeric = np.zeros((len(STAGES), n_features))
                contribution = np.zeros(n_features)
                stats = np.zeros((24, len(STAGES), 4, n_features), dtype=np.float64)
                extra = {
                    "normalization_split": np.zeros((24, 8, n_features), dtype=np.float64),
                    **{
                        name: np.zeros((24, n_features), dtype=np.float64)
                        for name in (
                            "relative",
                            "relative_active",
                            "fires",
                            "new_fires",
                            "lost_fires",
                        )
                    },
                }
            np.add.at(by_doc, scope, docs)
            np.add.at(active, scope, fires)
            numeric = np.maximum(numeric, arrays["numeric_floor"])
            contribution += arrays["contribution_sum"]
            flat = 0
            targets = list(baseline)
            for arm, result in enumerate(bank["arms"]):
                if "effective_dictionary_size" in result:
                    result["observed_active_features_in_pool"] = result.pop(
                        "effective_dictionary_size"
                    )
                kind = result["protocol"]
                label = (result["model"], result["layer"])
                if kind != "zero":
                    diagnostic_rows.append({"pool": index, **result})
                    continue
                stats[flat] += arrays[f"stages_{arm}"]
                for name, values in extra.items():
                    values[flat] += arrays[f"{name}_{arm}"]
                rate_rows[label].append(result)
                for k, value in result["fvu"].items():
                    fvu_rows[label, k].append(value - baseline[k])
                delta = arrays[f"fvu_document_delta_{arm}"] * len(meta[0]["anchors"])
                for doc, bits in zip(scope, delta, strict=True):
                    old = reconstruction_doc[label].get(doc)
                    reconstruction_doc[label][doc] = bits.copy() if old is None else old + bits
                flat += 1
        for example, reads in zip(pool["contexts"], bank["examples"], strict=True):
            for i, gate in enumerate(reads["gates"]):
                context_index[gate].append(
                    {
                        **example,
                        "clean": reads["clean"][i],
                        "zero": [arm["readouts"][i] for arm in reads["zero"]],
                        "singleAnchor": [arm["readouts"][i] for arm in reads["single_anchor"]],
                    }
                )
    active_count = active.sum(axis=0)
    floors = np.maximum(spec["minimum_numeric_floor"], numeric[1]) * spec["resolution_multiplier"]
    primary = sensitivity_from_sums(stats[:, 1, 2], active_count)
    absolute = np.max(primary, axis=0)
    global_coh = coherence(primary, floors)
    within = [coherence(primary[i : i + 8], floors) for i in range(0, 24, 8)]
    contribution = sensitivity_from_sums(contribution, active_count)
    low_support = spec["low_support_display_count"]
    gate_rows = []
    for i in range(n_features):
        resolved = bool(np.isfinite(global_coh[i]))
        top = conditions[int(np.argmax(primary[:, i]))] if resolved else None
        gate_rows.append(
            {
                "id": i,
                "fires": int(active_count[i]),
                "documents": int((active[:, i] > 0).sum()),
                "frequency": float(active_count[i] / anchor_count),
                "global": scalar(global_coh[i]),
                "within": [scalar(x[i]) for x in within],
                "absolute": scalar(absolute[i]),
                "dominant": top,
                "noiseFloor": float(floors[i]),
                "contribution": scalar(contribution[i]),
                "sensitivity": rows_json(primary[:, i]),
                "resolved": resolved,
                "lowSupport": bool(0 < active_count[i] < low_support),
            }
        )
    active_support = active_count > 0
    ci = document_bootstrap(
        by_doc, active, floors, repeats=spec["bootstrap_replicates"], seed=spec["seed"]
    )
    pooled_firing = sensitivity_from_sums(extra["fires"], np.asarray(anchor_count))
    observed_across_pools = (extra["fires"] > 0).sum(axis=1)
    n_doc = len(documents)
    rng = np.random.default_rng(spec["seed"])
    weights = rng.multinomial(n_doc, np.full(n_doc, 1 / n_doc), size=spec["bootstrap_replicates"])
    doc_sizes = np.zeros(n_doc)
    for pool in meta:
        for doc, count in zip(pool["documents"], pool["document_anchor_counts"], strict=True):
            doc_sizes[doc_indices[doc]] += count
    denom = weights @ doc_sizes
    reconstruction = []
    for label in conditions:
        matrix = np.stack([reconstruction_doc[label][doc] for doc in range(n_doc)])
        deltas = (weights @ matrix) / denom[:, None]
        low, high = np.quantile(deltas, [0.025, 0.975], axis=0)
        for k, lo, hi in zip(targets, low, high, strict=True):
            reconstruction.append(
                {
                    "mask": label,
                    "target": k,
                    "delta": float(np.mean(fvu_rows[label, k])),
                    "ci95": [float(lo), float(hi)],
                }
            )
    finite_or_none = np.vectorize(scalar, otypes=[object])
    return {
        "gates": gate_rows,
        "conditions": conditions,
        "stages": STAGES,
        "anchors": anchor_count,
        "documents": n_doc,
        "distribution": distribution(global_coh),
        "within": {m: distribution(v) for m, v in zip(MODELS, within, strict=True)},
        "stableSupport": distribution(global_coh[active_count >= low_support]),
        "unobserved": int((~active_support).sum()),
        "belowFloor": int((active_support & ~np.isfinite(global_coh)).sum()),
        "lowSupport": int(((active_count > 0) & (active_count < low_support)).sum()),
        "bootstrap": {
            "readouts": ["mean", "median", "le2"],
            "globalThenModels": finite_or_none(ci).tolist(),
        },
        "firingStrata": stratify(global_coh, active_count, active_support),
        "contributionStrata": stratify(global_coh, contribution, np.isfinite(contribution)),
        "dominant": [
            {
                "mask": label,
                "count": sum(r["dominant"] == label for r in gate_rows),
                "sensitivityMass": scalar(np.nansum(primary[i])),
                "observedActiveFeaturesAcrossPools": int(observed_across_pools[i]),
            }
            for i, label in enumerate(conditions)
        ],
        "reconstruction": reconstruction,
        "interpretability": interpretability(interpretability_rows, gate_rows, site),
        "interventionSummary": [
            {
                "mask": label,
                "pools": [
                    {k: v for k, v in data.items() if k != "fvu"} for data in rate_rows[label]
                ],
            }
            for label in conditions
        ],
        "diagnostics": diagnostic_rows,
        "contexts": dict(context_index),
    }, {
        "all_anchor_stage_abs_signed": stats[:, :, :2] / anchor_count,
        "clean_active_stage_abs_signed": sensitivity_from_sums(stats[:, :, 2:], active_count),
        "normalization_split_sums": extra["normalization_split"],
        "relative_code_all_anchors": extra["relative"] / anchor_count,
        "relative_code_clean_active": sensitivity_from_sums(extra["relative_active"], active_count),
        "clean_firing_counts": active_count,
        "masked_firing_rate": pooled_firing,
        "activated": extra["new_fires"],
        "deactivated": extra["lost_fires"],
    }


def run_report(run, config, output, evidence=None):
    manifest, run_sha = open_manifest(run)
    cfg = yaml.safe_load(config.read_text())
    if manifest["config_sha256"] != sha(config):
        raise ValueError("summary config differs from measured config")
    meta = [json.loads(path.read_text()) for path in sorted(run.glob("pool-*.json"))]
    if len(meta) != cfg["pools"][manifest["lane"]]:
        raise ValueError("incomplete cohort")
    rows = []
    if evidence:
        references = json.loads(evidence.read_text())
        if references["checkpoint_sha256"] != manifest["checkpoint_sha256"]:
            raise ValueError("incompatible interpretability evidence checkpoint")
        rows = references["rows"]
        keys = {(r["site"], r["gate"], r["metric"], r["evidence_status"]) for r in rows}
        if len(keys) != len(rows):
            raise ValueError("ambiguous interpretation evidence for one gate")
    output.mkdir(parents=True, exist_ok=False)
    summary = {
        "schemaVersion": 1,
        "lane": manifest["lane"],
        "measured": True,
        "runSeal": run_sha,
        "poolCount": len(meta),
        "canaryQualified": manifest.get("qualified") if manifest["lane"] == "canary" else None,
        "banks": {},
    }
    files = []
    for site in BANKS:
        bank, stage_arrays = summarize_bank(run, meta, manifest, site, cfg, rows)
        contexts = bank.pop("contexts")
        write_json(output / f"{site}-contexts.json", contexts)
        # The frozen raw arrays use NaN for unresolved observations rather than substituting zero.
        np.savez_compressed(output / f"{site}-stage-summary.npz", **stage_arrays)
        write_json(output / f"{site}.json", bank)
        summary["banks"][site] = {
            k: bank[k]
            for k in (
                "anchors",
                "documents",
                "distribution",
                "within",
                "stableSupport",
                "bootstrap",
                "unobserved",
                "belowFloor",
                "lowSupport",
                "interpretability",
            )
        }
        summary["banks"][site]["interpretabilityStatus"] = (
            "reported when compatible rows are present; judge status is attached to each association"
            if evidence
            else "no checkpoint-compatible score ledger supplied"
        )
        files.extend((f"{site}-contexts.json", f"{site}-stage-summary.npz", f"{site}.json"))
    write_json(output / "summary.json", summary)
    seal(
        output,
        {
            "measurement_sha256": run_sha,
            "config_sha256": sha(config),
            "evidence_sha256": sha(evidence) if evidence else None,
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        },
        [*files, "summary.json"],
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "config", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--evidence", type=Path)
    args = parser.parse_args()
    print(json.dumps(run_report(args.run, args.config, args.output, args.evidence)))


if __name__ == "__main__":
    main()
