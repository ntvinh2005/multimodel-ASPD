"""Export the numerical canary tables without text or per-document records."""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
from pathlib import Path
from shutil import copyfile

from aspd.multimodel.discovery.open_ended_cache import open_manifest, seal, sha, write_json

PUBLIC_BANK_KEYS = (
    "conditions",
    "distribution",
    "within",
    "stableSupport",
    "bootstrap",
    "firingStrata",
    "contributionStrata",
    "dominant",
    "interpretability",
)


def write_csv(path, fields, records):
    if path.suffix == ".gz":
        with path.open("xb") as raw:
            with gzip.GzipFile(fileobj=raw, filename="", mode="wb", mtime=0) as packed:
                with io.TextIOWrapper(packed, encoding="utf-8", newline="") as out:
                    writer = csv.writer(out, lineterminator="\n")
                    writer.writerow(fields)
                    writer.writerows(records)
    else:
        with path.open("x", encoding="utf-8", newline="") as out:
            writer = csv.writer(out, lineterminator="\n")
            writer.writerow(fields)
            writer.writerows(records)


def load(path):
    return json.loads(path.read_text())


def run_export(run, review, pilot_pools, accounting, source_lock, documentation, output):
    raw, raw_seal = open_manifest(run)
    summary, review_seal = open_manifest(review)
    cohort, pilot_seal = open_manifest(pilot_pools)
    if (
        raw["lane"] != "canary"
        or summary["measurement_sha256"] != raw_seal
        or cohort["checkpointSha256"] != raw["checkpoint_sha256"]
        or cohort["configSha256"] != raw["config_sha256"]
    ):
        raise ValueError("Canary, report and prepared cohort provenance differ")
    files = []
    output.mkdir(parents=True, exist_ok=False)
    copyfile(review / "summary.json", output / "summary.json")
    copyfile(accounting, output / "slurm-accounting.psv")
    copyfile(source_lock, output / "canary-source.sha256")
    copyfile(documentation, output / "README.md")
    files.extend(("summary.json", "slurm-accounting.psv", "canary-source.sha256", "README.md"))

    diagnostics, effects, targets = [], [], []
    for path in sorted(run.glob("pool-*.json")):
        pool = load(path)
        pool_index = int(path.stem.split("-")[-1])
        archive_id = raw["pool_indices"][pool_index]
        for site in ("pre", "mid"):
            bank = pool["banks"][site]
            for entry in bank["encoder_precision"]:
                diagnostics.append(
                    (
                        archive_id,
                        site,
                        *(
                            entry[name]
                            for name in (
                                "model",
                                "layer",
                                "anchors",
                                "clean_normalized_abs_gap_p99",
                                "mask_effect_abs_gap_p99",
                                "sign_agreement_all",
                                "fraction_effect_gt_10x_precision_gap",
                            )
                        ),
                    )
                )
            for entry in bank["arms"]:
                if "effective_dictionary_size" in entry:
                    entry["observed_active_features_in_pool"] = entry.pop(
                        "effective_dictionary_size"
                    )
                arm = (archive_id, site, entry["protocol"], entry["model"], entry["layer"])
                effects.append(
                    (
                        *arm,
                        *(
                            entry.get(key)
                            for key in (
                                "jaccard",
                                "anchor_jaccard",
                                "code_correlation",
                                "pool_threshold_clean",
                                "pool_threshold_masked",
                                "active_clean",
                                "active_masked",
                                "retained",
                                "activated",
                                "deactivated",
                                "retained_strictly_above_clean_threshold",
                                "clean_active_tied_at_clean_threshold",
                                "observed_active_features_in_pool",
                                "anchors",
                            )
                        ),
                    )
                )
                for target, fvu in entry.get("fvu", {}).items():
                    clean = bank["baseline_fvu"][target]
                    targets.append((*arm, target, clean, fvu, fvu - clean))
    arm_fields = ("pool", "bank", "protocol", "masked_model", "masked_layer")
    tables = {
        "precision.csv": (
            (
                "pool",
                "bank",
                "masked_model",
                "masked_layer",
                "clean_active_gate_entries",
                "clean_normalized_abs_gap_p99",
                "mask_effect_abs_gap_p99",
                "sign_agreement",
                "fraction_effect_gt_10x_precision_gap",
            ),
            diagnostics,
        ),
        "interventions.csv": (
            (
                *arm_fields,
                "jaccard",
                "anchor_jaccard",
                "code_correlation",
                "pool_threshold_clean",
                "pool_threshold_masked",
                "active_clean",
                "active_masked",
                "retained",
                "activated",
                "deactivated",
                "retained_strictly_above_clean_threshold",
                "clean_active_tied_at_clean_threshold",
                "observed_active_features_in_pool",
                "anchors",
            ),
            effects,
        ),
        "reconstruction_by_pool.csv.gz": (
            (*arm_fields, "target", "clean_fvu", "masked_fvu", "delta_fvu"),
            targets,
        ),
    }
    for filename, (columns, records) in tables.items():
        write_csv(output / filename, columns, records)
        files.append(filename)
    aggregate = []
    for site in ("pre", "mid"):
        bank = load(review / f"{site}.json")
        filename = f"{site}_gate_metrics.csv.gz"
        mask_columns = tuple(f"sensitivity_{m}_L{layer:02d}" for m, layer in bank["conditions"])
        fields = (
            "gate",
            "fires",
            "documents",
            "frequency",
            "global_coherence",
            "gemma_coherence",
            "smol_coherence",
            "granite_coherence",
            "max_absolute_sensitivity",
            "dominant_model",
            "dominant_layer",
            "clean_repeat_resolution_floor",
            "contribution",
            "above_clean_floor",
            "low_support",
            *mask_columns,
        )
        records = (
            (
                row["id"],
                row["fires"],
                row["documents"],
                row["frequency"],
                row["global"],
                *row["within"],
                row["absolute"],
                *(row["dominant"] or (None, None)),
                row["noiseFloor"],
                row["contribution"],
                row["resolved"],
                row["lowSupport"],
                *row["sensitivity"],
            )
            for row in bank["gates"]
        )
        write_csv(output / filename, fields, records)
        distribution = f"{site}_bank_summary.json"
        write_json(output / distribution, {key: bank[key] for key in PUBLIC_BANK_KEYS})
        files.extend((filename, distribution))
        aggregate.extend(
            (site, *row["mask"], row["target"], row["delta"], *row["ci95"])
            for row in bank["reconstruction"]
        )
    write_csv(
        output / "reconstruction_summary.csv",
        (
            "bank",
            "masked_model",
            "masked_layer",
            "target",
            "delta_fvu",
            "document_bootstrap_ci95_low",
            "document_bootstrap_ci95_high",
        ),
        aggregate,
    )
    files.append("reconstruction_summary.csv")
    seal(
        output,
        {
            "lane": "canary",
            "qualified": raw["qualified"],
            "runSeal": raw_seal,
            "reviewSeal": review_seal,
            "pilotPoolSeal": pilot_seal,
            "checkpointSha256": raw["checkpoint_sha256"],
            "configSha256": raw["config_sha256"],
            "canarySourcePoolsSha256": raw["source_pools_sha256"],
            "calibrationPoolIndices": raw["calibration_pool_indices"],
            "pilotPoolIndices": [
                cohort["firstPool"],
                cohort["firstPool"] + cohort["discoveryPools"] - 1,
            ],
            "poolIndices": raw["pool_indices"],
            "pilotAnchors": cohort["discoveryPools"] * raw["provenance"]["pool_anchors"],
            "pilotStatus": "prepared_not_run_failed_canary_precision",
            "peakCudaReservedBytes": raw["peak_cuda_reserved_bytes"],
            "slurmJobId": raw["slurm_job_id"],
            "archivedInterpretabilityEvidenceSha256": summary["evidence_sha256"],
            "sourceLockSha256": sha(source_lock),
        },
        files,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "run",
        "review",
        "pilot-pools",
        "accounting",
        "source-lock",
        "documentation",
        "output",
    ):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    run_export(
        args.run,
        args.review,
        args.pilot_pools,
        args.accounting,
        args.source_lock,
        args.documentation,
        args.output,
    )


if __name__ == "__main__":
    main()
