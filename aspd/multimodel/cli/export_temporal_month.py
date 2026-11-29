"""Publish compact, provenance-checked Experiment B month-pilot evidence."""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
from collections import defaultdict
from pathlib import Path

from aspd.multimodel.cli.evaluate_temporal_format import jsonl, seal, sealed
from aspd.multimodel.cli.summarize_temporal_month import MODELS, independent_summary
from aspd.multimodel.posthoc.artifacts import write_json


def paired_native_receivers(rows):
    groups = defaultdict(dict)
    for r in rows:
        if (
            r["suffix"] == -1
            and r["destination"] == "query"
            and r["arm"]
            in ("cross_format_changed_month", "cross_format_same_month", "donor_norm_control")
        ):
            key = r["format"], r["layer"], r["head"], r["example"]
            groups[key][r["arm"]] = r
    scored = defaultdict(list)
    for (fmt, layer, head, _), proposal in groups.items():
        changed = proposal.get("cross_format_changed_month")
        if changed is None:
            continue
        for control in ("cross_format_same_month", "donor_norm_control"):
            if control not in proposal:
                continue
            for field in ("attention_write", "mlp_write_before", "layer_write"):
                left = changed["readouts"][field]["signed_projection_on_same_format_month_change"]
                right = proposal[control]["readouts"][field][
                    "signed_projection_on_same_format_month_change"
                ]
                if left is not None and right is not None:
                    scored[fmt, layer, head, field, control].append(
                        (changed["group"], left - right)
                    )
    return [
        {
            **dict(zip(("format", "layer", "head", "readout", "control"), key, strict=True)),
            **independent_summary(values),
        }
        for key, values in sorted(scored.items())
    ]


def copy_gzip(source, destination):
    with source.open("rb") as src, destination.open("wb") as out:
        with gzip.GzipFile(fileobj=out, mode="wb", filename="", mtime=0) as stream:
            shutil.copyfileobj(src, stream)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("run-prefix", "aggregate", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    args = parser.parse_args()
    aggregate, digest = sealed(args.aggregate)
    args.output.mkdir(exist_ok=False)
    for path in aggregate["artifacts"]:
        if path.endswith(".csv"):
            # Publish a canonical LF representation so Git preserves the sealed bytes.
            (args.output / path).write_text((args.aggregate / path).read_text(), newline="\n")
        else:
            shutil.copyfile(args.aggregate / path, args.output / path)
    extra = {}
    comparisons = []
    for model in MODELS:
        for mode, record in (
            ("distractors", "distractors.jsonl"),
            ("receiver-confirmation", "receivers.jsonl"),
        ):
            root = Path(f"{args.run_prefix}-{mode}-{model}")
            meta, sha = sealed(root)
            extra[root.name] = {
                "seal": sha,
                "bytes": sum(f.stat().st_size for f in root.iterdir() if f.is_file()),
                **{k: meta[k] for k in ("elapsed_seconds", "peak_rss_kib", "peak_gpu_bytes")},
            }
            if meta["model"] != model or meta["split"] != "heldout":
                raise ValueError("additional evidence was measured on a different cohort")
            copy_gzip(root / record, args.output / f"{model}-{mode}.jsonl.gz")
            if mode == "distractors":
                shutil.copyfile(root / "summary.json", args.output / f"{model}-{mode}.json")
            else:
                comparisons.extend(
                    {"model": model, **e} for e in paired_native_receivers(jsonl(root / record))
                )
    write_json(args.output / "paired-internal-receiver.json", comparisons)
    root = Path(f"{args.run_prefix}-aspd-path")
    meta, sha = sealed(root)
    extra[root.name] = {
        "seal": sha,
        "bytes": sum(f.stat().st_size for f in root.iterdir() if f.is_file()),
        **{k: meta[k] for k in ("elapsed_seconds", "peak_rss_kib", "peak_gpu_bytes")},
    }
    copy_gzip(root / "paths.jsonl", args.output / "isolated-aspd-paths.jsonl.gz")
    archive_summary = json.loads((root / "summary.json").read_text())
    write_json(args.output / "isolated-aspd-path-summary.json", archive_summary)
    write_json(args.output / "supplemental-provenance.json", extra)
    seal(
        args.output,
        {"status": "measured-release", "aggregateSha256": digest},
        sorted(f.name for f in args.output.iterdir()),
    )


if __name__ == "__main__":
    main()
