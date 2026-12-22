"""Check the complete schema-3 100M anchor capacity without loading model weights."""

import argparse
from collections import Counter
from pathlib import Path

from .data import SPLITS, Corpus, mixture_cycle
from .settings import DOMAINS, Settings, atomic_json, digest


def required_counts(config, total):
    cycle = tuple(mixture_cycle(config.shares))
    whole, tail = divmod(total, len(cycle))
    counts, remainder = Counter(cycle), Counter(cycle[:tail])
    return {domain: counts[domain] * whole + remainder[domain] for domain in DOMAINS}


def qualify(config, database):
    store = Corpus(database, config)
    try:
        totals = dict(
            zip(
                SPLITS,
                (
                    (config.warmup_updates + config.sparse_updates) * config.batch,
                    config.calibration_pools * config.pool,
                    config.validation_pools * config.pool,
                ),
                strict=True,
            )
        )
        requirements = {split: required_counts(config, count) for split, count in totals.items()}
        counts = store.manifest["counts"]
        deficits = {
            split: {
                domain: max(0, required - counts[split][domain])
                for domain, required in by_domain.items()
            }
            for split, by_domain in requirements.items()
        }
        parent_overlap = store.store.execute(
            "SELECT COUNT(*) FROM (SELECT parent FROM docs GROUP BY parent HAVING COUNT(DISTINCT split)>1)"
        ).fetchone()[0]
        capacity_pass = not any(any(v.values()) for v in deficits.values()) and not parent_overlap
        return {
            "status": "CAPACITY_PASS" if capacity_pass else "CAPACITY_BLOCKED",
            "manifest_sha256": store.identity,
            "database_bytes": Path(database).stat().st_size,
            "schema": store.manifest["schema"],
            "exclusions_sha256": store.manifest["exclusions_sha256"],
            "excluded_parent_policy": store.manifest.get("excluded_parent_policy"),
            "verification_scope": "schema_and_anchor_capacity",
            "required": requirements,
            "available": counts,
            "deficits": deficits,
            "cross_split_parent_count": parent_overlap,
            "qualification_by_domain": store.manifest.get("qualification_by_domain"),
        }
    finally:
        store.close()


def seal_exclusions(spec):
    """Combine separately pinned exclusion files, preserving their review provenance."""
    required = {"turner", "behavior", "localization", "final_confirmation", "benchmark"}
    if set(spec) != required:
        raise ValueError(
            "Each reserved evaluation category requires a checksummed exclusion source"
        )
    import json

    result = set()
    for label, row in spec.items():
        if digest(row["path"]) != row["sha256"]:
            raise ValueError(f"Exclusion source differs: {label}")
        items = json.loads(Path(row["path"]).read_text())
        if not isinstance(items, list) or not items:
            raise ValueError(f"Provide a nonempty exclusion archive for {label}")
        for item in items:
            if isinstance(item, str):
                texts = [item]
            elif isinstance(item, dict):
                text_fields = ("prompt", "response", "preferred", "foil", "serialized_chat")
                texts = [item[key] for key in text_fields if key in item]
                messages = item.get("messages", [])
                if messages:
                    texts.extend(message["content"] for message in messages)
            else:
                raise ValueError(f"Invalid protected evaluation row in {label}")
            if not texts or any(not isinstance(text, str) or not text.strip() for text in texts):
                raise ValueError(f"Invalid protected text content in {label}")
            result.update(texts)
    return sorted(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("qualify")
    for name in ("config", "corpus", "output"):
        check.add_argument("--" + name, required=True)
    seal = sub.add_parser("seal-exclusions")
    seal.add_argument("--spec", required=True)
    seal.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.command == "seal-exclusions":
        import json

        atomic_json(args.output, seal_exclusions(json.loads(Path(args.spec).read_text())))
        return
    result = qualify(Settings.read(args.config), args.corpus)
    atomic_json(args.output, result)
    if result["status"] != "CAPACITY_PASS":
        raise SystemExit("Corpus does not meet the requested four-owner capacity")


if __name__ == "__main__":
    main()
