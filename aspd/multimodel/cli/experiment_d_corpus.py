"""Screen Experiment D documents and certify the exact mixed anchor order."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from aspd.multimodel.cli.experiment_c_capacity import batches, features
from aspd.multimodel.cli.experiment_d_pmc import CASE, LICENSES
from aspd.multimodel.cli.experiment_d_qualify import benchmark_items, benchmark_paths
from aspd.multimodel.v3.alignment import align_canonical_text
from aspd.multimodel.v3.data import HashSplitPolicy, SourceDocument, write_json_immutable
from aspd.multimodel.v3.experiment_c import sha256
from aspd.multimodel.v3.experiment_c2 import ordered_anchor_sha256
from aspd.multimodel.v3.experiment_c_admission import EvidenceRef
from aspd.multimodel.v3.experiment_c_training import manifest_mixed_stream
from aspd.multimodel.v3.experiment_d import MODELS, ORDER, ExperimentD
from aspd.multimodel.v3.experiment_d_models import load_tokenizer

PILOT_STEPS = 1221
FULL_STEPS = 61036
GENERAL_RECEIPT = "33d2b04b7040258145dede433e8050574ef867c457fcb106f185a10f252dff72"
EXCLUDED_GENERAL_SOURCES = {
    "pubmed central", "pubmed abstracts", "mimic", "enron emails", "nih exporter",
}


def receipt(path):
    return {"path": str(path.resolve()), "sha256": sha256(path)}


def read_rows(path):
    with path.open() as handle:
        yield from map(json.loads, handle)


def fingerprint(text):
    return hashlib.sha256(text.encode()).hexdigest()


def tokenizer_pair(sources):
    return {key: load_tokenizer(Path(sources["directories"][key])) for key in ORDER}


def init_worker(sources, paths, max_length):
    global TOKENS, EVAL_FINGERPRINTS, PUBMED_IDS, MAX_LENGTH
    TOKENS = tokenizer_pair(sources)
    EVAL_FINGERPRINTS, PUBMED_IDS = set(), set()
    MAX_LENGTH = max_length
    for name, path in paths.items():
        for item in benchmark_items(name, path):
            EVAL_FINGERPRINTS.update(features(item.question))
            for paragraph in item.context:
                EVAL_FINGERPRINTS.update(features(paragraph))
            if item.pmid:
                PUBMED_IDS.add(item.pmid)


def check_document(row):
    text = row["text"]
    group = row["source_group"]
    if not text or CASE.search(text):
        return "privacy_or_empty_exclusion", None
    if row.get("pmid") in PUBMED_IDS or len(features(text) & EVAL_FINGERPRINTS) >= 3:
        return "benchmark_overlap", None
    content = fingerprint(text)
    result = align_canonical_text(
        text, document_id=content, source_group=group, tokenizers=TOKENS, model_order=ORDER,
        max_length=MAX_LENGTH,
    )
    if not result.anchors:
        return "zero_anchors", None
    prefix_keys = Counter(anchor.canonical_prefix_sha256 for anchor in result.anchors)
    if prefix_keys and max(prefix_keys.values()) > 1:
        raise RuntimeError("Alignment returned duplicate canonical boundaries")
    last = result.anchors[-1].character_boundary
    candidate_boundaries = len(set().union(*(t.boundary_to_token for t in result.tokenized.values())))
    return "accepted", (content, fingerprint(text[:last]), len(result.anchors), candidate_boundaries)


def candidates(domain, paths, counters):
    for path in paths:
        for row in read_rows(path):
            if domain == "general" and row["source_group"].casefold() in EXCLUDED_GENERAL_SOURCES:
                counters["medical_or_private_source_in_general"] += 1
                continue
            if domain == "medical" and (row["license"] not in LICENSES or row["source_group"] != "PMC OA"):
                raise ValueError("Unqualified medical source")
            yield row


def collect(args, spec, sources, general, medical):
    split_policy = HashSplitPolicy(
        spec.data["split_modulus"], frozenset(spec.data["validation_buckets"]),
        frozenset(spec.data["test_buckets"]), spec.data["split_seed"],
    )
    target = args.steps * 8192
    required = {"medical": target // 10, "general": target - target // 10}
    paths = {"general": [args.general], "medical": args.medical}
    output = {"general": general, "medical": medical}
    seen_text, seen_pmc, accepted_prefix = set(), set(), set()
    totals, docs, boundaries = Counter(), Counter(), Counter()
    count = {domain: Counter() for domain in paths}
    refs = {domain: [receipt(p) for p in names] for domain, names in paths.items()}
    if refs["general"][0]["sha256"] != GENERAL_RECEIPT:
        raise ValueError("Archived pinned Pile input digest changed")
    for ref in refs["medical"]:
        receipt_path = Path(ref["path"]).with_suffix(".receipt.json")
        if json.loads(receipt_path.read_bytes())["output_sha256"] != ref["sha256"]:
            raise ValueError("PMC source receipt failed")
        ref["acquisition_receipt"] = receipt(receipt_path)
    if args.base_manifest:
        prior = json.loads(args.base_manifest.read_bytes())
        for domain in paths:
            previous = EvidenceRef.model_validate(prior[f"{domain}_stream"])
            if sha256(previous.path) != previous.sha256:
                raise ValueError("Base corpus digest changed")
            shutil.copyfile(previous.path, output[domain])
            for row in read_rows(previous.path):
                seen_text.add(row["content_sha256"])
                accepted_prefix.add(row["aligned_prefix_sha256"])
                if row.get("pmcid"):
                    seen_pmc.add(row["pmcid"])
                dims = domain, row["split"]
                docs[dims] += 1
                totals[dims] += row["accepted_anchors"]
                boundaries[dims] += row["candidate_boundaries"]
    with ProcessPoolExecutor(max_workers=args.workers,
                             initializer=init_worker, initargs=(sources, benchmark_paths(args.benchmarks), 512)) as pool:
        for domain in ("medical", "general"):
            with output[domain].open("a" if args.base_manifest else "x") as sink:
                for batch in batches(candidates(domain, paths[domain], count[domain]), 64):
                    for row, (status, result) in zip(batch, pool.map(check_document, batch, chunksize=8), strict=True):
                        if result is None:
                            count[domain][status] += 1
                            continue
                        content, prefix, anchors, possible = result
                        if (content in seen_text or prefix in accepted_prefix
                                or row.get("pmcid") in seen_pmc):
                            count[domain]["duplicate_document_or_prefix"] += 1
                            continue
                        seen_text.add(content)
                        accepted_prefix.add(prefix)
                        if row.get("pmcid"):
                            seen_pmc.add(row["pmcid"])
                        split = split_policy.split(SourceDocument(content, row["source_group"], row["text"], row["id"]))
                        dims = domain, split
                        totals[dims] += anchors
                        docs[dims] += 1
                        boundaries[dims] += possible
                        sink.write(json.dumps(row | {"split": split, "content_sha256": content,
                                                    "aligned_prefix_sha256": prefix, "accepted_anchors": anchors,
                                                    "candidate_boundaries": possible}, ensure_ascii=False) + "\n")
                    # A complete validation population is required for four mixed pools.
                    if (totals[domain, "train"] >= required[domain]
                            and totals[domain, "validation"] >= (8192 if domain == "general" else 1024)
                            and totals[domain, "test"] >= (8192 if domain == "general" else 1024)):
                        break
    status = "PASS" if all(
        totals[domain, "train"] >= required[domain]
        and min(totals[domain, "validation"], totals[domain, "test"])
        >= (8192 if domain == "general" else 1024) for domain in paths
    ) else "INSUFFICIENT_CORPUS"
    return {
        "status": status, "general_dataset_id": spec.data["dataset_id"],
        "general_dataset_revision": spec.data["dataset_revision"], "planned_steps": args.steps,
        **{f"{k}_stream": receipt(output[k]) for k in output},
        "capacity": {k: {split: {"accepted_anchors": totals[k, split], "documents": docs[k, split],
                                "candidate_boundaries": boundaries[k, split]}
                         for split in ("train", "validation", "test")} for k in paths},
        "anchor_counts": {k: totals[k, "train"] for k in paths}, "required_anchors": required,
        "excluded": {k: dict(v) for k, v in count.items()}, "input_provenance": refs,
        "global_deduplication": True, "benchmark_leakage_checked": True,
        "deduplication_scope": "Exact document and exact accepted prefix; one version per PMCID",
        "leakage_scope": "Three shared normalized word fivegrams or matching PubMedQA PMID; all benchmark candidates",
        "base_manifest": receipt(args.base_manifest) if args.base_manifest else None,
        "source_manifest": receipt(args.sources),
    }


def certify(spec, sources, dataset, steps, *, base_manifest=None, replay=None):
    tokenizers = tokenizer_pair(sources)
    prefix = None
    if base_manifest is not None:
        prefix = json.loads(base_manifest.read_bytes())
        prefix = prefix | {"related_stream": prefix["medical_stream"]}
    digests = []
    domains = Counter()
    with TemporaryDirectory(prefix="aspd-d-alignment-") as scratch:
        stream = manifest_mixed_stream(
            spec, Path(scratch), EvidenceRef.model_validate(dataset["general_stream"]),
            EvidenceRef.model_validate(dataset["medical_stream"]), tokenizers,
            {key: MODELS[key][1] for key in ORDER}, alignment_order=ORDER,
            related_dataset_id="experiment-d-medical", prefix_dataset=prefix,
        )
        try:
            for step in range(steps):
                anchors = []
                for _ in range(4):
                    pool = stream.next_pool()
                    anchors.extend(pool.anchor_ids)
                    receivers = pool.models[ORDER[0]].anchor_document_indices
                    domains.update(pool.source_observations[index]["domain"] for index in receivers)
                if len(set(anchors)) != 8192:
                    raise RuntimeError("Repeated anchor within an optimizer batch")
                ordered = ordered_anchor_sha256(anchors)
                if replay and step < len(replay) and ordered != replay[step]:
                    raise RuntimeError(f"Pilot prefix diverged at step {step + 1}")
                digests.append(ordered)
        finally:
            stream.close()
    expected = steps * 8192
    if domains != {"general": expected - expected // 10, "related": expected // 10}:
        raise RuntimeError(f"Incorrect cumulative accepted domain counts: {domains}")
    return digests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("config", "sources", "general", "benchmarks", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--medical", type=Path, action="append", required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--steps", type=int, choices=[PILOT_STEPS, FULL_STEPS], default=PILOT_STEPS)
    parser.add_argument("--base-manifest", type=Path)
    parser.add_argument("--base-alignment", type=Path)
    args = parser.parse_args()
    if bool(args.base_manifest) != bool(args.base_alignment):
        parser.error("Append-only continuation needs both the original corpus and anchor certificates")
    args.output.mkdir(parents=True)
    dataset_path = args.output / "dataset.json"
    spec = ExperimentD(args.config)
    sources = json.loads(args.sources.read_bytes())
    dataset = collect(args, spec, sources, args.output / "general.jsonl", args.output / "medical.jsonl")
    write_json_immutable(dataset_path, dataset)
    if dataset["status"] != "PASS":
        raise SystemExit("Insufficient qualified corpus capacity. See dataset.json for measured counts.")
    prior = json.loads(args.base_alignment.read_bytes()) if args.base_alignment else None
    if prior and prior["dataset_sha256"] != sha256(args.base_manifest):
        raise ValueError("Base alignment does not bind the exact original corpus")
    digests = certify(spec, sources, dataset, args.steps, base_manifest=args.base_manifest,
                      replay=prior["step_digests"] if prior else None)
    write_json_immutable(args.output / "alignment.json", {
        "status": "PASS", "dataset_sha256": sha256(dataset_path), "step_digests": digests,
        "accepted_anchors": args.steps * 8192, "pilot_accepted_anchors": PILOT_STEPS * 8192,
        "native_tokenizer_revisions": {key: MODELS[key][1] for key in ORDER},
        "canonical_policy": spec.data["canonical_text_policy"],
    })


if __name__ == "__main__":
    main()
