"""Screen Experiment D documents and certify the exact mixed anchor order."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq

from aspd.multimodel.cli.experiment_c_capacity import batches, features
from aspd.multimodel.cli.experiment_d_pmc import CASE, LICENSES
from aspd.multimodel.cli.experiment_d_qualify import benchmark_items, benchmark_paths
from aspd.multimodel.v3.alignment import align_canonical_text
from aspd.multimodel.v3.data import HashSplitPolicy, SourceDocument, write_json_immutable
from aspd.multimodel.v3.experiment_c import sha256
from aspd.multimodel.v3.experiment_c2 import ordered_anchor_sha256
from aspd.multimodel.v3.experiment_c_admission import EvidenceRef
from aspd.multimodel.v3.experiment_c_training import manifest_mixed_stream
from aspd.multimodel.v3.experiment_d import MODELS, ORDER, STORAGE_CEILING, ExperimentD
from aspd.multimodel.v3.experiment_d_models import load_tokenizer
from aspd.multimodel.v3.production_stream import load_pinned_pile_dataset

PILOT_STEPS = 1221
FULL_STEPS = 61036
GENERAL_RECEIPT = "33d2b04b7040258145dede433e8050574ef867c457fcb106f185a10f252dff72"
EXCLUDED_GENERAL_SOURCES = {
    "pubmed central", "pubmed abstracts", "mimic", "enron emails", "nih exporter",
}
SCREEN_PROTOCOLS = {
    "pooled-fivegram": "Three shared normalized word fivegrams pooled across benchmark items, or matching PMID",
    "contiguous-v2": "One contiguous 12-word match or a complete shorter field, or matching PMID",
}
PASSAGE_WORDS = 12
MEDICAL_WINDOW_CHARS = 1536


def normalized_words(text):
    return re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold())


def ngrams(words, width):
    return zip(*(words[offset:] for offset in range(width)), strict=False)


def benchmark_passages(name, path):
    if name == "medqa":
        for row in read_rows(path):
            yield row["question"], ()
        return
    columns = ["question", "context"] if name == "pubmedqa" else ["question"]
    for batch in pq.ParquetFile(path).iter_batches(columns=columns):
        for row in batch.to_pylist():
            yield row["question"], (row.get("context") or {}).get("contexts", ())


class ContiguousLeakageScreen:
    """Check for copied spans without pooling unrelated fragments across questions."""

    def __init__(self, passages):
        spans = {}
        for text in passages:
            if not text:
                continue
            words = normalized_words(text)
            width = min(PASSAGE_WORDS, len(words))
            if width:
                spans.setdefault(width, set()).update(ngrams(words, width))
        self.spans = tuple(sorted(spans.items(), reverse=True))

    def matches(self, text):
        words = normalized_words(text)
        return any(gram in spans for width, spans in self.spans for gram in ngrams(words, width))


def receipt(path):
    return {"path": str(path.resolve()), "sha256": sha256(path)}


def read_rows(path):
    with path.open() as handle:
        yield from map(json.loads, handle)


def fingerprint(text):
    return hashlib.sha256(text.encode()).hexdigest()


def tokenizer_pair(sources):
    return {key: load_tokenizer(Path(sources["directories"][key])) for key in ORDER}


def init_worker(sources, paths, max_length, leakage_screen, medical_window_chars):
    global TOKENS, EVAL_FINGERPRINTS, PUBMED_IDS, MAX_LENGTH, CONTIGUOUS_SCREEN, WINDOW_CHARS
    TOKENS = tokenizer_pair(sources)
    EVAL_FINGERPRINTS, PUBMED_IDS = set(), set()
    MAX_LENGTH = max_length
    WINDOW_CHARS = medical_window_chars
    CONTIGUOUS_SCREEN = None
    for name, path in paths.items():
        for item in benchmark_items(name, path):
            if leakage_screen == "pooled-fivegram":
                EVAL_FINGERPRINTS.update(features(item.question))
                for paragraph in item.context:
                    EVAL_FINGERPRINTS.update(features(paragraph))
            if item.pmid:
                PUBMED_IDS.add(item.pmid)
    if leakage_screen == "contiguous-v2":
        CONTIGUOUS_SCREEN = ContiguousLeakageScreen(
            field for name, path in paths.items() for q, context in benchmark_passages(name, path)
            for field in (q, *context)
        )


def screen_document(row):
    text = row["text"]
    if not text or CASE.search(text):
        return "privacy_or_empty_exclusion"
    if row.get("pmid") in PUBMED_IDS:
        return "benchmark_pmid_match"
    overlap = (CONTIGUOUS_SCREEN.matches(text) if CONTIGUOUS_SCREEN is not None
               else len(features(text) & EVAL_FINGERPRINTS) >= 3)
    if overlap:
        return "benchmark_overlap"
    return None


def check_window(row):
    text = row["text"]
    group = row["source_group"]
    content = fingerprint(text)
    result = align_canonical_text(
        text, document_id=content, source_group=group, tokenizers=TOKENS, model_order=ORDER,
        max_length=MAX_LENGTH,
    )
    if not result.anchors:
        return None
    prefix_keys = Counter(anchor.canonical_prefix_sha256 for anchor in result.anchors)
    if prefix_keys and max(prefix_keys.values()) > 1:
        raise RuntimeError("Alignment returned duplicate canonical boundaries")
    last = result.anchors[-1].character_boundary
    candidate_boundaries = len(set().union(*(t.boundary_to_token for t in result.tokenized.values())))
    return content, fingerprint(text[:last]), len(result.anchors), candidate_boundaries


def medical_windows(row, width):
    if not width or not row.get("pmcid"):
        yield row
        return
    text = row["text"]
    parent = fingerprint(text)
    start = 0
    while start < len(text):
        end = min(start + width, len(text))
        if end < len(text):
            whitespace = text.rfind(" ", start + width // 2, end)
            if whitespace >= 0:
                end = whitespace
        segment = text[start:end].strip()
        if segment:
            native_start = text.index(segment, start, end)
            yield row | {
                "id": f"{row['id']}:{native_start}", "parent_document_sha256": parent,
                "original_character_bounds": [native_start, native_start + len(segment)],
                "text": segment,
            }
        start = end


def check_document(row):
    exclusion = screen_document(row)
    if exclusion is not None:
        return exclusion, []
    windows = [(window, result) for window in medical_windows(row, WINDOW_CHARS)
               if (result := check_window(window)) is not None]
    return ("accepted" if windows else "zero_anchors"), windows


def candidates(domain, paths, counters):
    for path in paths:
        for row in read_rows(path):
            if domain == "general" and row["source_group"].casefold() in EXCLUDED_GENERAL_SOURCES:
                counters["medical_or_private_source_in_general"] += 1
                continue
            if domain == "medical" and (row["license"] not in LICENSES or row["source_group"] != "PMC OA"):
                raise ValueError("Unqualified medical source")
            yield row


def pinned_pile_addition(spec, counters):
    dataset = spec.data["dataset_id"]
    revision = spec.data["dataset_revision"]
    for index, row in enumerate(load_pinned_pile_dataset(dataset, revision)):
        counters["pinned_pile_rows_read"] += 1
        group = (row.get("meta") or {}).get("pile_set_name")
        if not isinstance(group, str) or not group.strip() or group.strip().casefold() in EXCLUDED_GENERAL_SOURCES:
            counters["medical_private_or_unknown_source_in_pile_extension"] += 1
            continue
        uri = f"hf://datasets/{dataset}@{revision}/train/{index}"
        yield {"id": uri, "source_uri": uri, "source_group": group.strip(), "text": row["text"]}


def enough_documents(domain, totals, required, parents, *, medical_windows_enabled):
    heldout_minimum = 8192 if domain == "general" else 1024
    heldout = ("validation", "test")
    return (totals[domain, "train"] >= required[domain]
            and all(totals[domain, split] >= heldout_minimum for split in heldout)
            and (domain == "general" or not medical_windows_enabled
                 or all(len(parents[domain, split]) >= 4 for split in heldout)))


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
    parent_documents = defaultdict(set)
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
        if (prior.get("leakage_screen", "pooled-fivegram") != args.leakage_screen
                or prior.get("medical_window_chars", 0) != args.medical_window_chars):
            raise PermissionError("Continuation must preserve the leakage screen and medical windows")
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
                if domain == "medical":
                    parent_documents[dims].add(row.get("parent_document_sha256", row["content_sha256"]))
    with ProcessPoolExecutor(
        max_workers=args.workers, initializer=init_worker,
        initargs=(sources, benchmark_paths(args.benchmarks), 512,
                  args.leakage_screen, args.medical_window_chars),
    ) as pool:
        for domain in ("medical", "general"):
            rows = candidates(domain, paths[domain], count[domain])
            if domain == "general" and args.extend_general_from_pile:
                rows = chain(rows, pinned_pile_addition(spec, count[domain]))
            other = output["medical" if domain == "general" else "general"]
            other_bytes = other.stat().st_size if other.exists() else 0
            with output[domain].open("a" if args.base_manifest else "x") as sink:
                for batch in batches(rows, 64):
                    for original, (status, windows) in zip(
                        batch, pool.map(check_document, batch, chunksize=8), strict=True,
                    ):
                        if not windows:
                            count[domain][status] += 1
                            continue
                        pmcid = original.get("pmcid")
                        if pmcid in seen_pmc:
                            count[domain]["duplicate_pmc_article"] += 1
                            continue
                        if pmcid:
                            seen_pmc.add(pmcid)
                        for row, (content, prefix, anchors, possible) in windows:
                            if content in seen_text or prefix in accepted_prefix:
                                count[domain]["duplicate_document_or_prefix"] += 1
                                continue
                            seen_text.add(content)
                            accepted_prefix.add(prefix)
                            parent = row.get("parent_document_sha256", content)
                            split = split_policy.split(
                                SourceDocument(parent, row["source_group"], row["text"], row["id"])
                            )
                            dims = domain, split
                            totals[dims] += anchors
                            docs[dims] += 1
                            boundaries[dims] += possible
                            if domain == "medical":
                                parent_documents[dims].add(parent)
                            sink.write(json.dumps(row | {
                                "split": split, "content_sha256": content, "aligned_prefix_sha256": prefix,
                                "accepted_anchors": anchors, "candidate_boundaries": possible,
                            }, ensure_ascii=False) + "\n")
                    if args.max_output_bytes is not None and sink.tell() + other_bytes > args.max_output_bytes:
                        raise PermissionError("Experiment D corpus exceeded its measured output budget")
                    if enough_documents(
                        domain, totals, required, parent_documents,
                        medical_windows_enabled=bool(args.medical_window_chars),
                    ):
                        break
    status = "PASS" if all(
        enough_documents(domain, totals, required, parent_documents,
                         medical_windows_enabled=bool(args.medical_window_chars))
        for domain in paths
    ) else "INSUFFICIENT_CORPUS"
    return {
        "status": status, "general_dataset_id": spec.data["dataset_id"],
        "general_dataset_revision": spec.data["dataset_revision"], "planned_steps": args.steps,
        **{f"{k}_stream": receipt(output[k]) for k in output},
        "capacity": {k: {split: {"accepted_anchors": totals[k, split],
                                "windows": docs[k, split],
                                "documents": len(parent_documents[k, split]) if k == "medical" else docs[k, split],
                                "candidate_boundaries": boundaries[k, split]}
                         for split in ("train", "validation", "test")} for k in paths},
        "anchor_counts": {k: totals[k, "train"] for k in paths}, "required_anchors": required,
        "excluded": {k: dict(v) for k, v in count.items()}, "input_provenance": refs,
        "global_deduplication": True, "benchmark_leakage_checked": True,
        "deduplication_scope": "Exact document and exact accepted prefix; one version per PMCID",
        "leakage_screen": args.leakage_screen,
        "leakage_scope": SCREEN_PROTOCOLS[args.leakage_screen],
        "medical_window_chars": args.medical_window_chars,
        "split_scope": "source article or general document",
        "base_manifest": receipt(args.base_manifest) if args.base_manifest else None,
        "source_manifest": receipt(args.sources),
        **({"pinned_pile_extension": {
            "dataset_id": spec.data["dataset_id"], "revision": spec.data["dataset_revision"],
            "split": "train", "rows_read": count["general"]["pinned_pile_rows_read"],
        }} if args.extend_general_from_pile else {}),
    }


def certify(spec, sources, dataset, steps, *, base_manifest=None, replay=None, scratch_parent=None):
    tokenizers = tokenizer_pair(sources)
    prefix = None
    if base_manifest is not None:
        prefix = json.loads(base_manifest.read_bytes())
        prefix = prefix | {"related_stream": prefix["medical_stream"]}
    digests = []
    domains = Counter()
    with TemporaryDirectory(prefix="aspd-d-alignment-", dir=scratch_parent) as scratch:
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
    parser.add_argument("--leakage-screen", choices=SCREEN_PROTOCOLS, default="pooled-fivegram")
    parser.add_argument("--medical-window-chars", type=int, choices=(0, MEDICAL_WINDOW_CHARS), default=0)
    parser.add_argument("--steps", type=int, choices=[PILOT_STEPS, FULL_STEPS], default=PILOT_STEPS)
    parser.add_argument("--base-manifest", type=Path)
    parser.add_argument("--base-alignment", type=Path)
    parser.add_argument("--extend-general-from-pile", action="store_true")
    parser.add_argument("--max-output-bytes", type=int)
    args = parser.parse_args()
    if bool(args.base_manifest) != bool(args.base_alignment):
        parser.error("Append-only continuation needs both the original corpus and anchor certificates")
    spec = ExperimentD(args.config)
    prior = json.loads(args.base_alignment.read_bytes()) if args.base_alignment else None
    if prior and (prior["status"] != "PASS" or prior["dataset_sha256"] != sha256(args.base_manifest)):
        raise ValueError("Base alignment does not bind the exact original corpus")
    if args.extend_general_from_pile and args.steps != FULL_STEPS:
        parser.error("Pinned Pile additions are reserved for the 500M extension")
    if args.steps == FULL_STEPS:
        import subprocess

        if not prior or len(prior["step_digests"]) != PILOT_STEPS or not args.max_output_bytes:
            parser.error("500M corpus preparation requires the 10M certificate and an output budget")
        roots = tuple(Path(value).resolve(strict=True) for value in spec.runtime["project_storage_roots"])
        if not args.output.resolve().is_relative_to(roots[0]):
            parser.error("500M corpus output must be under the measured Blue project root")
        used = int(subprocess.check_output(["du", "-x", "-s", "-c", "-B1", *roots], text=True)
                   .splitlines()[-1].split()[0])
        # Budget the SQLite alignment data on the same filesystem as the output.
        reserve = args.max_output_bytes + 24 * 1024**3
        if (args.max_output_bytes < 1 or used + reserve > STORAGE_CEILING
                or shutil.disk_usage(roots[0]).free < reserve):
            raise PermissionError("Insufficient measured project storage for the 500M corpus")
    args.output.mkdir(parents=True)
    dataset_path = args.output / "dataset.json"
    sources = json.loads(args.sources.read_bytes())
    dataset = collect(args, spec, sources, args.output / "general.jsonl", args.output / "medical.jsonl")
    write_json_immutable(dataset_path, dataset)
    if dataset["status"] != "PASS":
        raise SystemExit("Insufficient qualified corpus capacity. See dataset.json for measured counts.")
    digests = certify(spec, sources, dataset, args.steps, base_manifest=args.base_manifest,
                      replay=prior["step_digests"] if prior else None,
                      scratch_parent=args.output if args.steps == FULL_STEPS else None)
    write_json_immutable(args.output / "alignment.json", {
        "status": "PASS", "dataset_sha256": sha256(dataset_path), "step_digests": digests,
        "accepted_anchors": args.steps * 8192, "pilot_accepted_anchors": PILOT_STEPS * 8192,
        "native_tokenizer_revisions": {key: MODELS[key][1] for key in ORDER},
        "canonical_policy": spec.data["canonical_text_policy"],
    })


if __name__ == "__main__":
    main()
