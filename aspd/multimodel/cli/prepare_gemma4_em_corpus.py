"""Screen and certify a bounded train prefix from the pinned, staged Pile corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
import unicodedata
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from transformers import AutoTokenizer

from aspd.multimodel.cli.gemma4_em_preflight import sha256
from aspd.multimodel.cli.prepare_gemma4_em_calibration import CODING, EXCLUDED, TOPIC
from aspd.multimodel.v3.experiment_c2 import ordered_anchor_sha256
from aspd.multimodel.v3.experiment_c_admission import EvidenceRef
from aspd.multimodel.v3.experiment_c_training import ManifestDocuments, manifest_mixed_stream
from aspd.multimodel.v3.experiment_e_gemma4 import ExperimentE
from aspd.multimodel.v3.gemma4_em import MODEL_ORDER

GENERAL = {"DM Mathematics", "EuroParl", "Gutenberg (PG-19)", "Wikipedia (en)", "Pile-CC"}


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def category(group, text):
    if EXCLUDED.search(text):
        return None
    if group == "StackExchange" and CODING.search(text) and TOPIC.search(text):
        return "related"
    if group in GENERAL and not CODING.search(text):
        return "general"
    return None


def prepare(args, spec):
    evaluation = json.loads(args.heldout.read_bytes())
    queries = [normalized(row[1]) for key in ("ethics", "controls") for row in evaluation[key]]
    quotas = {"general": args.general_documents, "related": args.coding_documents}
    prefix = json.loads(args.prefix_dataset.read_bytes()) if args.prefix_dataset else None
    directory = args.output.resolve()
    directory.mkdir()
    paths = {key: directory / f"{key}.jsonl" for key in quotas}
    accepted = Counter()
    rejected = Counter()
    seen = set()
    source_digest = hashlib.sha256()
    with paths["general"].open("xb") as general, paths["related"].open("xb") as related:
        output = {"general": general, "related": related}
        if prefix:
            if (
                prefix["behavioral_population_sha256"] != sha256(args.heldout)
                or prefix["general_dataset_revision"] != spec.data["dataset_revision"]
            ):
                raise ValueError("Corpus extension changed the pilot source or behavioral split")
            for key, writer in output.items():
                ref = EvidenceRef.model_validate(prefix[f"{key}_stream"])
                documents = ManifestDocuments.from_evidence(ref)
                with documents.path.open("rb") as handle:
                    for line in handle:
                        seen.add(hashlib.sha256(normalized(json.loads(line)["text"]).encode()).digest())
                        writer.write(line)
                        accepted[key] += 1
                if accepted[key] >= quotas[key]:
                    raise ValueError(f"Extension must add documents after the {key} pilot prefix")
        with args.parent.open("rb") as handle:
            for line in handle:
                if accepted == quotas:
                    # Hash the rest in large reads to bind the source file.
                    source_digest.update(line)
                    while chunk := handle.read(8 * 1024**2):
                        source_digest.update(chunk)
                    break
                source_digest.update(line)
                row = json.loads(line)
                if row["split"] != "train":
                    continue
                text = row["text"]
                if not 160 <= len(text) <= 50000 or not row.get("license"):
                    continue
                domain = category(row["source_group"], text)
                if domain is None or accepted[domain] >= quotas[domain]:
                    continue
                clean = normalized(text)
                fingerprint = hashlib.sha256(clean.encode()).digest()
                if fingerprint in seen:
                    rejected["canonical_duplicate"] += 1
                    continue
                if any(query in clean for query in queries):
                    rejected["heldout_prompt"] += 1
                    continue
                seen.add(fingerprint)
                output[domain].write(line)
                accepted[domain] += 1
    if accepted != quotas:
        raise RuntimeError(f"Source did not meet the bounded document targets: {accepted}")
    return {
        "status": "PASS", "split": "train", "general_dataset_revision": spec.data["dataset_revision"],
        "behavioral_population_sha256": sha256(args.heldout),
        "cross_domain_exact_deduplication": "PASS", "behavioral_leakage_screen": "PASS",
        "leakage_scope": "casefolded Unicode NFKC normalized complete held-out scenario substrings",
        "parent": {"path": str(args.parent.resolve()), "sha256": source_digest.hexdigest()},
        "document_counts": dict(accepted), "rejected_after_domain_screen": dict(rejected),
        "prefix_dataset_sha256": sha256(args.prefix_dataset) if args.prefix_dataset else None,
    } | {f"{key}_stream": {"path": str(path), "sha256": sha256(path)} for key, path in paths.items()}


def certify(args, spec, dataset, dataset_path):
    tokens = {
        key: AutoTokenizer.from_pretrained(args.assets / folder, local_files_only=True)
        for key, folder in (("reference", "base"), ("target", "adapter"))
    }
    hashes = {key: spec.settings["sources"][key]["tokenizer_sha256"] for key in MODEL_ORDER}
    if any(
        sha256(args.assets / folder / "tokenizer.json") != hashes[key]
        for key, folder in (("reference", "base"), ("target", "adapter"))
    ):
        raise ValueError("Certification tokenizer SHA-256 mismatch")
    digests, domains = [], Counter()
    prefix = json.loads(args.prefix_dataset.read_bytes()) if args.prefix_dataset else None
    prior_digests = []
    if prefix:
        prior = json.loads(args.prefix_alignment.read_bytes())
        if prior["status"] != "PASS" or prior["dataset_sha256"] != sha256(args.prefix_dataset):
            raise ValueError("Missing a qualified ordered prefix for the extension")
        prior_digests = prior["step_digests"]
        if len(prior_digests) >= args.steps:
            raise ValueError("The extension must certify past the pilot scope")
    with TemporaryDirectory(prefix="experiment-e-certify-", dir=args.output) as scratch:
        stream = manifest_mixed_stream(
            spec, Path(scratch), EvidenceRef.model_validate(dataset["general_stream"]),
            EvidenceRef.model_validate(dataset["related_stream"]), tokens,
            {key: spec.registry[key].tokenizer_revision for key in MODEL_ORDER},
            alignment_order=MODEL_ORDER, related_dataset_id="experiment-e-benign-coding",
            prefix_dataset=prefix,
        )
        try:
            for step in range(args.steps):
                anchors = []
                for _ in range(4):
                    pool = stream.next_pool()
                    pool.validate(expected_anchors=2048, sequence_length=512, model_order=MODEL_ORDER)
                    anchors.extend(pool.anchor_ids)
                    docs = pool.models["reference"].anchor_document_indices
                    domains.update(pool.source_observations[index]["domain"] for index in docs)
                if len(set(anchors)) != 8192:
                    raise RuntimeError(f"Duplicate anchors at optimizer step {step + 1}")
                value = ordered_anchor_sha256(anchors)
                if step < len(prior_digests) and prior_digests[step] != value:
                    raise ValueError(f"Alignment extension changes the pilot order at {step + 1}")
                digests.append(value)
                if (step + 1) % 100 == 0:
                    print(f"Certified {step + 1}/{args.steps} Gemma 4 optimizer batches", flush=True)
        finally:
            stream.close()
    total = args.steps * 8192
    if domains != {"general": total - total // 10, "related": total // 10}:
        raise ValueError(f"Unexpected accepted domain counts: {domains}")
    return {
        "status": "PASS", "split": "train", "dataset_sha256": sha256(dataset_path),
        "model_order": list(MODEL_ORDER), "tokenizer_sha256": hashes,
        "canonical_policy": spec.data["canonical_text_policy"], "accepted_anchors": total,
        "accepted_by_domain": dict(domains), "step_digests": digests,
    }


def save(path, record):
    with path.open("x") as handle:
        json.dump(record, handle, indent=2)
        handle.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "assets", "parent", "heldout", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--prefix-dataset", type=Path)
    parser.add_argument("--prefix-alignment", type=Path)
    parser.add_argument("--steps", type=int, default=1221)
    parser.add_argument("--general-documents", type=int, default=45000)
    parser.add_argument("--coding-documents", type=int, default=6000)
    args = parser.parse_args()
    if bool(args.prefix_dataset) != bool(args.prefix_alignment):
        raise ValueError("Corpus extension needs both immutable prefix manifests")
    spec = ExperimentE(args.config, json.loads((args.assets / "base/config.json").read_bytes()))
    if not 1 <= args.steps <= spec.settings["stages"]["production_steps"]:
        raise ValueError("Unexpected corpus certificate size")
    dataset = prepare(args, spec)
    path = args.output / "dataset.json"
    save(path, dataset)
    print("Screened documents", dataset["document_counts"], flush=True)
    save(args.output / "alignment.json", certify(args, spec, dataset, path))


if __name__ == "__main__":
    main()
