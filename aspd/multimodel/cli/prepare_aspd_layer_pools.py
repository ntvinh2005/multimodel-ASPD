"""Rehydrate the first 32 previously used Natural Validation importance pools on CPU."""

from __future__ import annotations

import argparse
import gzip
import io
import json
from pathlib import Path

from aspd.multimodel.cli.prepare_aspd_v3_negation import read_contract
from aspd.multimodel.discovery.layer_coherence import MODELS
from aspd.multimodel.discovery.natural_validation import FirstPileShard, sealed
from aspd.multimodel.discovery.open_ended_cache import seal, sha, write_json
from aspd.multimodel.posthoc.v31_backend import load_frozen_config
from aspd.multimodel.v3.data import HashSplitPolicy
from aspd.multimodel.v3.diagnostic_stream import DiagnosticAlignedAnchorStream
from aspd.multimodel.v3.models import load_v3_tokenizer
from aspd.multimodel.v3.registry import build_model_registry_2b


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "pile-prefix", "importance", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--segment", type=int, default=8)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    spec, ref = read_contract(args.config)
    checkpoint = ref["checkpoint_manifest_sha256"]
    old = sealed(args.importance, "manifest.json")
    previous = old["backend"]
    requested = spec["pools"]["pilot"]
    if (
        old["stage"] != "importance"
        or previous["split"] != "validation"
        or previous["checkpoint_step"] != spec["checkpoint_step"]
        or previous["config_file_sha256"] != ref["config_file_sha256"]
        or previous["dataset_manifest_sha256"] != ref["dataset_manifest_sha256"]
        or old["pools"] < requested
        or previous["pool_anchors"] != 2048
        or tuple(old["model_order"]) != MODELS
    ):
        raise ValueError("importance archive does not define the original validation pool prefix")
    config = load_frozen_config(
        ref["training_config"],
        ref["checkpoint"],
        skip_training_launch_evidence=ref["skip_training_launch_evidence"],
    )
    registry = build_model_registry_2b(config)
    data = config.data
    tokens = {m: load_v3_tokenizer(registry[m], local_files_only=True) for m in MODELS}
    if args.segment < 1:
        raise ValueError("segment size must be positive")
    state_path = args.output / "stream-state.json"
    key = {
        "checkpoint": checkpoint,
        "configuration": sha(args.config),
        "corpus_prefix": sha(args.pile_prefix),
        "importance": sha(args.importance / "manifest.json"),
    }
    if args.resume:
        if (args.output / "COMPLETE").exists():
            raise ValueError("refusing to resume a sealed pool preparation")
        saved = json.loads(state_path.read_text())
        if saved["provenance"] != key:
            raise ValueError("saved pool preparation belongs to other sources")
        files = saved["artifacts"]
        if any(sha(args.output / name) != digest for name, digest in files.items()):
            raise ValueError("saved pool bytes changed")
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        files = {}
    stream = DiagnosticAlignedAnchorStream(
        dataset=FirstPileShard(args.pile_prefix),
        dataset_id=data.dataset_id,
        dataset_revision=data.dataset_revision,
        tokenizers=tokens,
        tokenizer_revisions={m: registry[m].tokenizer_revision for m in MODELS},
        split_policy=HashSplitPolicy(
            modulus=data.split_modulus,
            validation_buckets=frozenset(data.validation_buckets),
            test_buckets=frozenset(data.test_buckets),
            seed=data.split_seed,
        ),
        dedup_path=args.output / "dedup.sqlite",
        selected_split="validation",
        sequence_length=data.sequence_length,
        model_order=MODELS,
    )
    try:
        if args.resume:
            stream.load_state_dict(saved["stream"])
        for i in range(len(files), min(requested, len(files) + args.segment)):
            pool = stream.next_pool(pool_anchors=2048)
            name = f"natural-pool-{i:04d}.json.gz"
            with (args.output / name).open("xb") as raw:
                with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as packed:
                    with io.TextIOWrapper(packed) as out:
                        json.dump(pool.to_payload(), out, separators=(",", ":"))
            files[name] = sha(args.output / name)
            next_state = state_path.with_suffix(".next")
            write_json(
                next_state, {"provenance": key, "artifacts": files, "stream": stream.state_dict()}
            )
            next_state.replace(state_path)
            print(f"prepared natural validation pool {i + 1}/{requested}", flush=True)
    finally:
        stream.close()
    if len(files) != requested:
        return
    seal(
        args.output,
        {
            "checkpointSha256": checkpoint,
            "configSha256": sha(args.config),
            "firstPool": 0,
            "discoveryPools": requested,
            "heldoutPools": 0,
            "importanceManifestSha256": sha(args.importance / "manifest.json"),
            "streamProvenance": stream.provenance,
            "pileFile": "train/00.jsonl.zst",
            "pilePrefixBytes": args.pile_prefix.stat().st_size,
            "pilePrefixSha256": sha(args.pile_prefix),
            "sourceUrl": (
                f"https://huggingface.co/datasets/{data.dataset_id}/resolve/{data.dataset_revision}/train/00.jsonl.zst"
            ),
        },
        files,
    )


if __name__ == "__main__":
    main()
