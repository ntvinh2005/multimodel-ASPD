"""Materialize Experiment C's pinned natural background pools on CPU."""

from __future__ import annotations

import argparse
import gzip
import json
import os
import tempfile
import time
from pathlib import Path

from aspd.multimodel.cli.audit_interval_archive import sealed, verified
from aspd.multimodel.cli.measure_interval_extension import finish, prepared_inputs
from aspd.multimodel.cli.prepare_aspd_v3_negation import load_tokenizer_contract
from aspd.multimodel.posthoc.artifacts import sha256_file
from aspd.multimodel.posthoc.v31_backend import load_frozen_config
from aspd.multimodel.v3.data import HashSplitPolicy
from aspd.multimodel.v3.diagnostic_stream import DiagnosticAlignedAnchorStream
from aspd.multimodel.v3.production_stream import (
    AlignedAnchorPool,
    load_pinned_pile_dataset,
)


def cache_name(index):
    return f"natural-pool-{index:04d}.json.gz"


def read_cached(cache, manifest, index):
    path = verified(cache, manifest, cache_name(index))
    with gzip.open(path, "rt") as handle:
        return AlignedAnchorPool.from_payload(json.load(handle))


def validated_cache(args, config, pools):
    manifest = sealed(args.background_cache, "COMPLETE")
    expected = (
        config["dataset"]["background_first_pool"],
        len(pools["discovery"]),
        len(pools["heldout"]),
    )
    if (
        manifest["stage"] != "background-pools"
        or manifest["configSha256"] != sha256_file(args.config)
        or manifest["preparationSha256"] != sha256_file(args.prepared / "manifest.json")
        or (manifest["firstPool"], manifest["discoveryPools"], manifest["heldoutPools"]) != expected
    ):
        raise ValueError("Cached background pools do not match the Experiment C manifest")
    return manifest


def run(args):
    args.split = "discovery"
    config, ref, _, pools, _ = prepared_inputs(args)
    registry, tokenizers = load_tokenizer_contract(ref)
    frozen = load_frozen_config(
        ref["training_config"],
        ref["checkpoint"],
        skip_training_launch_evidence=ref["skip_training_launch_evidence"],
    )
    data = frozen.data
    model_order = tuple(frozen.architecture.model_order)
    skip = config["dataset"]["background_first_pool"]
    discovery, heldout = len(pools["discovery"]), len(pools["heldout"])
    args.output.mkdir()
    names = []
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="experiment-c-background-", dir="/tmp") as scratch:
        stream = DiagnosticAlignedAnchorStream(
            dataset=load_pinned_pile_dataset(data.dataset_id, data.dataset_revision),
            dataset_id=data.dataset_id,
            dataset_revision=data.dataset_revision,
            tokenizers={key: tokenizers[key] for key in model_order},
            tokenizer_revisions={key: registry[key].tokenizer_revision for key in model_order},
            split_policy=HashSplitPolicy(
                modulus=data.split_modulus,
                validation_buckets=frozenset(data.validation_buckets),
                test_buckets=frozenset(data.test_buckets),
                seed=data.split_seed,
            ),
            dedup_path=Path(scratch) / "dedup.sqlite",
            selected_split="validation",
            sequence_length=data.sequence_length,
            model_order=model_order,
        )
        try:
            for index in range(skip + discovery + heldout):
                pool = stream.next_pool(pool_anchors=frozen.architecture.pool_tokens)
                if index % 32 == 0 or index == skip:
                    print(
                        f"validation pool {index}, documents read {stream.documents_read}",
                        flush=True,
                    )
                if index >= skip:
                    pool.validate(
                        expected_anchors=frozen.architecture.pool_tokens,
                        sequence_length=data.sequence_length,
                        model_order=model_order,
                    )
                    name = cache_name(index)
                    payload = json.dumps(
                        pool.to_payload(), allow_nan=False, separators=(",", ":")
                    ).encode()
                    (args.output / name).write_bytes(gzip.compress(payload, mtime=0))
                    names.append(name)
            provenance = stream.provenance
        finally:
            stream.close()
    finish(
        args,
        "background-pools",
        names,
        started,
        {
            "firstPool": skip,
            "discoveryPools": discovery,
            "heldoutPools": heldout,
            "streamProvenance": provenance,
            "builderSha256": sha256_file(Path(__file__)),
            "slurmJobId": os.environ.get("SLURM_JOB_ID"),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("config", "prepared", "output"):
        parser.add_argument(f"--{flag}", required=True, type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
