"""Prepare a new run directory from a verified Base–Finance recovery and append-only corpus."""

import argparse
import json
import os
import shutil
from contextlib import closing
from pathlib import Path

from aspd.multimodel.llama_four.data import Corpus
from aspd.multimodel.llama_four.identity import execution_source
from aspd.multimodel.llama_four.recovery import Recovery
from aspd.multimodel.llama_four.run import (
    calibration_identity,
    provenance,
    validate_restored_state,
    verify_calibration,
)
from aspd.multimodel.llama_four.settings import PAIR, Settings, atomic_json, digest, fingerprint


def identity(config, path, corpus):
    return {
        "config_fingerprint": fingerprint(
            {"settings": config.resolved(), "model_manifest": digest(config.source_manifest)}
        ),
        "config_file_sha256": digest(path),
        "dataset_manifest_sha256": corpus.identity,
    }


def check_budget_change(prior, new):
    allowed = {"sparse_updates", "milestones", "retained_snapshots"}
    old, extended = prior.resolved(), new.resolved()
    if (
        prior.source_manifest != new.source_manifest
        or any(old[k] != extended[k] for k in old.keys() - allowed)
        or set(old) != set(extended)
        or prior.sparse_updates != 1221
        or new.sparse_updates != 12208
        or new.milestones != (3052, 6104, 12208)
        or new.retained_snapshots != (12208,)
    ):
        raise ValueError("Continuation can only extend the verified pair budget and schedule")


def require_prefix(old_store, new_store, old):
    for key in (
        "schema",
        "model_order",
        "sequence_length",
        "source_manifest_sha256",
        "exclusions_sha256",
        "exclusion_policy",
        "split_policy",
        "synthetic",
    ):
        if old_store.manifest.get(key) != new_store.manifest.get(key):
            raise ValueError(f"Corpus changes {key}")
    new_store.store.execute("ATTACH DATABASE ? AS frozen", (old.resolve().as_uri() + "?mode=ro",))
    try:
        missing = new_store.store.execute("""
            SELECT frozen.docs.uid FROM frozen.docs
            LEFT JOIN main.docs AS added ON added.uid=frozen.docs.uid
            WHERE added.uid IS NULL
               OR added.parent != frozen.docs.parent OR added.ordinal != frozen.docs.ordinal
               OR added.split != frozen.docs.split OR added.domain != frozen.docs.domain
               OR added.count != frozen.docs.count OR added.payload != frozen.docs.payload
            LIMIT 1
        """).fetchone()
        if missing:
            raise ValueError("Expanded corpus changes an immutable prefix row")
        return new_store.store.execute("SELECT count(*) FROM frozen.docs").fetchone()[0]
    finally:
        new_store.store.execute("DETACH DATABASE frozen")


def relink_checkpoint(source, destination, new_identity):
    """Keep DCP payloads byte-identical. Bind separate enclosing metadata to the new run."""
    manifest = json.loads((source / "manifest.json").read_text())
    dst = destination / source.name
    shutil.copytree(
        source,
        dst,
        copy_function=os.link,
        ignore=shutil.ignore_patterns("manifest.json", "COMPLETE", "sidecar.json"),
    )
    for rank, original in manifest["rank_sidecar_sha256"].items():
        old = source / rank / "sidecar.json"
        if digest(old) != original:
            raise ValueError("Original rank sidecar has changed")
        state = json.loads(old.read_text())
        path = dst / rank / "sidecar.json"
        atomic_json(path, {**state, **new_identity})
        manifest["rank_sidecar_sha256"][rank] = digest(path)
    payloads = [p for p in dst.rglob("*") if p.is_file()]
    manifest.update(new_identity)
    manifest.update(
        bytes_before_manifest=sum(p.stat().st_size for p in payloads),
        file_count_before_manifest=len(payloads),
    )
    atomic_json(dst / "manifest.json", manifest)
    atomic_json(dst / "COMPLETE", {"manifest_sha256": digest(dst / "manifest.json")})
    return dst


def prepare(args):
    old, new = Settings.read(args.previous_config), Settings.read(args.config)
    old.require(PAIR)
    new.require(PAIR)
    check_budget_change(old, new)
    archived = args.original.resolve()
    old_root = archived / "run"
    root = args.output.resolve()
    staging = root.with_name("." + root.name + ".continuation")
    if staging.exists() or root.exists():
        raise FileExistsError("Use a new continuation path")
    old_run = json.loads((old_root / "run.json").read_text())
    terminal = json.loads((archived / "terminal-receipt.json").read_text())
    with (
        closing(Corpus(archived / "aligned.sqlite", old)) as old_corpus,
        closing(Corpus(args.corpus, new)) as new_corpus,
    ):
        old_identity = identity(old, args.previous_config, old_corpus)
        new_identity = identity(new, args.config, new_corpus)
        if old_run["identity"] != old_identity or old_run["settings"] != json.loads(
            json.dumps(old.resolved())
        ):
            raise ValueError("Previous run configuration or corpus does not match its receipt")
        new_corpus.capacity("train", (new.warmup_updates + new.sparse_updates) * new.batch)
        for split, pools in (
            ("calibration", new.calibration_pools),
            ("validation", new.validation_pools),
        ):
            new_corpus.capacity(split, pools * new.pool)
        rows = require_prefix(old_corpus, new_corpus, archived / "aligned.sqlite")
        a = Recovery(old_root, old_identity, stage="A", model_order=old.model_order)
        b = Recovery(old_root, old_identity, stage="B", model_order=old.model_order)
        (dense,) = a.manager.complete_checkpoints()
        (sparse,) = b.manager.complete_checkpoints()
        a_record, a_states = a.inspect(dense)
        b_record, b_states = b.inspect(sparse)
        if (
            terminal["status"] != "VERIFIED"
            or terminal["sparse_updates"] != old.sparse_updates
            or any(terminal["recovery"].get(k) != v for k, v in b_record.items())
            or a_record["stage_update"] != old.warmup_updates
        ):
            raise ValueError("Source checkpoint is not the verified completed 10M predecessor")
        validate_restored_state(a_states[0]["runtime_state"], "A", old, old_run["run_id"])
        predecessor = b_states[0]["runtime_state"]
        for sidecar in b_states:
            state = sidecar["runtime_state"]
            validate_restored_state(state, "B", old, old_run["run_id"])
            if (
                state["cursor"] != predecessor["cursor"]
                or state["calibration"] != predecessor["calibration"]
            ):
                raise ValueError("Owners disagree about the continuation state")
        cal = verify_calibration(old_root, old_identity, dense, old, predecessor["calibration"])
        cursor = predecessor["cursor"]
        old_next = old_corpus.reader("train", cursor).pool(new.pool)[1]
        new_next = new_corpus.reader("train", cursor).pool(new.pool)[1]
        if old_next != new_next:
            raise ValueError("Expanded corpus changes the next ordered anchor pool")

    staging.mkdir(mode=0o700)
    for name in ("attempts",):
        shutil.copytree(old_root / name, staging / name)
    for name in ("metrics-0.jsonl", "metrics-1.jsonl", "effective-weights.json"):
        shutil.copyfile(old_root / name, staging / name)
    dense_copy = relink_checkpoint(dense, staging / "stage-a", new_identity)
    sparse_copy = relink_checkpoint(sparse, staging / "stage-b", new_identity)
    for stage, checkpoint in (("A", dense_copy), ("B", sparse_copy)):
        Recovery(staging, new_identity, stage=stage, model_order=new.model_order).manager._validate(
            checkpoint, expected_world_size=len(new.model_order), **new_identity
        )
    atomic_json(
        staging / "calibration.json",
        {
            "contract": calibration_identity(new_identity, dense_copy, new),
            "calibration": cal,
            "sha256": fingerprint(cal),
        },
    )
    contract = {
        "previous_run_path": str(old_root),
        "old_config": old_identity,
        "new_config": new_identity,
        "old_source_tree": old_run["execution_sha256"],
        "new_source_tree": execution_source(),
        "source_stage_a": a_record,
        "source_stage_b": b_record,
        "verified_prefix_documents": rows,
        "source_cursor": cursor,
        "next_pool_sha256": new_next,
        "relinked_stage_a_manifest_sha256": digest(dense_copy / "manifest.json"),
        "relinked_stage_b_manifest_sha256": digest(sparse_copy / "manifest.json"),
    }
    atomic_json(staging / "continuation.json", contract)
    atomic_json(
        staging / "run.json",
        {
            **old_run,
            "identity": new_identity,
            "settings": new.resolved(),
            "provenance": provenance(),
            "execution_sha256": contract["new_source_tree"],
            "continuation_sha256": digest(staging / "continuation.json"),
        },
    )
    staging.rename(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "previous-config", "config", "corpus", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
