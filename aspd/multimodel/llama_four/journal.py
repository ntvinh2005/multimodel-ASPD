"""Append-only four-owner event journal and immutable checkpoint attempt links."""

import json
import os
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from uuid import uuid4

from .settings import atomic_json, fingerprint


def provenance():
    def git(*args):
        try:
            return subprocess.check_output(
                ["git", *args], text=True, stderr=subprocess.DEVNULL
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    dependencies = {}
    for package in (
        "torch",
        "transformers",
        "peft",
        "safetensors",
        "tokenizers",
        "huggingface-hub",
        "pydantic",
    ):
        try:
            dependencies[package] = version(package)
        except PackageNotFoundError:
            dependencies[package] = None
    status = git("status", "--porcelain")
    return {
        "git_revision": git("rev-parse", "HEAD"),
        "git_dirty": None if status is None else bool(status),
        "python_version": sys.version.split()[0],
        "dependencies": dependencies,
    }


def create_attempt(root, run_id, command, checkpoint):
    directory = root / "attempts"
    directory.mkdir(exist_ok=True)
    sequence = (
        max((int(path.stem.split("-", 1)[0]) for path in directory.glob("*.json")), default=0) + 1
    )
    attempt = {
        "schema": 1,
        "run_id": run_id,
        "attempt_id": uuid4().hex,
        "sequence": sequence,
        "command": command,
        "resumed_from": checkpoint,
        "provenance": provenance(),
    }
    atomic_json(directory / f"{sequence:09d}-{attempt['attempt_id']}.json", attempt)
    return attempt


def scan_records(stream, path):
    """Yield complete records and return the location of an interrupted final write."""
    while raw := stream.readline():
        offset = stream.tell() - len(raw)
        if not raw.endswith(b"\n"):
            return offset, raw
        try:
            value = json.loads(raw)
        except (ValueError, UnicodeError) as exc:
            raise ValueError(f"Corrupt complete record at byte {offset} in {path}") from exc
        if not isinstance(value, dict):
            raise ValueError(f"Expected a JSON object at byte {offset} in {path}")
        yield value
    return None


def recover_tail(root, rank):
    path = root / f"metrics-{rank}.jsonl"
    if not path.exists():
        return
    with path.open("r+b") as stream:
        records = scan_records(stream, path)
        while True:
            try:
                next(records)
            except StopIteration as done:
                tail = done.value
                break
        if tail is None:
            return
        offset, raw = tail
        try:
            value = json.loads(raw)
        except (ValueError, UnicodeError):
            value = None
        if isinstance(value, dict) and "event" in value:
            stream.write(b"\n")
        else:
            # Archive exactly the discarded bytes. Complete invalid lines above are fatal.
            damaged = root / "interrupted-metrics"
            damaged.mkdir(exist_ok=True)
            archive = damaged / f"rank-{rank}-{offset}-{fingerprint(raw.hex())}.partial"
            if not archive.exists():
                with archive.open("xb") as output:
                    output.write(raw)
                    output.flush()
                    os.fsync(output.fileno())
            stream.truncate(offset)
        stream.flush()
        os.fsync(stream.fileno())


class EventJournal:
    def __init__(self, root, rank, attempt):
        self.path = root / f"metrics-{rank}.jsonl"
        self.identity = {key: attempt[key] for key in ("run_id", "attempt_id")}

    def emit(self, record, *, sync=False):
        payload = json.dumps({**record, **self.identity}, allow_nan=False, sort_keys=True)
        with self.path.open("ab") as stream:
            stream.write(payload.encode("utf-8") + b"\n")
            if sync:
                stream.flush()
                os.fsync(stream.fileno())
