"""Immutable cache manifests for open-ended discovery."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def sha(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path: Path, value) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        handle.write("\n")


def seal(root: Path, metadata, files):
    manifest = root / "manifest.json"
    write_json(manifest, {**metadata, "artifacts": {name: sha(root / name) for name in files}})
    with (root / "COMPLETE").open("x") as handle:
        handle.write(sha(manifest) + "\n")


def open_manifest(root: Path, files=None):
    path = root / "manifest.json"
    digest = sha(path)
    if (root / "COMPLETE").read_text().strip() != digest:
        raise ValueError(f"manifest seal mismatch: {root}")
    manifest = json.loads(path.read_text())
    checked = manifest["artifacts"] if files is None else files
    for name in checked:
        if sha(root / name) != manifest["artifacts"][name]:
            raise ValueError(f"artifact seal mismatch: {name}")
    return manifest, digest


def jsonl(path: Path):
    with path.open() as source:
        for line in source:
            yield json.loads(line)
