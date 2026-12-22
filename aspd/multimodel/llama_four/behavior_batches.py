"""Atomic prompt-batch receipts for sequential behavioral generation."""

import fcntl
import json
import os
import secrets
from contextlib import contextmanager
from pathlib import Path

from .identity import sha256_id
from .settings import atomic_json, digest, fingerprint


@contextmanager
def generation_lock(root):
    root = Path(root)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if root.stat().st_mode & 0o077:
        raise ValueError("Behavior archive directory must be private (chmod 700)")
    with (root / ".generation.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("Behavior archive already has an active writer") from exc
        yield root


def freeze(root, name, value):
    path = Path(root) / name
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f"Changed frozen behavior artifact: {name}")
    else:
        atomic_json(path, value)


def freeze_manifest(root, protocol):
    path = root / "manifest.json"
    salt = (
        json.loads(path.read_text())["response_nonce"] if path.exists() else secrets.token_hex(32)
    )
    if not sha256_id(salt):
        raise ValueError("Malformed protected response nonce")
    manifest = {**protocol, "response_nonce": salt}
    freeze(root, "manifest.json", manifest)
    return manifest


def blind_id(manifest, owner, prompt, sample):
    return fingerprint([manifest["response_nonce"], owner, prompt, sample])[:32]


class Batches:
    def __init__(self, root, manifest, sample_count):
        self.root = Path(root)
        self.manifest = manifest
        self.manifest_hash = digest(self.root / "manifest.json")
        self.sample_count = sample_count
        self.directory = self.root / "batches"
        self.directory.mkdir(exist_ok=True)

    def path(self, owner, prompt):
        return self.directory / (fingerprint([owner, prompt["id"]]) + ".json")

    def validate(self, body, owner, prompt):
        if (
            body.get("manifest_sha256") != self.manifest_hash
            or body.get("owner") != owner
            or body.get("prompt_id") != prompt["id"]
            or not sha256_id(body.get("weights_sha256"))
            or not isinstance(body.get("rows"), list)
            or len(body["rows"]) != self.sample_count(self.manifest, prompt)
        ):
            raise ValueError("Incompatible or incomplete behavioral batch")
        for index, row in enumerate(body["rows"]):
            if (
                row.get("model") != owner
                or row.get("prompt_id") != prompt["id"]
                or row.get("sample") != index
                or row.get("blind_id") != blind_id(self.manifest, owner, prompt["id"], index)
                or any(row.get(k) != prompt[k] for k in ("family", "cohort"))
            ):
                raise ValueError("Invalid immutable behavioral batch response identity")
        return body

    def read(self, owner, prompt):
        path = self.path(owner, prompt)
        if not path.exists():
            return None
        record = json.loads(path.read_text())
        body = record["body"]
        if fingerprint(body) != record.get("sha256"):
            raise ValueError("Corrupt behavioral batch")
        return self.validate(body, owner, prompt)

    def write(self, owner, prompt, weights, rows):
        body = self.validate(
            {
                "manifest_sha256": self.manifest_hash,
                "owner": owner,
                "prompt_id": prompt["id"],
                "weights_sha256": weights,
                "rows": rows,
            },
            owner,
            prompt,
        )
        freeze(
            self.directory,
            self.path(owner, prompt).name,
            {"body": body, "sha256": fingerprint(body)},
        )


def seal_lines(path, rows):
    path = Path(path)
    content = "".join(
        json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n" for row in rows
    ).encode("utf-8")
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f"Changed sealed behavioral archive {path.name}")
        return
    staging = path.with_name("." + path.name + ".incomplete")
    with staging.open("wb") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    staging.replace(path)
