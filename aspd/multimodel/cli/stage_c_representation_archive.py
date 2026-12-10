"""Stage only audited inference tensors from the immutable model-only publication."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from torch.distributed.checkpoint import FileSystemReader

from aspd.multimodel.v3.experiment_c import sha256

PREFIXES = (
    "model.local_encoders.",
    "model.shared_encoders.",
    "model.gates.",
    "model.activation_banks.",
)


def requested_files(metadata):
    keys = sorted(name for name in metadata.state_dict_metadata if name.startswith(PREFIXES))
    if not keys or any(not any(k.startswith(prefix) for k in keys) for prefix in PREFIXES):
        raise ValueError("published archive is missing required inference modules")
    files = {
        entry.relative_path for index, entry in metadata.storage_data.items() if index.fqn in keys
    }
    if not files or any(Path(name).name != name for name in files):
        raise ValueError("invalid archive storage layout")
    return keys, sorted(files)


def download(url, path):
    subprocess.run(
        [
            "curl",
            "-fL",
            "--silent",
            "--show-error",
            "--retry",
            "2",
            "--max-time",
            "150",
            "-o",
            str(path),
            url,
        ],
        check=True,
    )


def verify_file(path, item):
    if path.stat().st_size != item["size"]:
        raise ValueError(f"archive length mismatch for {path.name}")
    if item.get("lfs"):
        if sha256(path) != item["lfs"]["oid"]:
            raise ValueError(f"archive payload digest mismatch for {path.name}")
    else:
        digest = hashlib.sha1(usedforsecurity=False)
        digest.update(f"blob {item['size']}\0".encode())
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != item["oid"]:
            raise ValueError(f"archive Git blob digest mismatch for {path.name}")
    return sha256(path)


def stage(archive, output, source_sha, step):
    output.mkdir(parents=True, exist_ok=False)
    resolve = (
        f"https://huggingface.co/{archive['repo']}/resolve/{archive['revision']}/{archive['root']}"
    )
    tree = f"https://huggingface.co/api/models/{archive['repo']}/tree/{archive['revision']}/{archive['root']}"
    manifest_file = output / "release_manifest.json"
    download(f"{resolve}/release_manifest.json", manifest_file)
    if sha256(manifest_file) != archive["release_manifest_sha256"]:
        raise ValueError("model-only archive manifest changed")
    manifest = json.loads(manifest_file.read_bytes())
    if (
        manifest["status"] != "COMPLETE"
        or manifest["optimizer_state_included"] is not False
        or manifest["source_checkpoint_manifest_sha256"] != source_sha
        or manifest["source_checkpoint_step"] != step
    ):
        raise ValueError("archive is not the intended historical checkpoint")
    work = []
    receipt = {"release_manifest_sha256": archive["release_manifest_sha256"], "ranks": {}}
    for entry in manifest["ranks"]:
        rank = f"rank-{entry['rank']:05d}"
        suffix = f"checkpoints/step-{step:09d}/model-only/{rank}/dcp"
        dest = output / rank
        dest.mkdir()
        download(f"{resolve}/{suffix}/.metadata", dest / ".metadata")
        if sha256(dest / ".metadata") != entry["dcp_metadata_sha256"]:
            raise ValueError("archive DCP metadata changed")
        keys, names = requested_files(FileSystemReader(dest).read_metadata())
        download(f"{tree}/{suffix}?limit=1000", dest / "tree.json")
        tree_entries = {
            Path(row["path"]).name: row for row in json.loads((dest / "tree.json").read_bytes())
        }
        receipt["ranks"][rank] = {"keys": keys, "files": {}}
        work.extend(
            (f"{resolve}/{suffix}/{name}", dest / name, tree_entries[name], rank) for name in names
        )
    if sum(row["size"] for _, _, row, _ in work) > 4 * 1024**3:
        raise ValueError("selective model-only staging exceeds the 4 GiB cache budget")

    def verified(job):
        url, path, item, rank = job
        download(url, path)
        return rank, path.name, verify_file(path, item)

    with ThreadPoolExecutor(max_workers=6) as workers:
        for rank, name, digest in workers.map(verified, work):
            receipt["ranks"][rank]["files"][name] = digest
    receipt["payload_bytes"] = sum(row["size"] for _, _, row, _ in work)
    with (output / "COMPLETE").open("x", encoding="utf-8") as handle:
        json.dump(receipt, handle, indent=2)
    print(
        f"Verified {len(work)} files and {receipt['payload_bytes']} bytes of inference-only tensors"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    descriptor = json.loads(args.protocol.read_bytes())["checkpoints"]["A_step1221"]
    stage(descriptor["archive"], args.output, descriptor["sha256"], descriptor["step"])


if __name__ == "__main__":
    main()
