"""Stable executable and model identities independent of documentation commits."""

import json
import re
import subprocess
from pathlib import Path

from .settings import digest, fingerprint


def sha256_id(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def execution_source():
    prefixes = (
        "aspd",
        "scripts/llama_four_aspd",
        "scripts/llama_pair_aspd",
        "scripts/prepare_pair_wikitext.py",
        "pyproject.toml",
        "uv.lock",
    )
    names = subprocess.check_output(["git", "ls-files", "-z", "--", *prefixes]).decode().split("\0")
    if (
        not names[0]
        or subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=all", "--", *prefixes]
        ).strip()
    ):
        raise ValueError("Executable source must be tracked and clean")
    return fingerprint({name: digest(name) for name in names if name})


def model_identity(config):
    models = json.loads(Path(config.source_manifest).read_text())["models"]
    return {
        key: {"repo": models[key]["repo"], "revision": models[key]["revision"]}
        for key in config.model_order
    }


def effective_weights(model):
    import hashlib

    import torch

    sha = hashlib.sha256()
    for name, value in model.state_dict().items():
        sha.update(json.dumps([name, str(value.dtype), list(value.shape)]).encode())
        for block in value.detach().reshape(-1).split(2**20):
            sha.update(block.cpu().view(dtype=torch.uint8).numpy())
    return sha.hexdigest()
