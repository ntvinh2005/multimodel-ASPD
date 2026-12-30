"""Static ASPD correction with checkpoint-scoped factors and physical matrix controls."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import torch

OWNERS = ("base", "finance")
RUN = ".codex_runtime/expf-pair-finance100m.6GXVrDHs"
ASSETS = ".codex_runtime/experiment-f-pinned-llama-assets-main100m"
SNAPSHOT = "383d82a8612b4618f7b344938d9ed2051bea916853321f8a87280c8b1694a27c"
PROJECTIONS = {"q": (4096, 4096), "k": (1024, 4096), "v": (1024, 4096),
               "o": (4096, 4096), "mlp_gate": (14336, 4096),
               "mlp_up": (14336, 4096), "mlp_down": (4096, 14336)}
ROW_CHUNK = 256


def read(path):
    return json.loads(path.read_text())


def digest(path):
    check = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            check.update(block)
    return check.hexdigest()


def tensor_digest(tensor):
    return hashlib.sha256(tensor.contiguous().view(torch.uint8).numpy()).hexdigest()


def stable_seed(*parts):
    encoded = json.dumps(parts, separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(encoded).digest()[:8], "little") % (2**63)


def site_key(site):
    parts = site.split(".")
    if len(parts) != 5 or parts[:2] != ["model", "layers"] or not parts[-1].endswith("_proj"):
        raise ValueError(f"Expected native physical projection, got {site}")
    layer = int(parts[2])
    op = parts[-1].removesuffix("_proj")
    if parts[3] == "mlp":
        op = "mlp_" + op
    if layer not in range(12, 20) or op not in PROJECTIONS or parts[3] not in ("self_attn", "mlp"):
        raise ValueError(f"Unexpected physical projection {site}")
    return f"L{layer}__dot__{op}", PROJECTIONS[op]


def group_sites(nodes):
    result = defaultdict(list)
    for site, idx in nodes:
        site_key(site)
        if not 0 <= idx < 8192 or idx in result[site]:
            raise ValueError(f"Invalid or duplicate physical component {site}/{idx}")
        result[site].append(idx)
    return dict(result)


def component_controls(profiles):
    excluded = defaultdict(set)
    for nodes in profiles.values():
        for site, indices in group_sites(nodes).items():
            excluded[site].update(indices)
    controls = {}
    for profile, nodes in profiles.items():
        controls[profile] = {}
        for site, indices in group_sites(nodes).items():
            rng = torch.Generator().manual_seed(stable_seed("component_control", profile, site))
            selected = []
            for idx in indices:
                low, high = (0, 6144) if idx < 6144 else (6144, 8192)
                order = torch.randperm(high - low, generator=rng).tolist()
                selected.append(next(low + i for i in order
                                     if low + i not in excluded[site] and low + i not in selected))
            controls[profile][site] = selected
    return controls


def factor_inventory(run):
    """Trust only the pinned metadata and complete, digest-bound physical tensor files."""
    from torch.distributed.checkpoint import FileSystemReader

    milestone = read(run / "run/milestones/sparse-12208.json")
    entry = milestone["snapshot"]
    root = run / "run/snapshots/step-000012336"
    manifest_path = root / "manifest.json"
    manifest = read(manifest_path)
    if (milestone["sparse_exposures"] != 100_007_936 or manifest["world_size"] != 2
            or entry["manifest_sha256"] != SNAPSHOT or digest(manifest_path) != SNAPSHOT
            or read(root / "COMPLETE")["manifest_sha256"] != SNAPSHOT
            or manifest["checkpoint_kind"] != "MODEL_ONLY"):
        raise ValueError("The pinned Base–Finance snapshot could not be verified")

    result = {}
    for rank, owner in enumerate(OWNERS):
        rank_key = f"rank-{rank:05d}"
        root_rank = root / rank_key
        sidecar = root_rank / "sidecar.json"
        inventory = root_rank / "payload_sha256.json"
        path = root_rank / "dcp"
        if (read(sidecar)["model_key"] != owner
                or digest(sidecar) != manifest["rank_sidecar_sha256"][rank_key]
                or digest(inventory) != manifest["rank_payload_manifest_sha256"][rank_key]
                or digest(path / ".metadata") != manifest["rank_dcp_metadata_sha256"][rank_key]):
            raise ValueError(f"Invalid {owner} checkpoint ownership or metadata")
        metadata = FileSystemReader(path).read_metadata()
        entries = defaultdict(list)
        for index, record in metadata.storage_data.items():
            entries[index.fqn].append(record)
        result[owner] = (metadata.state_dict_metadata, entries, path, read(inventory))
    return result


def take_factors(inventory, site, indices):
    key, (out, inp) = site_key(site)
    selected = {}
    payloads = {}
    for owner, (metadata, entries, path, hashes) in inventory.items():
        for factor, width in (("U", out), ("V", inp)):
            name = f"model.factors.components.{owner}__dot__{key}.{factor}"
            spec = metadata[name]
            if tuple(spec.size) != (8192, width) or spec.properties.dtype != torch.float32:
                raise ValueError(f"Unexpected factor geometry {name}")
            chunk, = spec.chunks
            record, = entries[name]
            file = path / record.relative_path
            if (tuple(chunk.offsets) != (0, 0) or chunk.sizes != spec.size
                    or record.offset != 0 or record.length != file.stat().st_size
                    or getattr(record, "transform_descriptors", None)
                    or digest(file) != hashes[file.name]):
                raise ValueError(f"Expected one verified whole-tensor payload for {name}")
            values = torch.load(file, map_location="cpu", mmap=True, weights_only=True)
            if values.shape != spec.size or values.dtype != spec.properties.dtype:
                raise ValueError(f"Wrong tensor in {file.name}")
            rows = values[indices]
            if not torch.isfinite(rows).all():
                raise ValueError(f"Selected factor contains a nonfinite value in {name}")
            selected[owner, factor] = rows
            payloads[name] = hashes[file.name]
    return selected, payloads


@dataclass(frozen=True)
class Direction:
    """Row-major sets of output/read factors with all signs in the output factors."""
    u: torch.Tensor
    v: torch.Tensor

    @property
    def shape(self):
        return (self.u.shape[1], self.v.shape[1])

    def block(self, start, end):
        return self.u[:, start:end].T.contiguous() @ self.v

    def spectrum(self):
        # Orthonormal bases from QR leave only a small core for the singular values.
        _, lu = torch.linalg.qr(self.u.double().T)
        _, lv = torch.linalg.qr(self.v.double().T)
        return torch.linalg.svdvals(lu @ lv.T)

    def scale(self, multiplier):
        return Direction((self.u * multiplier).contiguous(), self.v)

    def sha256(self):
        return hashlib.sha256((tensor_digest(self.u) + tensor_digest(self.v)).encode()).hexdigest()


def difference(factors, indices):
    bu = factors["base", "U"][indices]
    bv = factors["base", "V"][indices]
    fu = factors["finance", "U"][indices]
    fv = factors["finance", "V"][indices]
    return Direction(torch.cat((bu, -fu)), torch.cat((bv, fv)))


def random_direction(guided, seed):
    singular = guided.spectrum()
    tol = torch.finfo(torch.float32).eps * max(guided.shape) * singular[0]
    retained = singular[singular > tol]
    if not len(retained):
        raise ValueError("Guided direction has no resolved numerical rank")
    generator = torch.Generator().manual_seed(seed)
    rank = len(retained)
    left, _ = torch.linalg.qr(torch.randn((guided.shape[0], rank), generator=generator,
                                          dtype=torch.float64))
    right, _ = torch.linalg.qr(torch.randn((guided.shape[1], rank), generator=generator,
                                           dtype=torch.float64))
    norm = float(singular.norm())
    matched = retained * (norm / retained.norm())
    random = Direction((left * matched).T.contiguous().float(), right.T.contiguous().float())
    return random, {"rank": rank, "rank_tolerance": float(tol), "frobenius": norm,
                    "dropped_squared_norm": float(singular[singular <= tol].square().sum())}


def original_blocks(weight, direction, alpha, *, chunk=ROW_CHUNK):
    """Yield the same CPU-computed FP32 correction for each owner and edit scope."""
    if tuple(weight.shape) != direction.shape or weight.dtype != torch.bfloat16:
        raise ValueError("Static correction requires the native BF16 physical projection")
    for start in range(0, weight.shape[0], chunk):
        end = min(start + chunk, weight.shape[0])
        old = weight[start:end]
        intended = (alpha * direction.block(start, end)).to(old.device)
        yield start, end, old, intended


def update_receipt(weight, blocks, output=None):
    sums = torch.zeros(4, dtype=torch.float64, device=weight.device)
    nonzero = torch.zeros(2, dtype=torch.int64, device=weight.device)
    for start, end, old, delta in blocks:
        patched = (old.float() + delta).to(old.dtype)
        observed = patched.float() - old.float()
        if output is not None:
            output[start:end].copy_(patched)
        sums += torch.stack((old.double().square().sum(), delta.double().square().sum(),
                             observed.double().square().sum(),
                             (observed - delta).double().square().sum()))
        nonzero += torch.stack(((delta != 0).sum(), (observed != 0).sum()))
    base, intended, actual, residual = sums.tolist()
    if not all(map(math.isfinite, (base, intended, actual, residual))):
        raise ValueError("Nonfinite weight update")
    wanted_entries, changed_entries = nonzero.tolist()
    return {"weight_norm": math.sqrt(base), "nominal_norm": math.sqrt(intended),
            "effective_norm": math.sqrt(actual), "rounding_error_norm": math.sqrt(residual),
            "relative_rounding_error": math.sqrt(residual / intended) if intended else 0.0,
            "nonzero_intended_entries": wanted_entries, "changed_entries": changed_entries}


def calibration(receipt, goal, maximum, steps, tolerance):
    """Match realized BF16 norm with a bounded monotone scale search."""
    lo, hi = 0.0, maximum
    low, high = receipt(lo), receipt(hi)
    if not goal:
        return lo, low, True
    for _ in range(steps if high["effective_norm"] >= goal else 0):
        mid = (lo + hi) / 2
        measure = receipt(mid)
        if measure["effective_norm"] < goal:
            lo, low = mid, measure
        else:
            hi, high = mid, measure
    scale, stats = min(((lo, low), (hi, high)),
                       key=lambda pair: (abs(pair[1]["effective_norm"] - goal), pair[0]))
    return scale, stats, abs(stats["effective_norm"] - goal) <= tolerance * goal
