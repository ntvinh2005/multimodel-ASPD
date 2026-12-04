"""Aggregate exact sparse profiles into document representations for Phase 3A."""

from __future__ import annotations

import json
from collections import defaultdict

import numpy as np
from scipy import sparse

from aspd.multimodel.discovery.open_ended_cache import open_manifest
from aspd.multimodel.discovery.open_ended_clustering import MODELS

BANKS = ("pre", "mid")
CAPACITY = 8192


def features(data, registry, norm):
    samples = len(data["anchor_offsets"]) - 1
    docs = np.repeat(np.arange(samples), np.diff(data["anchor_offsets"]))
    result = {}
    for site in BANKS:
        offsets = data[site + "_offsets"]
        member = docs.repeat(np.diff(offsets))
        ids = data[site + "_ids"].astype(np.int32)
        result["gate", site] = sparse.csr_matrix(
            (data[site + "_activation"], (member, ids)), shape=(samples, CAPACITY))
        for mi, matrix in enumerate(registry[site]):
            coefficient = np.abs(data[matrix + "__e"]) * norm[site][mi, ids]
            result["contribution", matrix] = sparse.csr_matrix((coefficient, (member, ids)), shape=(samples, CAPACITY))
            result["attribution", matrix] = sparse.csr_matrix(
                (data[matrix + "__a"], (member, ids)), shape=(samples, CAPACITY))
    return result


def load_profiles(roots):
    contexts, lookup, parts, provenance = [], {}, {}, {}
    registry = None
    previous_norm = {}
    cohort_parts = defaultdict(list)
    for profile in roots:
        manifest, digest = open_manifest(profile)
        split = manifest["split"]
        if split not in ("discovery", "development", "canary"):
            raise ValueError("sealed confirmation profiles cannot enter the clustering path")
        part = manifest.get("part_index", 0)
        part_count = manifest.get("parts", 1)
        key = split if part_count == 1 else f"{split}-{part:02d}"
        if key in provenance:
            raise ValueError(f"duplicate profile part: {key}")
        provenance[key] = {"manifest": manifest, "sha256": digest}
        cohort_parts[split].append((part, part_count, manifest["prepared_sha256"], manifest.get("full_split_samples")))

        index = json.loads((profile / "matrix_registry.json").read_text())
        if registry is not None and registry != index:
            raise ValueError("matrix registry differs by split")
        registry = index
        with np.load(profile / "normalization.npz") as norm:
            if parts and any(not np.array_equal(previous_norm[site], norm[site]) for site in BANKS):
                raise ValueError("matrix normalization differs by split")
            previous_norm = dict(norm)
        summary = json.loads((profile / "summary.json").read_text())
        for shard in summary["shards"]:
            raw = profile / shard["measured"]
            with np.load(raw) as array:
                for key, value in features(array, registry, previous_norm).items():
                    parts.setdefault(key, []).append(value)
            for rownum, row in enumerate(json.loads((profile / shard["records"]).read_text())):
                ident = row["example"]["example_id"]
                lookup[ident] = (len(contexts), raw, rownum)
                contexts.append(row)
    for split, shards in cohort_parts.items():
        if (len({p[1:] for p in shards}) != 1 or {p[0] for p in shards} != set(range(shards[0][1]))
            or shards[0][3] is not None and sum(r["example"]["split"] == split for r in contexts) != shards[0][3]):
            raise ValueError(f"incomplete or mixed preparation for {split}")
    if len({r["document"]["id"] for r in contexts}) != len(contexts):
        raise ValueError("document leak between measurement splits")
    if len({v["manifest"]["checkpoint_sha256"] for v in provenance.values()}) != 1:
        raise ValueError("incompatible profile checkpoints")
    if len({v["manifest"]["config_sha256"] for v in provenance.values()}) != 1:
        raise ValueError("profiles use different measurement settings")
    vectors = {}
    while parts:
        key, items = parts.popitem()
        values = sparse.vstack(items, format="csr")
        values.eliminate_zeros()
        vectors[key] = values
    result = {"gate": {"shared": sparse.hstack([vectors.pop(("gate", site)) for site in BANKS], format="csr")}}
    names = {"gate": {"shared": [f"{site}/{i}" for site in BANKS for i in range(CAPACITY)]}}
    for kind in ("contribution", "attribution"):
        result[kind] = {}
        names[kind] = {}
        for model in MODELS:
            matrices = [m for site in BANKS for m in registry[site] if m.startswith(model + ".")]
            result[kind][model] = sparse.hstack([vectors.pop((kind, m)) for m in matrices], format="csr")
            names[kind][model] = [f"{m}/{i}" for m in matrices for i in range(CAPACITY)]
    return contexts, lookup, result, names, provenance, registry, previous_norm


def trace_rows(row, rownum, raw, components, registry, norm):
    length = len(row["alignment"]["anchors"])
    first = int(raw["anchor_offsets"][rownum])
    result = {}
    for component in components:
        matrix, raw_feature = component.rsplit("/", 1)
        site = next(site for site in BANKS if matrix in registry[site])
        mi = registry[site].index(matrix)
        fid = int(raw_feature)
        offsets = raw[site + "_offsets"][first:first + length + 1]
        base, last = offsets[[0, -1]]
        local_ids = raw[site + "_ids"][base:last]
        hits = np.flatnonzero(local_ids == fid)
        hits += base
        if len(hits) == 0:
            result[component] = []
            continue
        e = raw[matrix + "__e"][base:last]
        a = raw[matrix + "__a"][base:last]
        g = raw[site + "_activation"][base:last]
        result[component] = [[int(np.searchsorted(offsets, item, side="right") - 1),
                              float(g[item-base]), float(e[item-base]),
                              float(abs(e[item-base]) * norm[site][mi, fid]), float(a[item-base])]
                             for item in hits]
    return result
