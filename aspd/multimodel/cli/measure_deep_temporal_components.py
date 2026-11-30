"""Measure T1 source-only components using the frozen v3.1 pool protocol."""

from __future__ import annotations

import argparse
import resource
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from aspd.multimodel.cli.discover_temporal_format_components import coefficients
from aspd.multimodel.cli.evaluate_aspd_v3_induction import _load_references
from aspd.multimodel.cli.evaluate_aspd_v3_negation import backend_options
from aspd.multimodel.cli.evaluate_temporal_format import jsonl, seal, sealed
from aspd.multimodel.cli.measure_temporal_month_aspd import rank_by_matrix
from aspd.multimodel.cli.prepare_aspd_v3_induction import _write_jsonl
from aspd.multimodel.cli.prepare_aspd_v3_negation import load_tokenizer_contract, read_contract
from aspd.multimodel.posthoc.artifacts import sha256_file, write_json
from aspd.multimodel.posthoc.ids import SITES, ComponentId, GateId
from aspd.multimodel.posthoc.v31_backend import V31CheckpointBackend
from aspd.multimodel.v3.alignment import align_canonical_text
from aspd.multimodel.v3.induction import (
    MODEL_ORDER,
    _alignment_payload,
    merge_task_and_background,
    task_pool_from_verified,
)
from aspd.multimodel.v3.negation import pack_groups

DATASET = "t1-implicit-intervals-v2"
SEED = GateId("mid", 4089)
CANDIDATE_SEEDS = (
    "gemma.L16.o/4089",
    "gemma.L16.mlp_up/4089",
    "gemma.L16.mlp_gate/4089",
    "gemma.L16.mlp_gate/4783",
    "gemma.L16.mlp_down/4089",
    "smol.L08.v/8147",
    "smol.L08.o/4089",
    "smol.L08.mlp_up/4089",
    "smol.L08.mlp_gate/4089",
    "smol.L08.mlp_down/4089",
    "granite.L18.mlp_up/4089",
    "granite.L18.mlp_down/4089",
    "granite.L22.v/321",
    "granite.L22.o/4089",
)
FIRST_BACKGROUND_POOL = 4
VARIANTS = frozenset(
    (
        "implicit_month",
        "explicit_base",
        "explicit_start_edit",
        "explicit_end_edit",
        "explicit_joint_edit",
        "same_duration_elsewhere",
        "day_at_end",
    )
)


def select(rows):
    seen = set()
    for row in rows:
        if row["mode"] != "literal":
            continue
        variant = (
            row["variant"].removesuffix("-" + row["metadata"]["format"])
            if ("format" in row["metadata"])
            else row["variant"]
        )
        if row["operation"] == "end" and variant in VARIANTS:
            yield row
        if row["operation"] in ("calendar_domain", "integer_range"):
            if row["metadata"]["domain"] not in ("product_label", "integer-range"):
                continue
            key = (row["family"], row["variant"])
            if key not in seen:
                seen.add(key)
                yield row


def verified(row, tokenizers):
    aligned = align_canonical_text(
        row["prefix"],
        document_id=row["id"],
        source_group=f"{DATASET}/discovery",
        tokenizers=tokenizers,
        model_order=MODEL_ORDER,
        max_length=192,
    )
    if aligned.anchors[-1].anchor_id != row["prefix_anchor"]:
        raise ValueError("source-only canonical end anchor mismatch")
    models = {}
    for model, tokens in aligned.tokenized.items():
        expected = row["models"][model]
        if list(tokens.input_ids) != expected["ids"][: expected["prefix_last"] + 1]:
            raise ValueError("native source prefix mismatch")
        models[model] = {"input_ids": tokens.input_ids, "attention_mask": tokens.attention_mask}
    return {
        "example": {
            "example_id": row["id"],
            "group_id": row["family"],
            "family": "implicit_interval",
            "condition": row["variant"],
            "split": "discovery",
            "prompt": row["prefix"],
        },
        "alignment": _alignment_payload(aligned),
        "models": models,
        "final_anchor_id": row["prefix_anchor"],
        "required_boundaries": [len(row["prefix"])],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "prepared", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    started = time.monotonic()
    prep, prep_sha = sealed(a.prepared)
    _, contract = read_contract(a.config)
    if (
        prep["dataset"] != DATASET
        or prep["checkpointSha256"] != contract["checkpoint_manifest_sha256"]
        or prep["configSha256"] != sha256_file(a.config)
    ):
        raise ValueError("prepared split and T1 component replay contract differ")
    _, tokenizers = load_tokenizer_contract(contract)
    groups = defaultdict(list)
    cases = {}
    for row in select(jsonl(a.prepared / "discovery.jsonl")):
        cases[row["id"]] = row
        groups[row["family"]].append(verified(row, tokenizers))
    pools = pack_groups(
        list(groups.values()), contract["batch_topk"]["task_anchor_budget_per_pool"]
    )
    catalog, reps = _load_references(Path(contract["components"]["reference_posthoc_root"]))
    source_nodes = {c for model in MODEL_ORDER for c in reps.get((SEED, model), ())}
    if not source_nodes:
        raise ValueError("archive did not contain MID:4089 representatives")
    source_nodes.update(ComponentId.from_key(key) for key in CANDIDATE_SEEDS)
    for node in source_nodes:
        if node.feature >= len(catalog[node.matrix].beta):
            raise ValueError(f"frozen Experiment C seed is absent: {node.key}")
    a.output.mkdir(exist_ok=False, parents=True)
    backend = V31CheckpointBackend(backend_options(contract), work_dir=a.output / "stream_state")
    records, values, reference, pools_info = [], [], [], []
    members = None
    try:
        backgrounds = backend.aligned_pools(len(pools), skip=FIRST_BACKGROUND_POOL)
        for pool_id, (chunk, background) in enumerate(
            zip(pools, backgrounds, strict=True), FIRST_BACKGROUND_POOL
        ):
            task = task_pool_from_verified(chunk, mechanism=DATASET)
            merged = merge_task_and_background(task, background, pool_anchors=2048)
            enc = backend.encode_aligned_pool(merged, capture_preprojection=True)
            support = {site: enc.pool.gates[site][: task.anchor_count].cpu() for site in SITES}
            if any(int(enc.pool.gates[s].sum()) != 2048 * 32 for s in SITES):
                raise ValueError("natural BatchTopK support count changed")
            anchor_index = {anchor: i for i, anchor in enumerate(task.anchor_ids)}
            selected = [
                anchor_index[cases[example]["prefix_anchor"]] for example in task.document_ids
            ]
            if members is None:
                members = sorted(
                    source_nodes | set(rank_by_matrix(support, selected, reps, catalog))
                )
            values.append(coefficients(backend, task, support, members)[selected])
            reference.append(enc.preprojection_reference[selected].cpu().float().numpy())
            for example, i in zip(task.document_ids, selected, strict=True):
                row = cases[example]
                sparse = {}
                for site in SITES:
                    ids = torch.nonzero(support[site][i], as_tuple=True)[0].tolist()
                    sparse[site] = {
                        "active_gate_ids": ids,
                        "continuous_active": {
                            str(k): float(enc.continuous[site][i, k]) for k in ids
                        },
                    }
                    if site == SEED.site:
                        sparse[site]["mid_4089_continuous"] = float(
                            enc.continuous[site][i, SEED.feature]
                        )
                records.append(
                    {
                        "example": example,
                        "anchor": task.anchor_ids[i],
                        "family": row["family"],
                        "variant": row["variant"],
                        "prefix": row["prefix"],
                        "native": {
                            m: {"index": r["prefix_last"], "token_id": r["ids"][r["prefix_last"]]}
                            for m, r in row["models"].items()
                        },
                        "pool": pool_id,
                        "support": sparse,
                        "metadata": row["metadata"],
                    }
                )
            pools_info.append(
                {
                    "pool": pool_id,
                    "task": task.anchor_ids,
                    "background": merged.anchor_ids[task.anchor_count :],
                }
            )
            print(f"pool {pool_id}, measured {len(records)} completed source anchors", flush=True)
        descriptors = []
        for c in members:
            u = backend.factors(c.model)[c.matrix][0][c.feature]
            descriptors.append(
                {
                    "id": c.key,
                    "model": c.model,
                    "matrix": c.matrix.key,
                    "gate": c.gate.key,
                    "beta": float(catalog[c.matrix].beta[c.feature]),
                    "norm": float(u.norm()),
                    "sigma": catalog[c.matrix].sigma,
                    "seed": c in source_nodes,
                }
            )
        backend_provenance = backend.provenance()
    finally:
        backend.close()
    values = np.concatenate(values)
    norm = np.asarray([d["norm"] for d in descriptors])
    scale = np.asarray([d["sigma"] for d in descriptors])
    if not np.isfinite(scale).all() or not np.all(scale > 0):
        raise ValueError("missing matrix normalization statistic")
    np.savez_compressed(
        a.output / "observations.npz",
        coefficients=values,
        kappa=abs(values) * norm,
        normalized=abs(values) * (norm / scale),
        pre_mid_reference=np.concatenate(reference),
    )
    _write_jsonl(a.output / "components.jsonl", descriptors)
    _write_jsonl(a.output / "anchors.jsonl", records)
    write_json(a.output / "pools.json", pools_info)
    seal(
        a.output,
        {
            "dataset": DATASET,
            "preparedSha256": prep_sha,
            "split": "discovery",
            "driverSha256": sha256_file(Path(__file__)),
            "checkpointSha256": prep["checkpointSha256"],
            "backend": backend_provenance,
            "seconds": time.monotonic() - started,
            "rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(),
        },
        ["anchors.jsonl", "components.jsonl", "observations.npz", "pools.json"],
    )


if __name__ == "__main__":
    main()
