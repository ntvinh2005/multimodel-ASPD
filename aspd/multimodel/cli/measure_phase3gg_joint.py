"""Encode the original three-model natural support and measure exact Phase III-GG anchors."""

from __future__ import annotations

import argparse
import gzip
import json
import resource
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from aspd.multimodel.cli.discover_temporal_format_components import coefficients
from aspd.multimodel.cli.evaluate_aspd_v3_induction import _load_references
from aspd.multimodel.cli.evaluate_aspd_v3_negation import backend_options
from aspd.multimodel.cli.evaluate_phase3n_temporal import DATASET
from aspd.multimodel.cli.evaluate_temporal_format import jsonl, seal, sealed
from aspd.multimodel.cli.prepare_aspd_v3_induction import _write_jsonl
from aspd.multimodel.cli.prepare_aspd_v3_negation import load_tokenizer_contract, read_contract
from aspd.multimodel.posthoc.artifacts import write_json
from aspd.multimodel.posthoc.ids import SITES, ComponentId, MatrixId
from aspd.multimodel.posthoc.v31_backend import V31CheckpointBackend
from aspd.multimodel.v3.alignment import align_canonical_text
from aspd.multimodel.v3.induction import (
    MODEL_ORDER,
    AlignedAnchorPool,
    _alignment_payload,
    merge_task_and_background,
    subset_pool,
    task_pool_from_verified,
)
from aspd.multimodel.v3.negation import pack_groups

BACKGROUND = "b83d21e7cbdc2fd666bfbf61e469152e3ab72a871e61224172734492e3e96fa1"
KNOWN = {
    "gemma": [
        "L14.mlp_gate/7417",
        "L14.mlp_up/27",
        "L14.mlp_down/27",
        "L14.mlp_down/50",
        "L14.mlp_down/1383",
        "L15.mlp_gate/1117",
        "L15.mlp_down/7417",
        "L16.v/1529",
    ],
    "granite": ["L20.mlp_gate/1117", "L20.mlp_down/7417", "L22.v/1529", "L23.v/4616"],
    "smol": ["L08.mlp_up/1117", "L08.mlp_down/7417", "L10.k/1529"],
}
ROLES = (
    "source.0.value",
    "source.1.value",
    "source.0.date",
    "source.1.date",
    "source.0.entity",
    "source.1.entity",
    "query.entity",
    "receiver",
)


def verified(row, tokenizers):
    aligned = align_canonical_text(
        row["prompt"],
        document_id=row["id"],
        source_group=f"{DATASET}/{row['split']}",
        tokenizers=tokenizers,
        model_order=MODEL_ORDER,
    )
    anchors = {a.anchor_id for a in aligned.anchors}
    for model, t in aligned.tokenized.items():
        if tuple(row["native"][model]["ids"]) != t.input_ids:
            raise ValueError("model native token IDs changed")
    if any(v not in anchors for v in row["shared_source_text_anchors"].values()):
        raise ValueError("canonical role anchors changed")
    return {
        "example": {
            "example_id": row["id"],
            "group_id": row["family"],
            "family": "n1",
            "condition": "core",
            "split": row["split"],
            "prompt": row["prompt"],
        },
        "alignment": _alignment_payload(aligned),
        "models": {
            m: {"input_ids": x.input_ids, "attention_mask": x.attention_mask}
            for m, x in aligned.tokenized.items()
        },
        "final_anchor_id": row["shared_source_text_anchors"]["receiver"],
        "required_boundaries": [
            row["spans"][role][1] for role in ROLES if role in row["shared_source_text_anchors"]
        ],
    }


def choose_controls(importance, support, registry):
    """One active archive-ranked probe per covered Q/K/V matrix, alongside fixed seeds."""
    members = {ComponentId.from_key(f"{model}.{key}") for model, r in KNOWN.items() for key in r}
    for model in MODEL_ORDER:
        for layer in registry[model].layers:
            for name in ("q", "k", "v"):
                m = MatrixId(model, layer, name)
                beta = importance[m].beta.float().cpu()
                hits = support[m.site].sum(dim=0)
                score = beta.nan_to_num() * hits.float().sqrt()
                if torch.any(score > 0):
                    members.add(ComponentId(m, int(score.argmax())))
    return sorted(members)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("config", "prepared", "registration", "background", "output"):
        p.add_argument(f"--{k}", type=Path, required=True)
    args = p.parse_args()
    started = time.monotonic()
    reg, reg_sha = sealed(args.registration)
    prep, prep_sha = sealed(args.prepared)
    bg, bg_sha = sealed(args.background)
    _, ref = read_contract(args.config)
    registry, toks = load_tokenizer_contract(ref)
    if (
        reg["split"] != "gg_admission"
        or prep["split"] not in ("gg_discovery", "gg2_confirmation", "gg3_confirmation")
        or prep["freezeSha256"] != reg_sha
        or bg_sha != BACKGROUND
        or bg["checkpointSha256"] != ref["checkpoint_manifest_sha256"]
        or tuple(bg["streamProvenance"]["model_order"]) != MODEL_ORDER
        or bg["streamProvenance"]["tokenizer_revisions"]
        != {m: registry[m].tokenizer_revision for m in MODEL_ORDER}
    ):
        raise ValueError("joint encoding contract is incompatible")
    items = {
        r["id"]: r
        for r in jsonl(args.prepared / "cohort.jsonl")
        if r["task"] == "n1"
        and r["variant"] == "core"
        and r["format"] in ("day_first", "month_first")
    }
    groups = defaultdict(list)
    for r in items.values():
        groups[r["family"]].append(verified(r, toks))
    packed = pack_groups(list(groups.values()), ref["batch_topk"]["task_anchor_budget_per_pool"])
    importance, _ = _load_references(Path(ref["components"]["reference_posthoc_root"]))
    args.output.mkdir(parents=True, exist_ok=False)
    backend = V31CheckpointBackend(backend_options(ref), work_dir=args.output / "stream_state")
    files = []
    profile = []
    pools = []
    for pid, pack in enumerate(
        packed,
        {"gg_discovery": 552, "gg2_confirmation": 554, "gg3_confirmation": 557}[prep["split"]],
    ):
        t0 = time.monotonic()
        name = f"natural-pool-{pid:04d}.json.gz"
        if name not in bg["artifacts"]:
            raise ValueError("no distinct pinned background pool left")
        with gzip.open(args.background / name, "rt") as f:
            into = AlignedAnchorPool.from_payload(json.load(f))
        task = task_pool_from_verified(pack, mechanism=DATASET)
        merged = merge_task_and_background(task, into, pool_anchors=2048)
        enc = backend.encode_aligned_pool(merged, capture_preprojection=True)
        if tuple(backend.model_keys) != MODEL_ORDER or any(
            int(enc.pool.gates[b].sum()) != 2048 * 32 for b in SITES
        ):
            raise ValueError("three-model natural BatchTopK changed")
        locations = {a: i for i, a in enumerate(task.anchor_ids)}
        tagged = defaultdict(list)
        for ident in task.document_ids:
            row = items[ident]
            for role in ROLES:
                anchor = row["shared_source_text_anchors"].get(role)
                if anchor is not None:
                    tagged[locations[anchor]].append((row, role, anchor))
        indices = sorted(tagged)
        selected = subset_pool(task, indices)
        gates = {b: enc.pool.gates[b][indices].cpu() for b in SITES}
        calibration = choose_controls(importance, gates, registry)
        e = coefficients(backend, selected, gates, calibration).astype(np.float32)
        norms = np.array(
            [
                float(backend.factors(c.model)[c.matrix][0][c.feature].float().norm())
                for c in calibration
            ]
        )
        sigmas = np.array([importance[c.matrix].sigma for c in calibration])
        if not ((sigmas > 0).all() and np.isfinite(norms).all()):
            raise ValueError("absent reference normalization")
        for j, i in enumerate(indices):
            tags = tagged[i]
            values = {}
            for b in SITES:
                active = gates[b][j].nonzero().flatten().tolist()
                values[b] = dict(zip(active, enc.continuous[b][i, active].tolist(), strict=True))
            row, _, anchor = tags[0]
            marks = {
                role: {m: r["native"][m]["spans"][role]["indices"] for m in MODEL_ORDER}
                for r, role, _ in tags
            }
            profile.append(
                {
                    "pool": pid,
                    "anchor": anchor,
                    "record": row["id"],
                    "family": row["family"],
                    "format": row["format"],
                    "selected_slot": row["source_slot"],
                    "roles": marks,
                    "gates": values,
                    "array_row": j,
                    "active_named": [
                        c.key
                        for c in calibration
                        if c.key.split(".", 1)[1] in KNOWN[c.model]
                        and c.feature in values[c.gate.site]
                    ],
                }
            )
        arrays = f"weights-{pid}.npz"
        np.savez_compressed(
            args.output / arrays,
            coefficients=e,
            normalized=np.abs(e) * norms / sigmas,
            reference=enc.preprojection_reference[indices].float().cpu().numpy(),
            components=[c.key for c in calibration],
            write_norm=norms,
            sigma=sigmas,
        )
        files.append(arrays)
        sec = time.monotonic() - t0
        peak = torch.cuda.max_memory_reserved()
        pools.append(
            {
                "pool": pid,
                "ordered_anchors": merged.anchor_ids,
                "task_count": task.anchor_count,
                "exact_profile_anchors": len(indices),
                "seconds": sec,
                "peak_cuda_bytes": peak,
                "components": [c.key for c in calibration],
            }
        )
        print("pool", pid, "seconds", round(sec, 1), "peak GiB", round(peak / 2**30, 1), flush=True)
        if sec > 225:
            raise ValueError("first-pass timing guard exceeds the bounded native workload")
    _write_jsonl(args.output / "profiles.jsonl", profile)
    write_json(args.output / "pools.json", pools)
    counts = Counter(
        c
        for row in profile
        if any(k.endswith(".value") for k in row["roles"])
        for c in row["active_named"]
    )
    write_json(
        args.output / "summary.json",
        {
            "profile_anchors": len(profile),
            "pools": len(pools),
            "named_active_month_anchors": dict(sorted(counts.items())),
            "model_order": list(MODEL_ORDER),
            "unit": "abs(e)*norm(u)/archive sigma, with clean binary support",
        },
    )
    seal(
        args.output,
        {
            "dataset": DATASET,
            "split": prep["split"],
            "preparedSha256": prep_sha,
            "registrationSha256": reg_sha,
            "backgroundSha256": bg_sha,
            "checkpointSha256": ref["checkpoint_manifest_sha256"],
            "model_order": list(MODEL_ORDER),
            "seconds": time.monotonic() - started,
            "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(),
        },
        [*files, "profiles.jsonl", "pools.json", "summary.json"],
    )


if __name__ == "__main__":
    main()
