"""Isolate the role prefix's value content into the O/7419 receiver."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import time
from collections import defaultdict
from pathlib import Path

import torch

from aspd.multimodel.cli.evaluate_aspd_v3_induction import _load_references
from aspd.multimodel.cli.evaluate_aspd_v3_negation import backend_options
from aspd.multimodel.cli.evaluate_temporal_format import jsonl, seal, sealed
from aspd.multimodel.cli.measure_temporal_context_roles import MEMBERS
from aspd.multimodel.cli.prepare_aspd_v3_induction import _write_jsonl
from aspd.multimodel.cli.prepare_aspd_v3_negation import read_contract
from aspd.multimodel.posthoc.v31_backend import V31CheckpointBackend
from aspd.multimodel.v3.induction import MODEL_ORDER
from aspd.multimodel.v3.temporal_context_attention import (
    capture_receiver,
    content_delta,
    patch_receiver,
    span_message,
)


def source_positions(rec, model, tokenizer):
    """Separate the role-defining clause from the common carrier and lexical cues."""
    data = rec["example"]
    text = data["prompt"]
    before, _ = text.split(" Recorded value: ", maxsplit=1)
    end = len(before)
    start = 0
    if data["wording"] == "cue_conflict":
        start = text.index(". ") + 2
    raw = tokenizer(text, add_special_tokens=True, return_offsets_mapping=True)
    if raw["input_ids"] != rec["models"][model]["input_ids"]:
        raise ValueError("prefix offsets differ from sealed tokenization")
    offsets = raw["offset_mapping"]
    role = tuple(i for i, (a, b) in enumerate(offsets) if a < b and b > start and b <= end)
    cue = tuple(i for i, (a, b) in enumerate(offsets) if a < b and b <= start)
    literal = end + len(" Recorded value: ")
    carrier = tuple(i for i, (a, b) in enumerate(offsets) if a < b and end < b <= literal)
    return role, cue, carrier


def capture_case(backend, spec, rec, model):
    device = backend.device
    net = backend.source_model(model)
    final = rec["marked"]["complete"]["positions"][model]["token_index"]
    token_ids = rec["models"][model]["input_ids"][:final + 1]
    role, cue, carrier = source_positions(rec, model, backend.tokenizers[model])
    native, roundoff = capture_receiver(net, spec, token_ids, device)
    return {
        "ids": token_ids, "native_input": native.head_output[final].flatten().float(),
        "role": span_message(native, final, role), "role_tokens": role,
        "cue": span_message(native, final, cue) if cue else None, "cue_tokens": cue,
        "carrier": span_message(native, final, carrier), "carrier_tokens": carrier,
        "position": final, "anchor": rec["final_anchor_id"], "p_at_v_roundoff": roundoff,
    }


def analyze(backend, model, source, spec, rec, donor, same, active, scale, expected, seed):
    if rec["native_input"].shape != donor["native_input"].shape:
        raise ValueError("incompatible clean native receivers")
    read = backend.factors(model)[source.matrix][1][source.feature].float()
    clean, donor_context, same_context = [case["role"] for case in (rec, donor, same)]
    cross = content_delta(clean, donor_context)
    lexical = content_delta(clean, same_context)
    generator = torch.Generator(device=backend.device).manual_seed(seed)
    noise = torch.randn(cross.shape, generator=generator, device=backend.device)
    noise *= cross.norm() / noise.norm()
    arms = {
        "no_op": torch.zeros_like(cross),
        "remove_role": -clean[0],
        "remove_literal_carrier": -rec["carrier"][0],
        "opposite_role": cross,
        "same_role_paraphrase": lexical,
        "matched_norm": noise,
    }
    if rec["cue"] is not None:
        arms["remove_shared_cues"] = -rec["cue"][0]
    results = patch_receiver(
        backend.source_model(model), spec, rec["ids"], rec["position"], rec["native_input"],
        read, arms, backend.device,
    )
    baseline = float(rec["native_input"] @ read) * active
    for result in results.values():
        result["coefficient_delta"] = result["projection_delta"] * active
        result["normalized_signed"] = result["coefficient_delta"] * scale
    return {
        "baseline": baseline, "receiver_active": active,
        "baseline_capture_disagreement_normalized": abs(baseline - expected) * scale,
        "arms": results,
        "opposite_role_head_delta_e": (cross * read.reshape_as(cross)).sum(dim=-1).tolist(),
        "role_head_mass": clean[1].tolist(),
        "role_token_ids": [rec["ids"][i] for i in rec["role_tokens"]],
        "role_positions": rec["role_tokens"], "shared_cue_positions": rec["cue_tokens"],
        "carrier_positions": rec["carrier_tokens"], "position": rec["position"],
        "anchor": rec["anchor"], "attention_reconstruction_max_abs": rec["p_at_v_roundoff"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "prepared", "measurement", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    spec, ref = read_contract(args.config)
    prep, prep_sha = sealed(args.prepared)
    measurement, measurements_sha = sealed(args.measurement)
    if (
        measurement["preparedSha256"] != prep_sha
        or measurement["checkpointSha256"] != ref["checkpoint_manifest_sha256"]
    ):
        raise ValueError("attention follow-up mismatches the saved natural gate measurements")
    points = {
        (r["component"], r["example"]): r for r in jsonl(args.measurement / "components.jsonl")
        if r["position"] == "complete" and r["surface"] == "day_month"
    }
    groups = defaultdict(dict)
    needed = set(spec["causal_recipients"]) | {
        "warehouse/paraphrase/day_month", "calendar/paraphrase/day_month",
    }
    for r in jsonl(args.prepared / f"{measurement['split']}.jsonl"):
        e = r["example"]
        if e["condition"] in needed and (MEMBERS["gemma"][0].key, e["id"]) in points:
            groups[e["group"]][e["condition"]] = r
    args.output.mkdir()
    started = time.monotonic()
    importance, _ = _load_references(Path(ref["components"]["reference_posthoc_root"]))
    backend = V31CheckpointBackend(backend_options(ref), work_dir=args.output / "stream-state")
    out = []
    try:
        for model in MODEL_ORDER:
            source = MEMBERS[model][0]
            hook = next(s for s in backend.hook_specs(model) if s.matrix == source.matrix)
            net = backend.source_model(model)
            net.set_attn_implementation("eager")
            u = backend.factors(model)[source.matrix][0][source.feature]
            scale = float(u.float().norm()) / importance[source.matrix].sigma
            for group, recipients in groups.items():
                capture = {k: capture_case(backend, hook, r, model) for k, r in recipients.items()}
                for label in spec["causal_recipients"]:
                    e = recipients[label]["example"]
                    point = points[source.key, e["id"]]
                    opposing = "warehouse" if e["role"] == "calendar" else "calendar"
                    donor = f"{opposing}/{e['wording']}/day_month"
                    same = f"{e['role']}/paraphrase/day_month"
                    seed = int(hashlib.sha256(f"{spec['seed']}/{e['id']}/{model}".encode()).hexdigest()[:12], 16)
                    result = analyze(backend, model, source, hook, capture[label], capture[donor],
                                     capture[same], point["active"], scale, point["coefficient"], seed)
                    out.append({**result, "model": model, "component": source.key, "group": group,
                                "example": e["id"], "role": e["role"], "wording": e["wording"],
                                "donor": recipients[donor]["example"]["id"],
                                "same_role_donor": recipients[same]["example"]["id"]})
            print(model, len(out), flush=True)
    finally:
        backend.close()
    _write_jsonl(args.output / "attention.jsonl", out)
    metadata = {
        "preparedSha256": prep_sha, "dataset": prep["dataset"], "split": measurement["split"],
        "profileSha256": measurements_sha, "pilot": measurement["pilot"],
        "checkpointSha256": ref["checkpoint_manifest_sha256"], "models": prep["models"],
        "resource": {"seconds": time.monotonic() - started, "slurmJobId": os.environ.get("SLURM_JOB_ID"),
                     "peakGpuAllocatedBytes": torch.cuda.max_memory_allocated(),
                     "peakRssKiB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                     "families": len(groups), "cases": len(out)},
    }
    seal(args.output, metadata, ("attention.jsonl",))
    print(json.dumps(metadata["resource"]), flush=True)


if __name__ == "__main__":
    main()
