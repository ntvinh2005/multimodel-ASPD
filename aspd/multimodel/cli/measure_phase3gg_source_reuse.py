"""Test the historical Gemma AB source corridor during competitive retrieval."""

import argparse
import resource
import time
from collections import defaultdict
from pathlib import Path

import torch

from aspd.multimodel.cli.evaluate_phase3n_temporal import reference
from aspd.multimodel.cli.evaluate_temporal_format import jsonl, seal, sealed
from aspd.multimodel.cli.measure_phase3gg_value import native_factors_at, read_factor_matrices
from aspd.multimodel.cli.prepare_aspd_v3_induction import _write_jsonl
from aspd.multimodel.cli.prepare_aspd_v3_negation import read_contract
from aspd.multimodel.posthoc.artifacts import sha256_file, write_json
from aspd.multimodel.v3.deep_temporal import paired_bootstrap
from aspd.multimodel.v3.models import load_frozen_v3_model
from aspd.multimodel.v3.phase3n_native import matched_cases
from aspd.multimodel.v3.temporal_ab_corridor import ARMS, COMPONENTS, trace_ab
from aspd.multimodel.v3.temporal_receiver_paths import replay_receiver_layer


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "prepared", "joint", "output"):
        p.add_argument(f"--{key}", type=Path, required=True)
    args = p.parse_args()
    start = time.monotonic()
    prep, psha = sealed(args.prepared)
    joint, jsha = sealed(args.joint)
    registry, _, meta = reference(args.config)
    _, ref = read_contract(args.config)
    checkpoint = Path(ref["checkpoint"])
    if (
        prep["split"] != "gg_discovery"
        or joint["preparedSha256"] != psha
        or sha256_file(checkpoint / "manifest.json") != meta["checkpointSha256"]
    ):
        raise ValueError("wrong discovery support provenance")
    unit = load_frozen_v3_model(registry["gemma"], "cuda", local_files_only=True)
    unit.forward_model.config._attn_implementation = "eager"
    needed = defaultdict(set)
    for comp in COMPONENTS.values():
        needed[comp.matrix].add(comp.feature)
    factors = {
        m: read_factor_matrices(checkpoint, 0, "gemma", m.layer, m.matrix, sorted(indices))
        for m, indices in needed.items()
    }
    profiles = {
        (r["record"], role): r for r in jsonl(args.joint / "profiles.jsonl") for role in r["roles"]
    }
    rows = list(jsonl(args.prepared / "cohort.jsonl"))
    cases = list(matched_cases(rows, "gemma", "n1", None))
    selected = ["remove_B", "restore_A", "restore_L19", "restore_L22_V", "learned", "random"]
    result = []
    for index, (family, fmt, _, a, b) in enumerate(cases):
        if index == 4:
            print(
                "2-family source benchmark",
                time.monotonic() - start,
                torch.cuda.max_memory_reserved(),
                flush=True,
            )
        for record in (a, b):
            n = record["native"]["gemma"]
            q = n["receiver"]
            for slot in (0, 1):
                role = f"source.{slot}.value"
                prof = profiles[record["id"], role]
                active = {
                    k: str(c.feature) in prof["gates"][c.gate.site] for k, c in COMPONENTS.items()
                }
                source = n["spans"][role]["indices"][-1]
                r = {
                    "family": family,
                    "format": fmt,
                    "record": record["id"],
                    "anchor": prof["anchor"],
                    "selected": slot == record["source_slot"],
                    "source": source,
                    "query": q,
                    "active": active,
                }
                if not active["B"]:
                    result.append(r)
                    continue
                values, _ = trace_ab(
                    unit.forward_model,
                    {"ids": n["ids"], "source": [source], "positions": {"query": q}},
                    factors,
                    active,
                    61036 + index,
                )
                trace, _, _ = native_factors_at(unit, n["ids"], 22, source)
                probability = trace.weights[1, q, source].float()
                v = values["value"].to(probability.device)[:, 0].float()
                changes = [probability * (v[ARMS.index(arm)] - v[0]) for arm in selected]
                zeros = torch.zeros_like(changes[0])
                replay = replay_receiver_layer(
                    unit, n["ids"], 22, 1, q, [zeros, *changes], device="cuda", use_deltas=True
                )
                m = replay["mlp_write_before"]
                if not torch.equal(m[0], m[1]):
                    raise ValueError("receiver identity arm drifted")
                head = replay["receiver_input_after"][
                    :, trace.values.shape[-1] : 2 * trace.values.shape[-1]
                ]
                r.update(
                    weight=float(probability),
                    floor=float((head[0] - trace.head_output[q, 1]).norm()),
                    A_coefficient_clean=float(values["A"][0, 1]),
                    A_coefficient_removed=float(values["A"][ARMS.index("remove_B"), 1]),
                    arms={
                        name: {
                            "head_l2": float((head[i + 2] - head[0]).norm()),
                            "mlp_l2": float((m[i + 2] - m[0]).norm()),
                        }
                        for i, name in enumerate(selected)
                    },
                )
                result.append(r)
    summary = {}
    for selected_source in (True, False):
        block = [r for r in result if r["selected"] is selected_source and "arms" in r]
        d = {
            "complete_rows": len(block),
            "learned_active_rows": sum(r["active"]["C"] for r in block),
        }
        for k in selected:
            d[k] = paired_bootstrap((r["family"], r["arms"][k]["head_l2"]) for r in block)
        d["resolved_above_10x"] = sum(
            r["arms"]["remove_B"]["head_l2"] > 10 * r["floor"] for r in block
        )
        summary[str(selected_source).lower()] = d
    args.output.mkdir(exist_ok=False)
    _write_jsonl(args.output / "replays.jsonl", result)
    write_json(args.output / "summary.json", summary)
    seal(
        args.output,
        {
            "split": "gg_discovery",
            "preparedSha256": psha,
            "jointSha256": jsha,
            "checkpointSha256": meta["checkpointSha256"],
            "sourceCorridorGit": "91d6501c598d5377e0161d392b51b830af76a4b6",
            "seconds": time.monotonic() - start,
            "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(),
            "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        },
        ["replays.jsonl", "summary.json"],
    )


if __name__ == "__main__":
    main()
