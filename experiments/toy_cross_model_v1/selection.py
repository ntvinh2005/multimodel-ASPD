"""Bounded, archive-seeded selection of cross-model arithmetic role groups."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.toy_completion_v1.audit import sha256
from experiments.toy_completion_v1.cases import excluded_input_ids
from experiments.toy_completion_v1.core import context_parents, matrix_stage
from experiments.toy_distributed_v1.run import load_json
from experiments.toy_m4_decisive_v1.run import past
from experiments.toy_mechanism_v1.edits import quick, source_tests, view
from experiments.toy_split_carry_v1.local import generation, propagation

MODELS = (1, 2, 3, 5, 6, 10)
DIGITS = (2, 3, 4, 5)
STUDY = Path("experiments/toy_cross_model_v1")
ROOT = Path("experiments/toy_mechanism_v1/results")
LADDER = Path("experiments/toy_complex_v1/results")


def archive():
    seen, hashes, _, _, _ = past()
    files = [
        Path("experiments/toy_m4_decisive_v1/results/raw/inputs.json.gz"),
        ROOT / "discovery/plan.json.gz",
        LADDER / "relay/plan.json.gz",
        LADDER / "coverage.csv",
    ]
    for path in files:
        hashes[str(path)] = sha256(path)
    seen.update(excluded_input_ids(load_json(files[0])))
    return seen, hashes, load_json(files[1])["plans"], load_json(files[2])["plans"]


def distinct(*groups):
    return [list(n) for n in dict.fromkeys(tuple(x) for group in groups for x in group)]


def options(*groups):
    result = []
    for group in groups:
        if group and group not in result:
            result.append(group)
    return result


def choose_source(cubes, original):
    def score(group):
        floors = []
        for cube in cubes.values():
            for row in source_tests(cube, group, original["receiver"]).values():
                margins = [
                    row["transfer"] - 0.1 * row["native"],
                    row["mediated"] - 0.2 * row["transfer"],
                    row["replay"],
                    *[
                        0.25 * row["transfer"] - np.abs(row[k])
                        for k in ("identity", "sum", "gate_only")
                    ],
                    *[0.25 * row[f"matched_on{off}"] - np.abs(row[f"off{off}"]) for off in (8, 10)],
                ]
                floors.extend(float(x.mean()) for x in margins)
        return min(floors)

    ranked = [dict(group=g, score=score(g)) for g in options(original["A"], original["source"])]
    return max(ranked, key=lambda x: x["score"])["group"], ranked


def relay_group(cube, old, relays, model):
    if old["relay"]:
        return old["relay"], "validated historical relay"
    relay = relays.get(str(model), {}).get("mid", [])
    if relay:
        return [[*n, 12] for n in relay], "historical candidate relay"
    layer = old["receiver"][0][0]
    pinned = sorted(
        {
            (n[1], n[2])
            for p in relays.values()
            for n in p["mid"]
            if n[1] in ("gate_proj", "up_proj")
        }
    )
    low, high = view(cube, "c0s9"), view(cube, "c1s9")
    scored = []
    for matrix, feature in pinned:
        site = low.tap.site_of[matrix]
        gate = low.gates["ER"][site][:, 12, feature] & high.gates["ER"][site][:, 12, feature]
        reads = (
            low.get_reads((layer, matrix), "ER")[:, 12, feature]
            - high.get_reads((layer, matrix), "ER")[:, 12, feature]
        )
        scored.append((float((gate * reads).abs().mean()), (layer, matrix, feature, 12)))
    result = [list(n) for s, n in sorted(scored, key=lambda p: (-p[0], p[1]))[:6] if s > 0]
    return result, "six-slot candidate from archived peer relay IDs"


def transit_candidates(path, digit):
    point = path["positions"][str(digit)]
    original = point["local"]["group"]
    local_tokens = {5 - digit, 11 - digit}
    ranked = [r["source"] for r in point["ranked_edges"] if r["source"][3] in local_tokens]
    pool = distinct(original, *(p["group"] for p in point["candidates"]), ranked)
    layer = path["receiver"][0][0]
    at_e = 11 - digit
    keys = [n for n in pool if n[:2] == [layer, "k_proj"] and n[3] == at_e][:6]
    values = [n for n in pool if n[:2] == [layer, "v_proj"] and n[3] == at_e][:8]
    nonkey = [n for n in original if n[1] != "k_proj"]
    if not nonkey:
        nonkey = [n for n in pool if n[1] != "k_proj"][:12]
    extension = distinct(nonkey, values)[:18]
    return original, keys, options(original, keys), options(nonkey, values, extension)


def nominate(cube, path, p_group, g_group, combine):
    """One Equation-27 edge per role in its prespecified representative state."""
    requests = [
        ("source_to_receiver", "c0s9", path["A"], path["receiver"]),
        ("propagate_to_receiver", "c1s9", p_group, path["receiver"]),
        ("generate_to_receiver", "c0s10", g_group, path["receiver"]),
        ("combine_to_receiver", "c1s8", combine, path["receiver"]),
        ("receiver_to_mlp", "c1s9", path["receiver"], path["relay"]),
    ]
    proposals, cache = [], {}
    for role, state, nodes, targets in requests:
        if not nodes or not targets:
            continue
        arm = view(cube, state)
        effects = []
        for target in targets[:2]:
            dest = tuple(target[:2])
            key = (state, tuple(target))
            if key not in cache:
                cache[key] = context_parents(
                    arm.tap,
                    arm.comps,
                    arm.gates["ER"],
                    dest,
                    target[2],
                    arm.tokens["ER"],
                    target[3],
                )
            for source in nodes:
                matrix = tuple(source[:2])
                if (
                    matrix not in cache[key]
                    or source[3] > target[3]
                    or matrix_stage(matrix) >= matrix_stage(dest)
                ):
                    continue
                vector = cache[key][matrix][:, source[3], source[2]]
                effects.append(
                    dict(
                        role=role,
                        state=state,
                        source=source,
                        target=target,
                        rank=float(vector.abs().mean()),
                    )
                )
        if effects:
            proposals.append(max(effects, key=lambda v: v["rank"]))
    return proposals


def select(cube, path, digit, association):
    archived, keys, prop, gens = transit_candidates(path, digit)
    scores = defaultdict(list)
    for group in prop:
        bounds = []
        for off in (8, 10):
            v, _ = propagation(cube, group, off, path["receiver"], association)
            x = v["suppressed"]
            bounds += [
                x - 0.10 * v["native"],
                0.25 * x - np.abs(v["residual"]),
                0.25 * x - np.abs(v["same_sum"]),
                0.25 * x - np.abs(v["gate_only"]),
                v["reverse"],
                v["blocked"] - 0.20 * x,
                v["replay"],
                x - v["irrelevance"],
                x - v["learned"],
                x - v["norm"],
            ]
        scores["propagate"].append(dict(group=group, score=min(float(q.mean()) for q in bounds)))
    p = max(scores["propagate"], key=lambda x: x["score"])["group"]
    for group in gens:
        v, _ = generation(cube, keys, group, path)
        score = min(v["generate_increment"].mean(), 2 * v["lesion_loss"].mean(), v["joint"].mean())
        scores["generate"].append(dict(group=group, score=float(score)))
    g = max(scores["generate"], key=lambda x: x["score"])["group"] if gens else []
    for group in options(archived, distinct(p, g)):
        scores["combine"].append(
            dict(
                group=group, score=float(min(quick(cube, path["A"], group, off) for off in (8, 10)))
            )
        )
    c = max(scores["combine"], key=lambda x: x["score"])["group"]
    return dict(
        propagate=p,
        generate=g,
        fixed_generate_keys=keys,
        combine=c,
        edges=nominate(cube, path, p, g, c),
        scores=dict(scores),
    )
