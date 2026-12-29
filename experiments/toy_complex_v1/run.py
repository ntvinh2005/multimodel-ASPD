"""Discover and confirm a complexity ladder on the existing nat_v1 seed 2."""
from __future__ import annotations

import argparse
import gzip
import hashlib
from pathlib import Path

import numpy as np
import torch

from experiments.toy_completion_v1.audit import git_sha, sha256, write_json
from experiments.toy_completion_v1.cases import excluded_input_ids
from experiments.toy_completion_v1.core import legacy_modules
from experiments.toy_distributed_v1.intervene import Arm
from experiments.toy_distributed_v1.run import freeze_inputs, load_json
from experiments.toy_shared_v1.run import (
    downstream_nominees,
    eq27_candidates,
    finite_edges,
    statistics,
    supplies,
    twins,
)

from .cases import CONTEXTS, make_case

CHECKPOINT = "44adc9830ea03cef1271f8af8929b08c9abeca213263769993b607a984ae9e73"
MODEL_ORDER = (1, 2, 4, 5, 3, 6, 10, 7, 8, 9)
FAMILIES = {
    "local": "local",
    "conditional": "transit",
    "two": "transit",
    "three": "chain",
    "four": "chain",
}
DISCOVERY = {"local": (4, 0), "transit": (4, 1), "chain": (6, 4)}
STUDY_PATH = Path("experiments/toy_complex_v1")
SEED_ROOT = Path("experiments/toy_distributed_v1/results/replication_complete")
SHARED = Path("experiments/toy_shared_v1/results")


def plan_key(model, family):
    return f"M{model}:{family}"


def input_files():
    for name in ("toy_completion_v1", "toy_distributed_v1", "toy_shared_v1"):
        for path in sorted(Path("experiments", name, "results").rglob("*")):
            if path.name.removesuffix(".gz") in ("inputs.json", "input_cases.json", "discovery_cases.json"):
                yield path


def exclusions():
    seen, sources = set(), {}
    for path in input_files():
        try:
            seen.update(excluded_input_ids(load_json(path)))
        except (TypeError, KeyError):
            continue
        sources[str(path)] = sha256(path)
    return seen, sources


def serial(case):
    return {key: value.tolist() if isinstance(value, torch.Tensor) else value for key, value in case.items()}


def make_study_cases(data, contexts, count, split, seen):
    base = 810207 if split == "discovery" else 820307
    rows = {}
    for index, (name, (digit, chain)) in enumerate(contexts.items()):
        for off in (8, 10):
            case = make_case(data, count, digit, chain, off, split, base + 1000 * index + off, seen)
            rows[name, off] = case
            seen.update(i for ids in case["input_ids"] for i in ids)
    return rows


def make_arms(world, enc, state, data, case):
    digit = case["digit"]
    on = {k: case[k] for k in ("D", "ER", "EC", "ES")}
    off = {"D": case["BD"], **{f"E{k}": case[f"O{k}"] for k in ("R", "C", "S")}}
    answer = data.labels(on["D"], on["ER"], "sum")[:, digit]
    alternate = data.labels(on["D"], on["EC"], "sum")[:, digit]
    # The blocker is below the readout digit. It changes only the incoming carry.
    return freeze_inputs(world, enc, state, [(on, answer, alternate), (off, answer, alternate)], digit, data)


def hypotheses(arms, archive, baseline, token):
    proposals = []
    if baseline:
        proposals.append(dict(source=baseline["source"], sink=baseline["sink"], edges=baseline["edges"],
                              origin="seed2_shared"))
    for sink in downstream_nominees(archive):
        if not sink:
            continue
        sender, edges = eq27_candidates(*arms[0], sink, token, 24)
        for count in sorted({len(sender), min(12, len(sender))} - {0}):
            nodes = sender[:count]
            proposals.append(dict(source=nodes, sink=sink, edges=[e for e in edges if e["source"] in nodes],
                                  origin="seed2_archived_roots"))
    return proposals


def choose(arms, archive, baseline, token):
    proposals = hypotheses(arms, archive, baseline, token)
    if not proposals:
        return dict(status="NO_ELIGIBLE_EDGE", proposals=[])
    for plan in proposals:
        scores = []
        for pair in arms:
            effects, _ = twins(*pair, plan, token)
            on, off = effects["pass"], effects["off"]
            scores.append(float(min(
                (on["swap"] - np.abs(off["swap"])).mean(),
                3 * (on["mediated"] - np.abs(off["mediated"])).mean(),
                2 * (on["replay"] - np.abs(off["replay"])).mean(),
            )))
        plan.update(score=min(scores), discovery_scores=scores)
    best = max(proposals, key=lambda p: p["score"])
    return {**best, "proposals": [{k:v for k,v in p.items() if k != "edges"} for p in proposals]}


def blocker_effects(raw, positions):
    result = {}
    block = np.asarray(positions)
    for position in sorted(set(positions)):
        mask = block == position
        row = {}
        for name in ("swap", "mediated", "replay"):
            value = raw["pass"][name][mask] - raw["off"][name][mask]
            rng = np.random.default_rng(42016 + position)
            boots = rng.choice(value, (4000, len(value))).mean(axis=1)
            row[name] = dict(mean=float(value.mean()), ci95=np.quantile(boots, [.025, .975]).tolist())
        result[str(position)] = dict(n=int(mask.sum()), effects=row)
    return result


def load_setup(args):
    compiled = load_json(SEED_ROOT / "completion.json")
    checkpoint = Path(next(r["checkpoint"] for r in compiled["seed_jobs"] if r["seed"] == 2))
    assert sha256(checkpoint) == CHECKPOINT
    inherited = load_json(SHARED / "confirmation/result.json.gz")
    discovery = load_json(SHARED / "discovery/plan.json.gz")
    assert discovery["plans"] == inherited["plans"]
    audit = load_json(Path("experiments/toy_completion_v1/results/phase0/audit.json"))
    code = args.archive / "code"
    population = args.archive / "runs/nat_v1"
    for model in audit["source_models"]:
        assert sha256(population / Path(model["path"]).name) == model["sha256"]
    for file in ("data.py", "pipeline.py"):
        assert sha256(code / file) == audit["inputs"][f"code/{file}"]["sha256"]
    _, evaluate = legacy_modules(code)
    state, world, encoder, _, components = evaluate.load_state(str(population), str(checkpoint), torch.device("cpu"))
    assert state["args"]["seed"] == 2 and state["args"]["gate_mode"] == "shared"
    archives, associations, digests = {}, {}, {}
    for name in ("one_step_carry", "carry_propagation"):
        root = SEED_ROOT / "seed2/functional_replication" / name
        for filename in ("plan.json", "candidate_discovery.json"):
            path = root / (filename + ".gz")
            source = gzip.decompress(path.read_bytes())
            key = f"seed2/functional_replication/{name}/{filename}"
            assert hashlib.sha256(source).hexdigest() == compiled["source_sha256"][key]
            digests[str(path)] = sha256(path)
        archives[name] = load_json(root / "plan.json.gz")
        candidate = load_json(root / "candidate_discovery.json.gz")
        associations[name] = candidate["selection"]["gate_function_associations"][name]
    manifest = dict(commit=git_sha(), checkpoint=str(checkpoint), checkpoint_sha256=CHECKPOINT, seed=2,
                    protocol_sha256=sha256(STUDY_PATH / "PROTOCOL.md"), device="cpu", torch=torch.__version__,
                    all_source_models=audit["source_models"], archive_code=audit["inputs"],
                    prior_sha256={**digests, str(SHARED / "confirmation/result.json.gz"):
                                  sha256(SHARED / "confirmation/result.json.gz")})
    return world, encoder, state, components, archives, associations, inherited["plans"], manifest


def measure(pair, plan, case, token, association, context, out):
    raw, controls = twins(*pair, plan, token, association, case["recipient_bit"].numpy(), case["off_sum"])
    evidence = statistics(raw, case["recipient_bit"].numpy())
    row = dict(model=pair[0].tap.n, context=context, digit=case["digit"], chain=case["chain"], off_sum=case["off_sum"],
               anchors=dict(source_token=token, receiver_token=pair[0].q), evidence=evidence, controls=controls,
               finite_edges=finite_edges(pair, plan, token),
               blocker_positions=blocker_effects(raw, case["blocker_position"]))
    positions = row["blocker_positions"]
    required_positions = {str(k) for k in range(case["digit"] - case["chain"], case["digit"])}
    row["each_transit_test_passed"] = case["chain"] < 3 or (
        set(positions) == required_positions
        and all(v["effects"]["swap"]["ci95"][0] > 0 for v in positions.values()))
    row["passes"] = evidence["validated"] and row["each_transit_test_passed"]
    path = out / f"M{row['model']}_{context}_off{case['off_sum']}.json"
    write_json(path, {**row, "raw": {label: {k: v.tolist() for k, v in r.items()} for label,r in raw.items()}})
    return {**row, "raw_file": path.name, "raw_sha256": sha256(path)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--plan", type=Path)
    p.add_argument("--plan-sha")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.plan and (not args.plan_sha or sha256(args.plan) != args.plan_sha):
        raise SystemExit("confirmation requires the sealed plan and its SHA256")
    torch.set_num_threads(2)
    args.out.mkdir(parents=True, exist_ok=False)
    world, encoder, state, components, archives, associations, previous, manifest = load_setup(args)
    import data

    seen, sources = exclusions()
    frozen = load_json(args.plan) if args.plan else None
    if frozen:
        for key in ("seed", "checkpoint_sha256", "protocol_sha256", "prior_sha256"):
            assert frozen["manifest"][key] == manifest[key]
        prior_inputs = args.plan.with_name("inputs.json")
        assert sha256(prior_inputs) == frozen["manifest"]["inputs_sha256"]
        seen.update(excluded_input_ids(load_json(prior_inputs)))
    smoke_contexts = {"four": CONTEXTS["four"]} if frozen else {"chain": DISCOVERY["chain"]}
    contexts = smoke_contexts if args.smoke else (CONTEXTS if frozen else DISCOVERY)
    count = 8 if args.smoke else (96 if frozen else 48)
    cases = make_study_cases(data, contexts, count, "confirmation" if frozen else "discovery", seen)
    input_file = args.out / "inputs.json"
    write_json(input_file, [dict(context=ctx, **serial(c)) for (ctx, _), c in cases.items()])
    manifest.update(inputs_sha256=sha256(input_file), plan_sha256=args.plan_sha, input_exclusion_sources=sources,
                    smoke=args.smoke, tuples_per_context=count)
    if frozen:
        assert frozen["manifest"]["smoke"] == args.smoke
    encoded = {key: make_arms(world, encoder, state, data, case) for key, case in cases.items()}
    results, plans = [], {}
    for model in ((10,) if args.smoke else MODEL_ORDER):
        for context in contexts:
            family = FAMILIES[context] if frozen else context
            kind = "one_step_carry" if family == "local" else "carry_propagation"
            key = plan_key(model, family)
            bundles = [[Arm(world.taps[model], components, *arm) for arm in encoded[context, off]] for off in (8, 10)]
            token = supplies(data, cases[context, 8])[0]
            if not frozen:
                baseline = previous.get(f"2:M{model}") if family != "local" else None
                plans[key] = choose(bundles, archives[kind][str(model)], baseline, token)
                print("discovery", key, plans[key].get("score"), flush=True)
                continue
            plan = frozen["plans"][key]
            for off, pair in zip((8, 10), bundles, strict=True):
                if "source" not in plan:
                    row = dict(model=model, context=context, off_sum=off, status=plan["status"])
                else:
                    row = measure(pair, plan, cases[context, off], token, associations[kind], context, args.out)
                results.append(row)
                print("confirmation", model, context, off, row.get("passes"), flush=True)
    if frozen:
        write_json(args.out / "result.json", dict(manifest=manifest, rows=results, plans=frozen["plans"]))
    else:
        path = args.out / "plan.json"
        write_json(path, dict(manifest=manifest, plans=plans))
        path.chmod(0o444)


if __name__ == "__main__":
    main()
