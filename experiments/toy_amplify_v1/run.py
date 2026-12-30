"""Execute the frozen native audit, discovery screen, and paired confirmation."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.toy_completion_v1.audit import sha256
from experiments.toy_completion_v1.cases import excluded_input_ids
from experiments.toy_completion_v1.core import frozen_gates
from experiments.toy_complex_v1.cases import CONTEXTS
from experiments.toy_complex_v1.run import load_setup
from experiments.toy_cross_model_v1.selection import archive
from experiments.toy_distributed_v1.run import load_json
from experiments.toy_m4_circuit_v1.common import write

from .cases import STRATA, sample_strata, targets
from .edit import apply, candidate_budget, factors, gate_matched
from .metrics import holm, native_report, paired

STUDY = Path("experiments/toy_amplify_v1")
LADDER = Path("experiments/toy_complex_v1/results")
ALPHAS = (0.5, 1.0, 1.25, 1.5, 2.0)
BATCH = 256
ANCHORS = (4, 10)
MODELS = tuple(range(1, 11))
ARMS = ("shared", "candidate", "random_matched")


def prior():
    seen, hashes, _, _ = archive()
    files = (
        Path("experiments/toy_cross_model_v1/results/raw/inputs.json.gz"),
        LADDER / "ladder/result.json.gz",
        LADDER / "coverage.csv",
    )
    for p in files:
        hashes[str(p)] = sha256(p)
    seen.update(excluded_input_ids(load_json(files[0])))
    ladder = load_json(files[1])
    with files[2].open() as handle:
        retention = {int(r["model"]): float(r["retention"]) for r in csv.DictReader(handle)}
    evidence = {}
    for m in MODELS:

        def passes(name, model=m):
            rows = [r for r in ladder["rows"] if r["model"] == model and r["context"] == name]
            return len(rows) == 2 and all(r["passes"] for r in rows)

        groups = {}
        for name, family in (("three", "chain"), ("local", "local")):
            path = ladder["plans"].get(f"M{m}:{family}", {})
            digit, chain = CONTEXTS[name]
            sender_token = 11 - (digit - chain - 1)
            groups[name] = [[*n, sender_token] for n in path.get("source", [])]
        evidence[m] = dict(
            three_pass=passes("three"),
            local_pass=passes("local"),
            retained=retention[m],
            shared=groups["three"],
            candidate=groups["local"],
        )
    return seen, hashes, evidence


def corpus(data, n, split, seed, seen):
    sampled = sample_strata(data, n, split, seed, seen)
    operands = torch.cat(list(sampled.values()))
    tokenized = data.tokens(*operands.unbind(-1))
    truth, prop, units = targets(data, operands)
    return dict(
        tokens=tokenized,
        operands=operands.numpy().astype(np.uint8),
        truth=truth.numpy().astype(np.uint8),
        prop=prop.numpy(),
        units=units.numpy(),
        category=np.repeat(np.arange(len(STRATA)), n),
    )


def predict(logits):
    return logits[:, 12:18].argmax(-1).cpu().numpy().astype(np.uint8)


def native(tap, tokens):
    return np.concatenate([predict(tap.run(x)[0]) for x in tokens.split(BATCH)])


def metrics(pred, case, mask):
    return native_report(pred[mask], case["truth"][mask], case["prop"][mask], case["units"][mask])


def audit(world, case, models):
    outputs, scores = {}, {}
    region = {s: case["category"] == i for i, s in enumerate(STRATA)}
    region.update(carry=case["category"] != 0, all=case["category"] >= 0)
    for m in models:
        p = native(world.taps[m], case["tokens"])
        outputs[m] = p
        scores[m] = {key: metrics(p, case, mask) for key, mask in region.items()}
        print("native", m, {k: v["errors"] for k, v in scores[m].items() if k != "all"}, flush=True)
    return outputs, scores


@torch.no_grad()
def anchor_gates(world, encoder, source_models, tokens, positions):
    """Evaluate the original frozen threshold only at the needed token anchors."""
    rt, _, _, _ = world.states(tokens, source_models)
    batch, width = tokens.shape
    result = {}
    for site, at in positions.items():
        requirements = {
            model: rt[model][site].reshape(batch, width, -1)[:, at].reshape(batch * len(at), -1)
            for model in source_models
        }
        gates = (encoder[site].code(requirements) > 0).reshape(batch, len(at), -1)
        result.update({(site, token): gates[:, i] for i, token in enumerate(at)})
    return result


def support(world, enc, state, case, evidence):
    slots = defaultdict(set)
    for model, groups in evidence.items():
        for name in ("shared", "candidate"):
            for _, matrix, _, token in groups[name]:
                slots[world.taps[model].site_of[matrix]].add(token)
    positions = {site: sorted(tokens) for site, tokens in slots.items()}
    kept = defaultdict(list)
    batches = case["tokens"].split(BATCH)
    for index, x in enumerate(batches):
        anchored = anchor_gates(world, enc, state["S0"], x, positions)
        if index == 0:
            full = frozen_gates(world, enc, state["S0"], x)
            assert all(
                torch.equal(mask, full[site][:, token]) for (site, token), mask in anchored.items()
            )
            print("Anchor support equals full-site support on the first batch", flush=True)
        for location, mask in anchored.items():
            kept[location].append(mask.clone())
        if (index + 1) % 8 == 0 or index + 1 == len(batches):
            print("clean gate batches", index + 1, "/", len(batches), flush=True)
    return {location: torch.cat(masks) for location, masks in kept.items()}


def budget_energy(writes, n):
    return sum((v.numpy() ** 2 for v in writes.values()), np.zeros(n, dtype=np.float32))


def run_arms(tap, comps, case, gates, groups, baseline, *, choices=None):
    ready = {k: factors(tap, comps, v) for k, v in groups.items() if v}
    raw, costs = defaultdict(list), defaultdict(list)
    n = len(case["tokens"])
    for start in range(0, n, BATCH):
        x = case["tokens"][start : start + BATCH]
        g = {k: v[start : start + len(x)] for k, v in gates.items()}
        base = tap.run(x)[0]
        unchanged, writes = apply(tap, x, g, ready["shared"], 1.0)
        if (
            not torch.equal(base, unchanged)
            or writes
            or not np.array_equal(predict(base), baseline[start : start + len(x)])
        ):
            raise ValueError(f"Alpha one disagrees with native logits or predictions for M{tap.n}")
        shared_alphas = ALPHAS if choices is None else (choices["shared"],)
        for alpha in shared_alphas:
            full, budget = apply(tap, x, g, ready["shared"], alpha)
            result, sized = apply(tap, x, g, ready["random_matched"], alpha, budgets=budget)
            for arm, z, m in (("shared", full, budget), ("random_matched", result, sized)):
                name = f"{arm}@{alpha}" if choices is None else arm
                raw[name].append(predict(z))
                costs[name].append(budget_energy(m, len(x)))
            if choices is not None and "candidate" in ready:
                target = candidate_budget(tap, x, g, ready["candidate"], budget)
                adjusted, paid = apply(tap, x, g, ready["candidate"], alpha, budgets=target)
                raw["candidate_matched"].append(predict(adjusted))
                costs["candidate_matched"].append(budget_energy(paid, len(x)))
        if "candidate" in ready:
            for alpha in ALPHAS if choices is None else (choices["candidate"],):
                z, paid = apply(tap, x, g, ready["candidate"], alpha)
                name = f"candidate@{alpha}" if choices is None else "candidate"
                raw[name].append(predict(z))
                costs[name].append(budget_energy(paid, len(x)))
    return (
        {k: np.concatenate(v) for k, v in raw.items()},
        {k: np.concatenate(v) for k, v in costs.items()},
    )


def save_arrays(path, arrays):
    np.savez_compressed(path, **arrays)
    return sha256(path)


def choices_from(screen, case):
    by_strength = {}
    carry_mask = case["category"] != 0
    for key, prediction in screen.items():
        arm, alpha = key.split("@")
        alpha = float(alpha)
        current = by_strength.setdefault(arm, [])
        row = {
            str(name): metrics(prediction, case, case["category"] == i)
            for i, name in enumerate(STRATA)
        }
        current.append(dict(alpha=alpha, carry=metrics(prediction, case, carry_mask), strata=row))
    choice = {}
    for arm in ("shared", "candidate"):
        if arm in by_strength:
            best = max(
                [r for r in by_strength[arm] if r["alpha"] > 1.0],
                key=lambda v: (-v["carry"]["errors"], -v["alpha"]),
            )
            choice[arm] = best["alpha"]
    return choice, by_strength


def realized_match(reference, treatment):
    used = reference > 1e-14
    ratio = np.sqrt(treatment[used] / reference[used])
    return dict(
        reference_rms=float(np.sqrt(reference.mean())),
        control_rms=float(np.sqrt(treatment.mean())),
        reference_nonzero=int(used.sum()),
        both_nonzero=int((used & (treatment > 1e-14)).sum()),
        within_1pct=int((np.abs(ratio - 1) <= 0.01).sum()),
        median_ratio=float(np.median(ratio)) if len(ratio) else None,
    )


def confirmation_rows(raw, costs, base, case):
    data = [case[k] for k in ("truth", "prop", "units", "category")]
    results = {}
    for i, key in enumerate((*STRATA, "carry", "all")):
        mask = (
            case["category"] == i
            if i < len(STRATA)
            else case["category"] != 0
            if key == "carry"
            else case["category"] >= 0
        )
        selected = [v[mask] for v in data]
        baseline = base[mask]
        table = {k: paired(p[mask], baseline, baseline, *selected) for k, p in raw.items()}
        for arm in ("random_matched", "candidate_matched"):
            if arm in raw:
                table[f"shared_vs_{arm}"] = paired(
                    raw["shared"][mask], baseline, raw[arm][mask], *selected
                )
                table[arm]["budget_match"] = realized_match(costs["shared"][mask], costs[arm][mask])
        results[key] = table
    return results


def early_inventory(base):
    entries = []
    for name in ("nat_v1", "smoke", "smoke_v2", "_probe/mps"):
        p = base / "runs" / name
        if not p.exists():
            continue
        population = p / "population.json"
        files = sorted(p.glob("model_*.pt"))
        steps = (
            sorted({v.get("steps") for v in load_json(population).values() if "steps" in v})
            if population.exists()
            else []
        )
        entries.append(
            dict(
                directory=name,
                source_files=[f.name for f in files],
                configured_steps=steps,
                population_sha256=sha256(population) if population.exists() else None,
                matched_seed2_weights=name == "nat_v1",
            )
        )
    return entries


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(2)
    world, enc, state, comps, _, _, _, manifest = load_setup(a)
    seen, prior_hashes, evidence = prior()
    import data

    n, held = (8, 8) if a.smoke else (1024, 2048)
    models = ANCHORS if a.smoke else MODELS
    a.out.mkdir(parents=True, exist_ok=False)
    discovery = corpus(data, n, "discovery", 72199031 if not a.smoke else 11123, seen)
    baseline, d_audit = audit(world, discovery, models)
    inventory = early_inventory(a.archive)
    write(a.out / "native_discovery.json", dict(models=d_audit, source_inventory=inventory))
    selected = {
        m: evidence[m]
        for m in models
        if evidence[m]["three_pass"]
        and evidence[m]["retained"] >= 0.95
        and (d_audit[m]["carry"]["errors"] >= 20 or m in ANCHORS)
    }
    assert set(ANCHORS) <= selected.keys()
    group_names = ("shared", "candidate")
    interests = {m: {k: r[k] for k in group_names} for m, r in selected.items()}
    d_gate = support(world, enc, state, discovery, interests)
    frequency = {k: v.float().mean(0) for k, v in d_gate.items()}
    prepared = {}
    d_hashes = {}
    d_hashes["discovery_arrays.npz"] = save_arrays(
        a.out / "discovery_arrays.npz",
        {k: v for k, v in discovery.items() if k != "tokens"}
        | {f"native_M{m}": v for m, v in baseline.items()},
    )
    for m, groups in interests.items():
        random, receipt = gate_matched(
            groups["shared"], groups["candidate"], frequency, world.taps[m], 451771 + m
        )
        groups["random_matched"] = random
        predictions, costs = run_arms(world.taps[m], comps, discovery, d_gate, groups, baseline[m])
        chose, scores = choices_from(predictions, discovery)
        filename = f"M{m}_discovery.npz"
        d_hashes[filename] = save_arrays(
            a.out / filename, predictions | {f"energy_{k}": v for k, v in costs.items()}
        )
        prepared[m] = dict(
            groups=groups,
            choices=chose,
            frequency_match=receipt,
            discovery=scores,
            native_carry_errors=d_audit[m]["carry"]["errors"],
            local_causal_pass=evidence[m]["local_pass"],
        )
        print(
            "screen",
            m,
            chose,
            {k: [(r["alpha"], r["carry"]["errors"]) for r in v] for k, v in scores.items()},
            flush=True,
        )
    plan = a.out / "plan.json"
    write(
        plan,
        dict(
            models=prepared,
            prior_archive_sha256=prior_hashes,
            discovery_sha256=d_hashes,
            protocol_sha256=sha256(STUDY / "PROTOCOL.md"),
            native_carry_threshold=20,
        ),
    )
    plan.chmod(0o444)

    confirm = corpus(data, held, "confirmation", 2441381 if not a.smoke else 15424, seen)
    baseline, held_audit = audit(world, confirm, models)
    held_hashes = {
        "confirmation_arrays.npz": save_arrays(
            a.out / "confirmation_arrays.npz",
            {k: v for k, v in confirm.items() if k != "tokens"}
            | {f"native_M{m}": v for m, v in baseline.items()},
        )
    }
    h_gate = support(world, enc, state, confirm, interests)
    comparisons, adjust = {}, []
    for m, row in prepared.items():
        raw, costs = run_arms(
            world.taps[m],
            comps,
            confirm,
            h_gate,
            row["groups"],
            baseline[m],
            choices=row["choices"],
        )
        name = f"M{m}_confirmation.npz"
        held_hashes[name] = save_arrays(
            a.out / name, raw | {f"energy_{k}": v for k, v in costs.items()}
        )
        results = confirmation_rows(raw, costs, baseline[m], confirm)
        comparisons[m] = results
        for key in ("shared", "shared_vs_random_matched", "shared_vs_candidate_matched"):
            if key in results["carry"]:
                adjust.append(results["carry"][key])
        print(
            "confirmed",
            m,
            [
                (k, r["corrected"], r["corrupted"], round(r["difference"]["exact"], 5))
                for k, r in results["carry"].items()
            ],
            flush=True,
        )
    holm(adjust)
    manifest.update(
        smoke=a.smoke,
        experiment_protocol_sha256=sha256(STUDY / "PROTOCOL.md"),
        plan_sha256=sha256(plan),
        confirmation_sha256=held_hashes,
        n_discovery=n,
        n_confirmation=held,
        alpha_one_exact=True,
    )
    write(
        a.out / "result.json",
        dict(
            manifest=manifest,
            evidence=evidence,
            source_inventory=inventory,
            selected=list(selected),
            native_discovery=d_audit,
            native_confirmation=held_audit,
            comparisons=comparisons,
        ),
    )


if __name__ == "__main__":
    main()
