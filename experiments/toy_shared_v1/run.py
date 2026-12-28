"""Trace and validate source-to-answer carry paths on fixed ASPD checkpoints."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import os
from pathlib import Path

import numpy as np
import torch

from experiments.toy_completion_v1.audit import git_sha, sha256, write_json
from experiments.toy_completion_v1.cases import excluded_input_ids
from experiments.toy_completion_v1.core import (
    context_parents,
    legacy_modules,
    matrix_stage,
    sequence_edge,
)
from experiments.toy_distributed_v1.intervene import Arm, by_matrix
from experiments.toy_distributed_v1.run import freeze_inputs, load_json

from .cases import make_pairs
from .edits import clean_coeff, donor_delta, run_edit, slots, unit_random

MODELS = (3, 6, 10)
FUNCTION = "carry_propagation"
ANCHORS = {
    "discovery": [(4, 1, 8), (4, 1, 10)],
    "confirmation": [(5, 1, 8), (5, 1, 10), (6, 2, 8), (6, 2, 10)],
}


def bank(shape, values=None, direction=None):
    return (shape, values, direction)


def make_arms(world, enc, state, data, cases):
    digit = cases["digit"]
    common = {k: cases[k] for k in ("D", "ER", "EC", "ES")}
    off = {"D": cases["D"], **{f"E{k}": cases[f"O{k}"] for k in ("R", "C", "S")}}
    answer = data.labels(common["D"], common["ER"], "sum")[:, digit]
    alt = data.labels(common["D"], common["EC"], "sum")[:, digit]
    return freeze_inputs(world, enc, state, [(common, answer, alt), (off, answer, alt)], digit, data)


def supplies(data, cases):
    k = cases["digit"] - 1 - cases["chain"]
    return [data.epos(k)]


def downstream_nominees(plan):
    """Use previous anchors plus existing downstream coalitions from the compact group."""
    prior = list(map(tuple, plan["graph"]["roots"]))
    groups = [prior]
    compact = list(map(tuple, plan["compact"]))
    for layer in sorted({n[0] for n in compact}):
        attention = [n for n in compact if n[:2] == (layer, "o_proj")]
        mlp = [n for n in compact if n[0] == layer and n[1] in ("up_proj", "gate_proj")]
        for nodes in (attention, mlp[:6]):
            if nodes and set(nodes) not in [set(g) for g in groups]:
                groups.append(nodes)
    return groups


def eq27_candidates(arm, other, targets, source, budget):
    """Rank actual contextual E at the source position without behavioral scanning."""
    g = {p: v & other.gates["ER"][p] for p, v in arm.gates["ER"].items()}
    # Fix a deterministic coverage subset, then retain whole held-out batches for edits.
    ix = torch.arange(min(24, len(arm.rows)), device=arm.rows.device)
    gs = {p: gate[ix] for p, gate in g.items()}
    tokens = arm.tokens["ER"][ix]
    aggregate = {}
    individual = {}
    earliest = min(matrix_stage(node[:2]) for node in targets)
    for target in targets:
        j, f = target[:2], target[2]
        # Sender support is intersected separately. The receiver stays at
        # its original clean gate in each arm.
        result = context_parents(arm.tap, arm.comps, {p: v[ix] for p, v in arm.gates["ER"].items()},
                                 j, f, tokens, arm.q)
        contributions = {}
        for matrix, edge in result.items():
            if matrix_stage(matrix) >= earliest:
                continue
            site = arm.tap.site_of[matrix[1]]
            er = arm.get_reads(matrix, "ER")[ix, source]
            shift = arm.get_reads(matrix, "EC")[ix, source] - arm.get_reads(matrix, "ES")[ix, source]
            # E = Jacobian times the clean coefficient. Rescale by the
            # donor-to-clean read ratio where that coefficient is resolved.
            ratio = torch.where(er.abs() > 1e-6, shift / er, 0.) * gs[site][:, source]
            contributions[matrix] = (edge[:, source] * ratio).abs().mean(0)
            individual[target, matrix] = edge[:, source].mean(0)
        denom = max((float(v.max()) for v in contributions.values()), default=1e-12)
        for matrix, val in contributions.items():
            aggregate[matrix] = aggregate.get(matrix, 0) + val / max(denom, 1e-12)
    ranked = []
    for matrix, score in aggregate.items():
        site = arm.tap.site_of[matrix[1]]
        # Remove unread senders. Both gate supports and directional native reads are checked.
        delta = arm.get_reads(matrix, "EC")[:, source] - arm.get_reads(matrix, "ES")[:, source]
        responsive = (delta * g[site][:, source]).abs().mean(0) > 1e-7
        active = ((score > 0) & responsive).nonzero().flatten()
        ranked.extend((float(score[i]), (*matrix, int(i))) for i in active)
    ranked.sort(key=lambda pair: (-pair[0], pair[1]))
    senders = [n for _, n in ranked[:budget]]
    edges = [dict(source=s, target=b, discovery_source_token=source, discovery_target_token=arm.q,
                  signed_E=float(individual[b, s[:2]][s[2]]))
             for s in senders for b in targets if (b, s[:2]) in individual]
    return senders, edges


def direction_controls(shape, arm, association, forbidden):
    generator = np.random.default_rng(619042 + arm.tap.n)
    random_groups = [{}, {}, {}]
    irrelevant = {}
    manifest = {"random": [{} for _ in random_groups], "irrelevant": {}}
    blocked = by_matrix(forbidden)
    for matrix, slot in shape.items():
        scores = association[arm.tap.site_of[matrix[1]]]
        u = arm.factors[matrix][1]
        available = [i for i in range(len(u)) if i not in blocked[matrix]]
        ranked = sorted(available, key=lambda i: (float(scores[i]), i))
        count = len(slot.ids)
        picks = ranked[:count]
        irrelevant[matrix] = torch.nn.functional.normalize(u[picks].sum(0), dim=0)
        manifest["irrelevant"][str(matrix)] = picks
        for i, group in enumerate(random_groups):
            indices = generator.choice(available, size=count, replace=False).tolist()
            group[matrix] = torch.nn.functional.normalize(u[indices].sum(0), dim=0)
            manifest["random"][i][str(matrix)] = indices
    return irrelevant, random_groups, manifest


def twins(a, b, plan, source, association=None, recipient_bit=None, off_sum=None):
    """Interchange the same native read coefficients in both transit contexts."""
    nodes_a, nodes_b = [list(map(tuple, plan[key])) for key in ("source", "sink")]
    A = slots(a, nodes_a, source, b)
    delta = {donor: donor_delta(a, A, donor) for donor in ("EC", "ES")}
    values = {}
    raw = {}
    control_meta = {}
    for label, arm in (("pass", a), ("off", b)):
        # The same x-dependent coef delta, intersected support and frozen write
        # direction are used on both arms. No donor gates enter any edit.
        B = slots(arm, nodes_b, arm.q, arm)
        baseline_b = clean_coeff(arm, B)
        condition = {}
        for donor in ("EC", "ES"):
            injection = (bank(A, delta[donor]),)
            sent, response = run_edit(arm, inject=injection, capture=B)
            blocked, _ = run_edit(arm, inject=injection, clamp=(bank(B, baseline_b),))
            replay, _ = run_edit(arm, clamp=(bank(B, response),))
            values[label, donor] = response
            condition[donor] = (sent, blocked, replay)
        swap, cut, rep = [x - y for x, y in zip(condition["ES"], condition["EC"], strict=True)]
        raw[label] = dict(swap=swap, cut=cut, mediated=swap - cut, replay=rep,
                          native=arm.score(arm.clean["ES"]) - arm.score(arm.clean["EC"]))
        if association is None:
            continue
        ctl, rgroup, meta = direction_controls(A, arm, association, nodes_a + nodes_b)
        control_meta["sender"] = meta
        def contrast(directions, arm=arm):
            return (run_edit(arm, inject=(bank(A, delta["ES"], directions),))[0]
                    - run_edit(arm, inject=(bank(A, delta["EC"], directions),))[0])
        raw[label].update(irrelevant=contrast(ctl), random_learned=np.stack([contrast(q) for q in rgroup]),
                          random_write=contrast(unit_random(A, 77219 + a.tap.n)))
        rand_b = unit_random(B, 68193 + a.tap.n)
        random_replay = (run_edit(arm, clamp=(bank(B, values[label, "ES"], rand_b),))[0]
                         - run_edit(arm, clamp=(bank(B, values[label, "EC"], rand_b),))[0])
        raw[label]["random_replay"] = random_replay
        bit = torch.as_tensor(recipient_bit, device=arm.answer.device)
        for donor in ("ER", "EC", "ES"):
            expected = (arm.alternative if donor == "EC" else arm.answer) if label == "pass" else torch.where(
                bit == (off_sum == 10), arm.answer, arm.alternative)
            raw[label]["accuracy_" + donor] = (arm.clean[donor][:, arm.q, :10].argmax(-1) == expected).float().cpu().numpy()
        baseline = arm.score(arm.clean["ER"])
        norm_a, norm_b = unit_random(A, 43819 + a.tap.n), unit_random(B, 19871 + a.tap.n)
        lesioned, _ = run_edit(arm, lesion=(bank(A), bank(B)))
        norm_lesioned, _ = run_edit(arm, lesion=(bank(A, direction=norm_a), bank(B, direction=norm_b)))
        source_lesion, _ = run_edit(arm, lesion=(bank(A),))
        rescue, _ = run_edit(arm, lesion=(bank(A),), clamp=(bank(B, baseline_b),))
        norm_rescue, _ = run_edit(arm, lesion=(bank(A),), clamp=(bank(B, baseline_b, norm_b),))
        # Score against the genuinely correct arithmetic bit in each arm.
        sign = np.ones_like(baseline) if label == "pass" else np.where(recipient_bit == (off_sum == 10), 1, -1)
        raw[label].update(lesion=sign * (baseline - lesioned), norm_lesion=sign * (baseline - norm_lesioned),
                          restore=sign * (rescue - source_lesion), norm_restore=sign * (norm_rescue - source_lesion))
    # Would transmitting the endogenous pass-state receiver update bypass the blocker?
    base = clean_coeff(a, slots(a, nodes_b, a.q, a))
    B = slots(b, nodes_b, b.q, b)
    cross = {donor: {j: (value - base[j]) * B[j].support for j, value in values["pass", donor].items()}
             for donor in ("EC", "ES")}
    raw["off"]["receiver_bypass"] = (run_edit(b, inject=(bank(B, cross["ES"]),))[0]
                                       - run_edit(b, inject=(bank(B, cross["EC"]),))[0])
    return raw, control_meta


def discover(arms, plan, source):
    candidates = []
    for target in downstream_nominees(plan):
        sender, edges = eq27_candidates(*arms[0], target, source, 24)
        for n in sorted({min(n, len(sender)) for n in (4, 12, 24)} - {0}):
            trial = dict(source=sender[:n], sink=target,
                         edges=[e for e in edges if e["source"] in sender[:n]])
            values = [twins(*pair, trial, source)[0] for pair in arms]
            means = []
            for m in values:
                on, off = m["pass"], m["off"]
                means.append(min(on["swap"].mean() - abs(off["swap"].mean()),
                                 3 * (on["mediated"].mean() - abs(off["mediated"].mean())),
                                 2 * on["replay"].mean()))
            trial["discovery_score"] = float(min(means))
            candidates.append(trial)
    if not candidates:
        return dict(status="NO_RESPONSIVE_EQ27_SENDER", proposals=[])
    best = max(candidates, key=lambda q: q["discovery_score"])
    return dict(**best, proposals=[dict(source=x["source"], sink=x["sink"], score=x["discovery_score"]) for x in candidates])


def statistics(raw, bit):
    rng = np.random.default_rng(831)
    groups = [np.flatnonzero(bit == k) for k in (0, 1)]
    draw = np.concatenate([rng.choice(ix, size=(4000, len(ix))) for ix in groups], axis=1)

    def score(x):
        boot = x[draw].mean(1)
        return dict(mean=float(x.mean()), ci95=np.quantile(boot, [.025, .975]).tolist())

    evidence = {arm: {k: score(val) if val.ndim == 1 else [score(v) for v in val] for k, val in row.items()}
                for arm, row in raw.items()}
    on, off = raw["pass"], raw["off"]
    differences = dict(
        transfer_scale=on["swap"] - .10 * on["native"],
        mediated_scale=on["mediated"] - .20 * on["swap"],
        specificity=on["swap"] - off["swap"],
        mediation_specificity=on["mediated"] - off["mediated"],
        inactive_upper=.25 * on["swap"] - off["swap"],
        inactive_lower=.25 * on["swap"] + off["swap"],
        replay=on["replay"] - abs(off["replay"]),
        replay_control=on["replay"] - on["random_replay"],
        necessity_control=on["lesion"] - on["norm_lesion"],
        clean_restore_control=on["restore"] - on["norm_restore"],
        irrelevant_control=on["swap"] - on["irrelevant"],
        random_control=on["swap"] - on["random_write"],
        random_learned_control=on["swap"] - on["random_learned"].mean(0),
    )
    contrasts = {k: score(v) for k, v in differences.items()}
    # Keep direction-specific intervals. The resampling unit remains the matched tuple.
    positive_each_direction = []
    for ix in groups:
        w = (on["swap"] - off["swap"])[ix]
        draws = rng.choice(w, size=(4000, len(w))).mean(1)
        positive_each_direction.append(dict(mean=float(w.mean()), ci95=np.quantile(draws, [.025, .975]).tolist()))
    return dict(arms=evidence, contrasts=contrasts, directions=positive_each_direction,
                validated=all(v["ci95"][0] > 0 for k, v in contrasts.items() if k not in ("necessity_control", "clean_restore_control"))
                and all(v["ci95"][0] > 0 for v in positive_each_direction))


def finite_edges(pair, plan, source):
    pass_arm, off_arm = pair
    gates = {p: g & off_arm.gates["ER"][p] for p, g in pass_arm.gates["ER"].items()}
    edges = sorted(plan["edges"], key=lambda e: -abs(e["signed_E"]))[:2]
    observations = []
    for edge in edges:
        sender, sink = edge["source"], edge["target"]
        results = {}
        for label, arm in (("pass", pass_arm), ("off", off_arm)):
            detail = sequence_edge(arm.tap, arm.comps, gates, tuple(sender[:2]), tuple(sink[:2]),
                                   sender[2], sink[2], arm.tokens["ER"], arm.q, source_positions=[source])
            results[label] = dict(first_order=detail["first_order_context"].tolist(),
                                  finite=detail["finite_effect"].tolist())
        observations.append(dict(source=sender, sink=sink, **results))
    return observations


def paths_for(root, seed):
    if seed == 0:
        return root / "discovery/plan.json", root / "seed0_candidates.json"
    seed_root = root / f"official-seed{seed}/functional_replication/carry_propagation"
    return seed_root / "plan.json", seed_root / "candidate_discovery.json"


def dataset(args, data, split):
    prior = {}
    excluded = set()
    for root in (args.prior_results, args.distributed_results):
        for path in sorted(root.rglob("*")):
            if path.name in ("inputs.json", "inputs.json.gz", "input_cases.json.gz",
                             "discovery_cases.json", "discovery_cases.json.gz"):
                try:
                    known = excluded_input_ids(load_json(path))
                except (KeyError, TypeError):
                    continue  # some auxiliary inputs lack canonical operand identities
                excluded.update(known)
                prior[str(path)] = sha256(path)
    if args.plan:
        old = load_json(args.plan.parent / "inputs.json")
        excluded.update(i for row in old for folded in row["input_ids"] for i in folded)
    count = (8 if args.smoke else (48 if split == "discovery" else 96))
    base = 2026125110 if split == "discovery" else 2026125210
    records = []
    for digit, chain, off in ANCHORS[split]:
        samples = make_pairs(data, count, digit, chain, off, split, base + digit + 100 * chain + 1000 * off, excluded)
        excluded.update(i for folded in samples["input_ids"] for i in folded)
        records.append(samples)
    return records, prior


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", required=True, type=Path)
    p.add_argument("--artifacts", required=True, type=Path)
    p.add_argument("--prior-results", required=True, type=Path)
    p.add_argument("--distributed-results", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--plan", type=Path)
    p.add_argument("--plan-sha")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    args.out.mkdir(parents=True, exist_ok=False)
    split = "confirmation" if args.plan else "discovery"
    if args.plan and args.plan_sha != sha256(args.plan):
        raise SystemExit("confirmation requires the sealed plan digest")
    _, ev = legacy_modules(args.archive / "code")
    import data
    cases, exclusions = dataset(args, data, split)
    path = args.out / "inputs.json"
    write_json(path, [{k: v.tolist() if isinstance(v, torch.Tensor) else v for k, v in x.items()} for x in cases])
    training_receipt = load_json(args.distributed_results / "replication_complete/completion.json")
    audit = load_json(args.prior_results / "phase0/audit.json")
    pop = args.archive / "runs/nat_v1"
    for r in audit["source_models"]:
        assert sha256(pop / Path(r["path"]).name) == r["sha256"]
    for name in ("data.py", "pipeline.py"):
        assert sha256(args.archive / "code" / name) == audit["inputs"]["code/" + name]["sha256"]
    manifest = dict(commit=git_sha(), inputs_sha256=sha256(path), plan_sha256=args.plan_sha,
                    split=split, smoke=args.smoke, device="cpu", torch=torch.__version__,
                    prior_exclusion_sources=exclusions, loaded=[], source_models=audit["source_models"],
                    tokenizer_sha256=sha256(args.archive / "code/data.py"),
                    archived_edge="E(b→a)=(partial e_a / partial e_b) e_b")
    frozen = load_json(args.plan) if args.plan else {}
    if args.plan:
        assert frozen["manifest"]["smoke"] == args.smoke
    measured, drafted = [], {}
    manifest["protocol_sha256"] = sha256(Path(__file__).with_name("PROTOCOL.md"))
    if args.plan:
        assert frozen["manifest"]["protocol_sha256"] == manifest["protocol_sha256"]
    for seed in ((0,) if args.smoke else (0, 1, 2)):
        plans_path, candidate_path = paths_for(args.artifacts, seed)
        prior = load_json(plans_path)
        if seed == 0:
            checkpoint = Path(prior["manifest"]["checkpoint"])
            digest = prior["manifest"]["checkpoint_sha256"]
            candidate_path = args.prior_results / "phase2_groups/candidates.json"
            published = (args.distributed_results / "discovery/plan.json.gz").read_bytes()
            assert hashlib.sha256(gzip.decompress(published)).hexdigest() == sha256(plans_path)
        else:
            row = next(s for s in training_receipt["seed_jobs"] if s["seed"] == seed)
            checkpoint, digest = Path(row["checkpoint"]), row["checkpoint_sha256"]
            for payload in (plans_path, candidate_path):
                relative = payload.relative_to(args.artifacts / f"official-seed{seed}")
                assert training_receipt["source_sha256"][f"seed{seed}/{relative}"] == sha256(payload)
        assert sha256(checkpoint) == digest
        associations = load_json(candidate_path)
        if "gate_function_associations" not in associations:
            associations = associations["selection"]
        associations = associations["gate_function_associations"][FUNCTION]
        receipt = dict(seed=seed, checkpoint=str(checkpoint), checkpoint_sha256=digest,
                       prior_graph_sha256=sha256(plans_path), candidates_sha256=sha256(candidate_path))
        manifest["loaded"].append(receipt)
        if args.plan:
            assert receipt in frozen["manifest"]["loaded"]
        state, world, enc, _, comps = ev.load_state(str(pop), str(checkpoint), torch.device("cpu"))
        assert state["args"]["seed"] == seed and state["args"]["gate_mode"] == "shared"
        encoded = [make_arms(world, enc, state, data, c) for c in cases]
        for model in ((10,) if args.smoke else MODELS):
            key = f"{seed}:M{model}"
            prior_plan = prior["groups"][f"{FUNCTION}:M{model}"] if seed == 0 else prior[str(model)]
            if args.plan is None:
                pairs = [[Arm(world.taps[model], comps, *a) for a in pair] for pair in encoded]
                drafted[key] = discover(pairs, prior_plan, supplies(data, cases[0])[0])
                print("discovery", key, drafted[key].get("discovery_score"), flush=True)
                continue
            plan = frozen["plans"][key]
            for case, tensors in zip(cases, encoded, strict=True):
                context = {k: case[k] for k in ("digit", "chain", "off_sum")}
                if "source" not in plan:
                    measured.append(dict(seed=seed, model=model, **context, status=plan["status"]))
                    continue
                pair = [Arm(world.taps[model], comps, *item) for item in tensors]
                bit = case["recipient_bit"].numpy()
                raw, controls = twins(*pair, plan, supplies(data, case)[0], associations, bit, case["off_sum"])
                result = dict(seed=seed, model=model, **context, evidence=statistics(raw, bit),
                              active_anchors=dict(source=supplies(data, case)[0], sink=data.qpos(case["digit"])),
                              controls=controls, finite_edges=finite_edges(pair, plan, supplies(data, case)[0]))
                filename = f"s{seed}_m{model}_d{case['digit']}_r{case['chain']}_off{case['off_sum']}.json"
                write_json(args.out / filename, dict(**result, raw={k: {n: v.tolist() for n, v in x.items()}
                                                                   for k, x in raw.items()}))
                result["raw_file"] = filename
                result["raw_sha256"] = sha256(args.out / filename)
                measured.append(result)
                print("confirmation", key, context, result["evidence"]["validated"], flush=True)
        del state, world, enc, comps
    if args.plan:
        write_json(args.out / "result.json", dict(manifest=manifest, plans=frozen["plans"], rows=measured))
    else:
        write_json(args.out / "plan.json", dict(manifest=manifest, plans=drafted))
        os.chmod(args.out / "plan.json", 0o444)


if __name__ == "__main__":
    main()
