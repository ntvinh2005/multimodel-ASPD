"""Discover and confirm distributed carry groups with frozen native interventions."""
from __future__ import annotations

import argparse
import gzip
import json
import shutil
from pathlib import Path

import numpy as np
import torch

from experiments.toy_completion_v1.attribute import controls_for
from experiments.toy_completion_v1.audit import git_sha, sha256, write_json
from experiments.toy_completion_v1.cases import excluded_input_ids
from experiments.toy_completion_v1.circuits import parent_summary
from experiments.toy_completion_v1.core import (
    context_parents,
    frozen_gates,
    legacy_modules,
    matrix_stage,
    sequence_edge,
)
from experiments.toy_completion_v1.discover import norm_state_sha, tensor_state_sha

from .intervene import Arm, by_matrix, contexts

FUNCTIONS = ("one_step_carry", "carry_propagation")
CHECKPOINT_SHA = "91fb01bb8b74a633803f558e82f1df4bb414ad7ce5a6f42d0ea84284e043174a"
DISCOVERY_SEED = 2026123010
CONFIRMATION_SEED = 2026124010


def freeze_inputs(world, enc, st, arms, digit, data):
    gathered = []
    for case, answer, alternative in arms:
        tokens = {k: data.tokens(case["D"], case[k]).to(world.dev) for k in ("ER", "EC", "ES")}
        gates = {k: frozen_gates(world, enc, st["S0"], value) for k, value in tokens.items()}
        gathered.append((tokens, gates, data.qpos(digit), answer, alternative))
    return gathered


def node(row):
    return (*row["matrix"], row["feature"])


def compare(arms, group, **kwargs):
    pos, neg = [arm.measures(group, **kwargs) for arm in arms]
    return {k: np.stack((pos[k], neg[k])) for k in pos}


def specific(values):
    return values[0] - values[1]


def json_arrays(mapping):
    return {key: value.tolist() for key, value in mapping.items()}


def interaction(group, singles):
    """Exact finite joint-minus-sum on each paired endpoint."""
    total = np.stack(singles)
    summed = total.sum(axis=0)
    return dict(sum_individual=summed, interaction=group - summed,
                cancellation_gap=np.abs(total).sum(axis=0) - np.abs(summed))


def recursive_graph(arm, seeds):
    """Traverse the archived contextual Top10 parent sets, retaining token anchors."""
    agenda = [(item, arm.q, 0) for item in seeds]
    visited = set()
    edges = []
    frontiers = []
    while agenda:
        target, token, depth = agenda.pop(0)
        vertex = target, token
        if vertex in visited:
            continue
        visited.add(vertex)
        if depth == 3 or len(visited) > 14:
            frontiers.append(dict(node=target, token=token, reason="search_budget"))
            continue
        matrix, feature = target[:2], target[2]
        site = arm.tap.site_of[matrix[1]]
        selected = arm.gates["ER"][site][:, token, feature].nonzero().flatten()[:20]
        if len(selected) == 0:
            frontiers.append(dict(node=target, token=token, reason="inactive"))
            continue
        tokens = arm.tokens["ER"][selected]
        gates = {k: v[selected] for k, v in arm.gates["ER"].items()}
        parents = parent_summary(context_parents(arm.tap, arm.comps, gates, matrix, feature, tokens, token))
        if not parents:
            frontiers.append(dict(node=target, token=token, reason="no_earlier_candidate"))
        for parent in parents[:2]:
            source = node(parent)
            source_token = int(np.argmax(parent["mean_absolute_token_edge"]))
            edges.append(dict(source=source, target=target, source_token=source_token,
                              target_token=token, discovery=parent))
            agenda.append((source, source_token, depth + 1))
    return dict(roots=seeds, edges=edges, frontiers=frontiers,
                endpoint=dict(answer_query=arm.q, metric="recipient minus counterfactual digit logit"))


def discovery(arms, related, prior, candidate, function):
    arm = arms[0]
    # Existing candidate paths seed the search. Add highest-ranked physical reads
    # on new discovery cases so the mechanism without a prior root is measurable.
    scores = {}
    for matrix, ids in by_matrix(related).items():
        gate = arm.gates["ER"][arm.tap.site_of[matrix[1]]][..., ids]
        read = arm.get_reads(matrix, "EC")[..., ids] - arm.get_reads(matrix, "ES")[..., ids]
        for f, strength in zip(ids, (read * gate).square().mean((0, 1)).sqrt().tolist(), strict=True):
            scores[(*matrix, f)] = strength
    prior_roots = list(dict.fromkeys(node(g["root"]) for g in prior))
    nominees = list(dict.fromkeys(prior_roots + sorted(scores, key=lambda n: (-scores[n], n))[:16]))
    singles = {item: compare(arms, [item]) for item in nominees}
    ordered = sorted(singles, key=lambda n: (-specific(singles[n]["read"]).mean(), n))
    full = compare(arms, related, gate_diagnostics=True)
    reference = max(0., float(specific(full["read"]).mean()))
    proposals = [ordered[:size] for size in (2, 4, 8, 12, 16) if size <= len(ordered)]
    # A physical site coalition can expose a group missed by singleton ranking.
    for site in arm.gates["ER"]:
        site_members = [n for n in ordered if arm.tap.site_of[n[1]] == site][:8]
        if len(site_members) >= 2 and site_members not in proposals:
            proposals.append(site_members)
    tested = []
    for nodes in proposals:
        effect = compare(arms, nodes)
        tested.append(dict(nodes=nodes, read_specific=float(specific(effect["read"]).mean()),
                           removal_specific=float(specific(effect["removal"]).mean())))
    tested.sort(key=lambda row: len(row["nodes"]))
    chosen = next((r for r in tested if r["read_specific"] > 0 and r["read_specific"] >= .9 * reference),
                  max(tested, key=lambda r: r["read_specific"]))
    # Retain prior roots by discovery effect. If absent, use the strongest
    # discovery nominee that has a physical upstream ASPD operator available.
    branch_roots = sorted(prior_roots, key=lambda n: (-specific(singles[n]["read"]).mean(), n))[:2]
    if not branch_roots:
        branch_roots = [next((n for n in ordered if matrix_stage(n[:2]) > 0), ordered[0])]
    graph = recursive_graph(arm, branch_roots)
    graph["prior_starting_paths"] = [
        dict(root=node(g["root"]), parent=node(g["selected_parent"]) if g["selected_parent"] else None)
        for g in prior
    ]
    early = min(matrix_stage(n[:2]) for n in branch_roots)
    graph["upstream"] = list(dict.fromkeys(tuple(e["source"]) for e in graph["edges"]
                                           if matrix_stage(e["source"][:2]) < early))
    graph_members = list(dict.fromkeys(graph["upstream"] + branch_roots))
    group_controls = control_groups(chosen["nodes"], related + nominees, arm, candidate, function)
    graph_controls = control_groups(graph_members, related + graph_members, arm, candidate, function)
    return dict(compact=chosen["nodes"], broad=related, strongest=ordered[0], nominees=nominees,
                discovery_prefixes=tested, discovery_broad_specificity=reference, graph=graph,
                controls=group_controls, graph_controls=graph_controls,
                discovery_individual=[dict(node=n, effects=json_arrays(singles[n])) for n in nominees])


def control_groups(group, excluded, arm, candidate, function):
    # Compare aligned matrix-group sizes and exclude both mechanisms' feature sets.
    shape = by_matrix(group)
    excludes = by_matrix(excluded)
    rng = np.random.default_rng(817 + arm.tap.n)
    random_groups = [[] for _ in range(3)]
    irrelevant = []
    for matrix, features in shape.items():
        site = arm.tap.site_of[matrix[1]]
        association = candidate["gate_function_associations"][function][site]
        forbidden = set(excludes[matrix])
        forbidden.update(r["feature"] for rs in candidate["candidates"].values() for r in rs if r["site"] == site)
        valid = [i for i in range(len(association)) if i not in forbidden]
        # The norm control uses these unrelated directions with target support.
        irrelevant.extend((*matrix, i) for i in sorted(valid, key=lambda i: (association[i], i))[:len(features)])
        for group in random_groups:
            group.extend((*matrix, int(i)) for i in rng.choice(valid, len(features), replace=False))
    return dict(random_groups=random_groups, irrelevant=irrelevant)


def mediation(arm, graph):
    # A two-coalition finite intervention on the traced graph. The earlier
    # coalition is upstream of every root in the downstream coalition.
    roots = list(map(tuple, graph["roots"]))
    parents = list(map(tuple, graph["upstream"]))
    if not parents:
        return {}
    rng = torch.Generator().manual_seed(1900 + arm.tap.n)
    directions = {}
    for root in roots:
        matrix = root[:2]
        u = arm.factors[matrix][1]
        v = torch.randn(u.shape[1], generator=rng).to(u.device)
        directions[matrix] = v / v.norm()
    before = arm.score(arm.clean["ER"])
    lesion = arm.score(arm.edited(parents, "ablate"))
    restored = arm.score(arm.edited(parents, "ablate", downstream=roots))
    random = arm.score(arm.edited(parents, "ablate", downstream=roots, restore_direction=directions))
    patch = arm.transfer(parents)
    blocked = arm.transfer(parents, downstream=roots)
    graph_group = list(dict.fromkeys(parents + roots))
    result = arm.measures(graph_group)
    return dict(upstream_lesion=before - lesion, downstream_restoration=restored - lesion,
                restoration_vs_random=restored - random, upstream_read_transfer=patch,
                pathway_blocking=patch - blocked, graph_joint_read=result["read"],
                graph_joint_ablation=result["removal"])


def confirmation(arms, plan, *, check_edges):
    compact = list(map(tuple, plan["compact"]))
    broad = list(map(tuple, plan["broad"]))
    irrelevant = list(map(tuple, plan["controls"]["irrelevant"]))
    # Test all discovery nominees, including opposite-sign candidates.
    singles = {tuple(n): compare(arms, [tuple(n)]) for n in plan["nominees"]}
    best = singles[tuple(plan["strongest"])]
    combined = compare(arms, compact, gate_diagnostics=True)
    full = compare(arms, broad, gate_diagnostics=True)
    random = [compare(arms, list(map(tuple, group))) for group in plan["controls"]["random_groups"]]
    learned = compare(arms, irrelevant, forced_support=compact)
    norm = compare(arms, irrelevant, forced_support=compact, sized_to=compact)
    fields = {f"compact_{k}": v for k, v in combined.items()}
    fields.update({f"broad_{k}": v for k, v in full.items()})
    for key in ("read", "removal"):
        fields[f"best_single_{key}"] = best[key]
        fields[f"compact_minus_single_{key}"] = combined[key] - best[key]
        fields[f"compact_minus_broad_{key}"] = combined[key] - full[key]
        fields[f"compact_minus_90pct_broad_{key}"] = combined[key] - .9 * full[key]
        fields[f"compact_minus_random_{key}"] = combined[key] - np.mean([r[key] for r in random], axis=0)
        fields[f"compact_minus_irrelevant_{key}"] = combined[key] - learned[key]
        fields[f"compact_minus_norm_{key}"] = combined[key] - norm[key]
        for name, values in interaction(combined[key], [singles[n][key] for n in compact]).items():
            fields[f"{key}_{name}"] = values
    if len(compact) > 1:
        omitted = [compare(arms, [n for n in compact if n != component]) for component in compact]
        for key in ("read", "removal"):
            for i, result in enumerate(omitted):
                fields[f"{key}_leave_one_out_{i}"] = combined[key] - result[key]
    causal = [mediation(arm, plan["graph"]) for arm in arms]
    for name in causal[0]:
        fields[name] = np.stack([m[name] for m in causal])
    if causal[0]:
        graph_members = list(dict.fromkeys(map(tuple, plan["graph"]["upstream"] + plan["graph"]["roots"])))
        unrelated = list(map(tuple, plan["graph_controls"]["irrelevant"]))
        graph_norm = compare(arms, unrelated, forced_support=graph_members, sized_to=graph_members)
        graph_learned = compare(arms, unrelated, forced_support=graph_members)
        graph_random = [compare(arms, list(map(tuple, group))) for group in plan["graph_controls"]["random_groups"]]
        for key, graph_key in (("read", "graph_joint_read"), ("removal", "graph_joint_ablation")):
            fields[f"graph_minus_norm_{key}"] = fields[graph_key] - graph_norm[key]
            fields[f"graph_minus_irrelevant_{key}"] = fields[graph_key] - graph_learned[key]
            fields[f"graph_minus_random_{key}"] = fields[graph_key] - np.mean([g[key] for g in graph_random], axis=0)
    edges = []
    if check_edges:
        arm = arms[0]
        for e in plan["graph"]["edges"]:
            b, a = e["source"], e["target"]
            obs = sequence_edge(arm.tap, arm.comps, arm.gates["ER"], tuple(b[:2]), tuple(a[:2]),
                                b[2], a[2], arm.tokens["ER"], e["target_token"])
            edges.append(dict(source=b, target=a, target_token=e["target_token"],
                              first_order=obs["first_order_context"].cpu().tolist(),
                              finite=obs["finite_effect"].cpu().tolist(),
                              tokenwise_mean=obs["first_order_by_token"].mean(0).cpu().tolist()))
    return dict(effects=json_arrays(fields),
                individual=[dict(node=n, effects=json_arrays(v)) for n, v in singles.items()],
                random=[json_arrays(v) for v in random], learned=json_arrays(learned), norm=json_arrays(norm), edges=edges)


def load_json(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as handle:
            return json.load(handle)
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--plan-sha")
    parser.add_argument("--resume-confirmation", type=Path, help="immutable partial result directory to recover")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.device == "cuda" and torch.cuda.device_count() != 1:
        raise SystemExit("Exactly one GPU must be visible")
    if args.out.exists():
        raise SystemExit("Output already exists")
    assert sha256(args.checkpoint) == CHECKPOINT_SHA
    code = args.archive / "code"
    population = args.archive / "runs/nat_v1"
    candidate_path = args.results / "phase2_groups/candidates.json"
    graph_path = args.results / "functional_screen/validation_paths/graphs.json"
    candidate = load_json(candidate_path)
    previous = load_json(graph_path)
    assert len(previous["graphs"]) == 44 and previous["checkpoint_sha256"] == CHECKPOINT_SHA
    assert sha256(candidate_path) == previous["candidates_sha256"]
    assert sha256(code / "data.py") == candidate["tokenizer_code_sha256"]
    assert sha256(code / "pipeline.py") == candidate["code_sha256"]
    assert sha256(code / "head_message.py") == candidate["counterfactual_generator_sha256"]
    audit = load_json(args.results / "phase0/audit.json")
    source = {Path(m["path"]).name: m["sha256"] for m in audit["source_models"]}
    assert len(source) == 10
    assert all(sha256(population / name) == digest for name, digest in source.items())
    _, ev = legacy_modules(code)
    import data
    st, world, enc, _, comps = ev.load_state(str(population), str(args.checkpoint), torch.device(args.device))
    assert tensor_state_sha(st["enc"]) == candidate["encoder_sha256"]
    assert norm_state_sha(st["norm"]) == candidate["normalization_sha256"]
    manifest = dict(commit=git_sha(), code_sha256={p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
                    checkpoint=str(args.checkpoint), checkpoint_sha256=CHECKPOINT_SHA, source_models=source,
                    candidates_sha256=sha256(candidate_path), graphs_sha256=sha256(graph_path),
                    population_sha256=sha256(population / "population.json"),
                    tokenizer_sha256=sha256(code / "data.py"), device=args.device, smoke=args.smoke)
    excluded = set()
    exclusions = {}
    for p in sorted(args.results.rglob("*")):
        if p.name in ("inputs.json", "inputs.json.gz", "input_cases.json.gz", "discovery_cases.json.gz",
                      "discovery_cases.json"):
            content = load_json(p)
            entries = excluded_input_ids(content)
            excluded.update(entries)
            exclusions[str(p.relative_to(args.results))] = sha256(p)
    manifest["excluded_prior_inputs"] = dict(count=len(excluded), sources=exclusions)
    records = []
    output = {}
    if args.resume_confirmation:
        assert args.plan and not args.smoke
        partial = load_json(args.resume_confirmation / "manifest.json")
        assert partial["split"] == "confirmation" and not partial["smoke"]
        assert partial["checkpoint_sha256"] == CHECKPOINT_SHA and partial["sealed_plan"] == args.plan_sha
        assert partial["seed"] == CONFIRMATION_SEED and partial["examples_per_context"] == 96
        manifest["partial_run_recovery"] = dict(source_manifest_sha256=sha256(args.resume_confirmation / "manifest.json"),
            source_commit=partial["commit"], policy="regenerate inputs deterministically; preserve exact partial effect files",
            source_files={f.name: sha256(f) for f in sorted(args.resume_confirmation.glob("*_d*_r*.json"))})
    if args.plan:
        assert args.plan_sha and args.plan_sha == sha256(args.plan)
        plan = load_json(args.plan)
        assert plan["manifest"]["smoke"] == args.smoke
        for key in ("checkpoint_sha256", "graphs_sha256", "candidates_sha256"):
            assert plan["manifest"][key] == manifest[key]
        if args.resume_confirmation:
            assert plan["manifest"]["code_sha256"] == partial["code_sha256"]
        else:
            assert plan["manifest"]["code_sha256"] == manifest["code_sha256"]
        manifest["sealed_plan"] = args.plan_sha
        split, seed, count = "confirmation", CONFIRMATION_SEED, 96
    else:
        split, seed, count = "discovery", DISCOVERY_SEED, 64
    if args.smoke:
        count = 4
    manifest.update(seed=seed, split=split, examples_per_context=count)
    args.out.mkdir(parents=True)
    write_json(args.out / "manifest.json", manifest)
    models = [6, 8] if args.smoke else list(world.models)
    for function_index, function in enumerate(FUNCTIONS):
        main_chain = function_index
        settings = [(4, main_chain)]
        if args.plan and not args.smoke:
            settings += [(6, main_chain)]
            if main_chain:
                settings += [(6, chain) for chain in (2, 3, 4)]
        selected, _ = controls_for(candidate, function, world.sites, st["args"]["C"])
        for digit, chain in settings:
            valid, blocked, ids = contexts(code, data, count, digit, chain, split,
                                           seed + 100 * chain + digit, excluded)
            excluded.update(i for row in ids for i in row)
            records.append(dict(function=function, digit=digit, chain=chain, input_ids=ids,
                                valid=json_arrays(valid[0]), blocked=json_arrays(blocked[0])))
            write_json(args.out / "inputs.json", records)
            encoded = None
            for m in models:
                filename = f"{function}_M{m}_d{digit}_r{chain}.json"
                prior_path = args.resume_confirmation / filename if args.resume_confirmation else None
                if prior_path and prior_path.is_file():
                    shutil.copyfile(prior_path, args.out / filename)
                    print("preserved", filename, flush=True)
                    continue
                if encoded is None:
                    encoded = freeze_inputs(world, enc, st, (valid, blocked), digit, data)
                tap = world.taps[m]
                key = f"{function}:M{m}"
                arms = [Arm(tap, comps, *item) for item in encoded]
                if args.plan:
                    item = confirmation(arms, plan["groups"][key], check_edges=digit == 4)
                    write_json(args.out / filename, item)
                else:
                    related = [(*matrix, f) for matrix in tap.mats for f in selected[tap.site_of[matrix[1]]]]
                    roots = [g for ident, g in previous["graphs"].items() if ident.startswith(key + ":")]
                    item = discovery(arms, related, roots, candidate, function)
                    output[key] = item
                print(split, key, digit, chain, flush=True)
    write_json(args.out / "inputs.json", records)
    if not args.plan:
        write_json(args.out / "plan.json", dict(manifest=manifest, groups=output))


if __name__ == "__main__":
    main()
