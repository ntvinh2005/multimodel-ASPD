"""Trace and localize conditional carry operators using the existing seed-2 paths."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from experiments.toy_completion_v1.audit import sha256, write_json
from experiments.toy_completion_v1.cases import excluded_input_ids
from experiments.toy_completion_v1.core import context_parents, matrix_stage, sequence_edge
from experiments.toy_complex_v1.run import exclusions, load_setup, plan_key
from experiments.toy_distributed_v1.run import load_json

from .cases import cubes
from .edits import (
    encoded,
    factorial,
    make_cube,
    native_interaction,
    operator_receipt,
    quick,
    source_tests,
    view,
)
from .stats import statistics

ROOT = Path("experiments/toy_complex_v1/results")
STUDY = Path("experiments/toy_mechanism_v1")
MODELS = (2, 3, 4, 5, 10, 1, 6)
CARRY_TOKEN = 10


def convert(x):
    if isinstance(x, (np.ndarray, torch.Tensor)):
        return x.tolist()
    if isinstance(x, dict):
        return {k:convert(v) for k,v in x.items()}
    if isinstance(x, (list, tuple)):
        return [convert(v) for v in x]
    return x


def exclude_past():
    seen, sources = exclusions()
    for path in sorted(ROOT.rglob("*.json.gz")):
        if path.name in ("inputs.json.gz", "discovery.json.gz"):
            seen.update(excluded_input_ids(load_json(path)))
            sources[str(path)] = sha256(path)
    return seen, sources


def prior_paths():
    ladder = load_json(ROOT / "discovery/plan.json.gz")
    relay = load_json(ROOT / "relay/plan.json.gz")
    rows = load_json(ROOT / "relay/result.json.gz")["rows"]
    paths = {}
    for model in MODELS:
        path = ladder["plans"][plan_key(model, "chain")]
        relay_row = relay["plans"].get(str(model))
        relay_passed = sum(r["model"] == model and r.get("relay_pass", False) for r in rows) == 2
        if relay_row and not relay_row["coverage_followup"]:
            assert relay_row["original"] == path
        if relay_passed:
            path = relay_row["original"]
        paths[model] = dict(source=[[*n, CARRY_TOKEN] for n in path["source"]],
                            receiver=[[*n, 12] for n in path["sink"]],
                            relay=[[*n, 12] for n in relay_row["mid"]] if relay_passed else [],
                            archived_basis="relay" if relay_passed else "ladder",
                            archived_relay_edges=relay_row["edges"] if relay_passed else [])
    return paths


def ranks(cube, receiver, positions, off_label=None):
    """Equation 27 backtrace restricted to earlier physical matrices and anchors."""
    scores = Counter()
    best = {}
    for index in (0, 1):
        bit = int(off_label == 8) if off_label else index
        if off_label and index:
            break
        arm = view(cube, f"c{bit}s9")
        donor = f"c{bit}s{off_label}" if off_label else f"c{1-bit}s9"
        for layer, projection, idx, target in receiver[:2]:
            edges = context_parents(arm.tap, arm.comps, arm.gates["ER"], (layer, projection), idx, arm.tokens["ER"], target)
            for matrix, edge in edges.items():
                if matrix_stage(matrix) >= min(matrix_stage(tuple(n[:2])) for n in receiver):
                    continue
                for token in positions:
                    if token > target:
                        continue
                    local = arm.get_reads(matrix, "ER")[:, token]
                    shift = arm.get_reads(matrix, donor)[:, token] - local
                    ratio = torch.where(local.abs() > 1e-6, shift/local, 0)
                    effect = (edge[:, token]*ratio).abs().mean(0)
                    value, indices = torch.topk(effect, min(24, len(effect)))
                    for strength, i in zip(value.tolist(), indices.tolist(), strict=True):
                        if strength <= 1e-7:
                            continue
                        node = (*matrix, i, token)
                        scores[node] += strength
                        if node not in best or strength > best[node]["rank"]:
                            best[node] = dict(source=node, target=(layer,projection,idx,target), rank=strength,
                                              signed_e=float(edge[:,token,i].mean()))
    return scores, best


def stable_rank(scores, n, excluded=()):
    blocked = {tuple(x) for x in excluded}
    return [k for k in sorted(scores, key=lambda x: (-scores[x], x)) if k not in blocked][:n]


def source_proposals(cubes_by_digit, prior, cases):
    proposals = [prior["source"]]
    ranking, edges = Counter(), {}
    for digit in (2,5):
        arm = cubes_by_digit[digit]
        top, links = ranks(arm, prior["receiver"], [CARRY_TOKEN])
        edges.update(links)
        gate = arm.gates["c0s9"]
        d_only = cases[digit]["source_changed_d"].bool()
        for node in top:
            j = tuple(node[:2])
            x = node[2]
            bit_shift = (arm.get_reads(j,"c0s9")[:, CARRY_TOKEN,x]-arm.get_reads(j,"c1s9")[:,CARRY_TOKEN,x])
            active = gate[arm.tap.site_of[j[1]]][:,CARRY_TOKEN,x]
            paired = (bit_shift*active).abs()
            ranking[node] += float(min(paired[d_only].mean(), paired[~d_only].mean())) * top[node]
    proposed = stable_rank(ranking, 16)
    if proposed:
        proposals.append(proposed)
    restricted = [n for n in prior["source"] if n[0] == prior["receiver"][0][0] and n[1] == "v_proj"]
    if restricted and restricted != prior["source"]:
        proposals.append(restricted)

    def score(nodes):
        result = []
        for digit in (2,5):
            measured = source_tests(cubes_by_digit[digit], nodes, prior["receiver"])
            edited_d = cases[digit]["source_changed_d"].numpy().astype(bool)
            for r in measured.values():
                effect = r["transfer"] - .5*(np.abs(r["identity"]) + np.abs(r["sum"]))
                result.extend((effect[edited_d].mean(),effect[~edited_d].mean()))
        return float(min(result))

    scores = [score(group) for group in proposals]
    best = int(np.argmax(scores))
    return (proposals[best], [dict(group=g, score=x) for g,x in zip(proposals,scores,strict=True)],
            [edges[tuple(n)] for n in proposals[best] if tuple(n) in edges])


def discovery(data, cubes_by_digit, prior, cases):
    source, source_choices, source_edges = source_proposals(cubes_by_digit, prior, cases)
    collective = Counter()
    position_plans = {}
    for digit, cube in cubes_by_digit.items():
        tokens = (data.dpos(digit), data.epos(digit), CARRY_TOKEN, 11, 12)
        rankings, links = Counter(), {}
        for off in (8,10):
            scores, entries = ranks(cube, prior["receiver"], tokens, off)
            rankings.update(scores)
            links.update(entries)
        local, whole = Counter(), Counter()
        for key, value in rankings.items():
            if key[3] in tokens[:2]:
                local[key] = value
            elif key[3] in (CARRY_TOKEN, 11):
                whole[key] = value
        for n in stable_rank(whole, 24, source):
            collective[n] += whole[n] / max(1e-12, max(whole.values()))
        local_choices = [stable_rank(Counter({k:v for k,v in local.items() if k[3] == token}), 12)
                         for token in tokens[:2]]
        local_choices.append(stable_rank(local, 18))
        options = [dict(group=g, score=float(min(quick(cube, source, g, off) for off in (8,10))))
                   for g in local_choices if g]
        winner = max(options, key=lambda x:x["score"]) if options else dict(group=[], score=None)
        mid = stable_rank(Counter({k:v for k,v in rankings.items() if k[3]==12}), 8, [*source,*winner["group"]])
        position_plans[str(digit)] = dict(local=winner, candidates=options, intermediate=mid,
                                         ranked_edges=[links[k] for k in stable_rank(rankings,48)],
                                         local_edges=[links[k] for k in winner["group"] if k in links],
                                         mid_edges=[links[k] for k in mid if k in links])
    global_choices = []
    for token in (CARRY_TOKEN,11):
        group = stable_rank(Counter({k:v for k,v in collective.items() if k[3]==token}), 18, source)
        if group:
            scores = [quick(cubes_by_digit[d], source, group, off) for d in cubes_by_digit for off in (8,10)]
            global_choices.append(dict(group=group, score=float(min(scores)), by_context=scores))
    best = max(global_choices,key=lambda v:v["score"]) if global_choices else dict(group=[],score=None)
    return dict(**prior,A=source,A_proposals=source_choices,A_edges=source_edges,positions=position_plans,
                collective=best,collective_proposals=global_choices)


def finite_probe(cube, group, receiver, edges, bit):
    arm = view(cube, f"c{bit}s9")
    matches = [edge for edge in edges if tuple(edge["source"]) in set(map(tuple,group))]
    if not matches:
        return []
    result = []
    for edge in sorted(matches,key=lambda e:-e["rank"])[:2]:
        a, b = edge["source"], edge["target"]
        assert tuple(b) in set(map(tuple,receiver)) and a[3] <= b[3]
        out = sequence_edge(arm.tap, arm.comps, arm.gates["ER"], tuple(a[:2]), tuple(b[:2]),
                            a[2],b[2],arm.tokens["ER"],b[3],source_positions=[a[3]])
        result.append(dict(**edge, finite=out["finite_effect"].tolist(), first_order=out["first_order_context"].tolist(),
                           clean_read=out["clean_coefficient"].tolist()))
    return result


def measure(cube, case, plan, candidate, association, out, *, global_test=False):
    digit, model = case["digit"], cube.tap.n
    receiver, relay = plan["receiver"], plan["relay"]
    source = source_tests(cube, plan["A"], receiver)
    point = plan["positions"][str(digit)]
    options, controls = {}, {}
    mid = [] if global_test else point["intermediate"]
    for off in (8,10):
        options[off], controls[off] = factorial(cube, plan["A"], candidate, receiver, relay, mid, off, association,
                                              singles=digit in (2,5) and not global_test)
    group_name = "collective" if global_test else "local"
    natural = {off:native_interaction(cube,receiver,off) for off in (8,10)} if not global_test else {}
    roles = statistics(source, options, case, natural)
    row = dict(model=model,digit=digit,group=group_name,roles=roles,positions=point,
               operator_receipts={
                   "carry":operator_receipt(cube,plan["A"],"c0s9","c1s9"),
                   "transit":operator_receipt(cube,candidate,"c1s9","c1s8"),
                   "receiver":operator_receipt(cube,receiver,"c0s9","c1s9"),
                   "relay":operator_receipt(cube,relay,"c0s9","c1s9"),
                   "intermediate":operator_receipt(cube,mid,"c1s9","c1s8"),
               },
               finite={
                   "carry_to_receiver":finite_probe(cube,plan["A"],receiver,plan["A_edges"],0),
                   "transit_to_receiver":finite_probe(cube,candidate,receiver,point["ranked_edges"] if global_test else point["local_edges"],1),
                   "intermediate_to_receiver":finite_probe(cube,mid,receiver,point["mid_edges"],0),
                   "receiver_to_relay":finite_probe(cube,receiver,relay,[
                       dict(source=[*e["source"],12],target=[*e["sink"],12],rank=abs(e["signed_E"]),signed_e=e["signed_E"])
                       for e in plan["archived_relay_edges"]],0),
               })
    dest = out / f"M{model}_digit{digit}_{group_name}.json"
    write_json(dest, convert(dict(**row, raw=dict(carry=source,factorial=options,natural=natural), controls=controls)))
    return dict(**row, raw_file=dest.name, raw_sha256=sha256(dest))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--plan-sha")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.plan and sha256(args.plan) != args.plan_sha:
        raise SystemExit("confirmation requires the exact sealed plan digest")
    torch.set_num_threads(2)
    world, enc, state, comps, _, associations, _, manifest = load_setup(args)
    import data

    old = prior_paths()
    seen, provenance = exclude_past()
    args.out.mkdir(parents=True, exist_ok=False)
    planfile = args.out / "plan.json"
    manifest.update(seed=2, protocol_sha256=sha256(STUDY / "PROTOCOL.md"),
                    prior_inputs=provenance, prior_plans={str(path):sha256(path) for path in
                    (ROOT/"discovery/plan.json.gz",ROOT/"relay/plan.json.gz",ROOT/"relay/result.json.gz")})
    frozen = load_json(args.plan) if args.plan else None
    if frozen:
        for k in ("seed","checkpoint_sha256","protocol_sha256","prior_plans"):
            assert frozen["manifest"][k] == manifest[k]
        earlier_inputs = args.plan.with_name("inputs.json")
        assert sha256(earlier_inputs) == frozen["manifest"]["inputs_sha256"] and args.smoke == frozen["manifest"]["smoke"]
        seen.update(excluded_input_ids(load_json(earlier_inputs)))
    count = 8 if args.smoke else (64 if frozen else 32)
    case_sets = {}
    for digit in (2,3,4,5):
        case_sets[digit] = cubes(data,count,digit,"confirmation" if frozen else "discovery",
                                (693702 if frozen else 702139)+digit,seen,shams=True)
        seen.update(i for row in case_sets[digit]["input_ids"] for i in row)
        print("inputs", digit, count, flush=True)
    inputs = args.out / "inputs.json"
    write_json(inputs,convert(list(case_sets.values())))
    manifest.update(inputs_sha256=sha256(inputs), tuples_per_digit=count, smoke=args.smoke, plan_sha256=args.plan_sha)
    encodings = {d:encoded(data,world,enc,state,c) for d,c in case_sets.items()}
    plans, confirmed = {}, []
    for model in ((10,) if args.smoke else MODELS):
        cubes_by_digit = {d:make_cube(model,world,comps,e) for d,e in encodings.items()}
        if not frozen:
            plans[str(model)] = discovery(data,cubes_by_digit,old[model],case_sets)
            print("discovery",model,"A",len(plans[str(model)]["A"]),
                  "collective",plans[str(model)]["collective"]["score"],
                  "local",[p["local"]["score"] for p in plans[str(model)]["positions"].values()],flush=True)
            continue
        plan = frozen["plans"][str(model)]
        for digit, cube in cubes_by_digit.items():
            trials = [(plan["positions"][str(digit)]["local"]["group"], False)]
            if plan["collective"]["group"] and plan["collective"]["score"] > 0:
                trials.append((plan["collective"]["group"],True))
            for group, isglobal in trials:
                if not group:
                    continue
                row = measure(cube,case_sets[digit],plan,group,associations["carry_propagation"],args.out,
                              global_test=isglobal)
                confirmed.append(row)
                keys = ("carry_detection","transit_detection","receiver_combination","native_receiver","attention_localization",
                        "intermediate","relay_combination")
                print("confirm",model,digit,row["group"], {k:all(v[k] for v in row["roles"].values()) for k in keys},flush=True)
    if frozen:
        write_json(args.out/"result.json",convert(dict(manifest=manifest,plans=frozen["plans"],rows=confirmed)))
    else:
        write_json(planfile,convert(dict(manifest=manifest,plans=plans)))
        planfile.chmod(0o444)


if __name__ == "__main__":
    main()
