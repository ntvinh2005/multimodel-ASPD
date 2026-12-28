"""Test the single prespecified extension of the repaired M10 carry path."""
from __future__ import annotations

import argparse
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
from experiments.toy_distributed_v1.intervene import Arm
from experiments.toy_distributed_v1.run import load_json

from .cases import make_pairs
from .edits import clean_coeff, donor_delta, run_edit, slots
from .run import (
    ANCHORS,
    bank,
    downstream_nominees,
    finite_edges,
    make_arms,
    statistics,
    supplies,
    twins,
)


def extension(plan, archived):
    attention = list(map(tuple, plan["sink"]))
    assert len(attention) == 3 and {n[:2] for n in attention} == {(2, "o_proj")}
    later = [
        group for group in downstream_nominees(archived)
        if min(matrix_stage(node[:2]) for node in group) > matrix_stage(attention[0][:2])
    ]
    assert len(later) == 1 and len(later[0]) == 6
    assert all(matrix_stage(node[:2]) < matrix_stage(attention[0][:2]) for node in plan["source"])
    return attention, later[0], {**plan, "sink": attention + later[0]}


def staged_replay(pair, plan, attention, mlp, source, raw):
    """Probe the attention-to-MLP relay under a frozen chosen sender edit."""
    a, b = pair
    sender_slots = slots(a, list(map(tuple, plan["source"])), source, b)
    delta = {donor: donor_delta(a, sender_slots, donor) for donor in ("EC", "ES")}
    for label, arm in zip(("pass", "off"), pair, strict=True):
        attention_slots, mlp_slots = (slots(arm, nodes, arm.q, arm) for nodes in (attention, mlp))
        base_o, base_m = clean_coeff(arm, attention_slots), clean_coeff(arm, mlp_slots)
        trial = {}
        for donor in ("EC", "ES"):
            injection = (bank(sender_slots, delta[donor]),)
            _, read_o = run_edit(arm, inject=injection, capture=attention_slots)
            cut_o, _ = run_edit(arm, inject=injection, clamp=(bank(attention_slots, base_o),))
            relay, read_m = run_edit(arm, clamp=(bank(attention_slots, read_o),), capture=mlp_slots)
            relay_cut, _ = run_edit(arm, clamp=(bank(attention_slots, read_o), bank(mlp_slots, base_m)))
            replay_m, _ = run_edit(arm, clamp=(bank(mlp_slots, read_m),))
            trial[donor] = np.stack([cut_o, relay, relay - relay_cut, replay_m])
        cut_o, relay, mediation, replay_m = trial["ES"] - trial["EC"]
        raw[label].update(
            attention_mediated=raw[label]["swap"] - cut_o,
            added_mlp_block=cut_o - raw[label]["cut"],
            attention_replay=relay,
            relay_block=mediation,
            relay_replay=replay_m,
        )
    for key in ("added_mlp_block", "relay_block", "relay_replay"):
        raw["pass"][key + "_specificity"] = raw["pass"][key] - raw["off"][key]


def select_relay_edges(arm, attention, mlp):
    edges = []
    for sink in mlp:
        values = context_parents(arm.tap, arm.comps, arm.gates["ER"], sink[:2], sink[2],
                                 arm.tokens["ER"], arm.q)
        for source in attention:
            signed = float(values[source[:2]][:, arm.q, source[2]].mean())
            edges.append(dict(source=source, sink=sink, signed_E=signed))
    return sorted(edges, key=lambda edge: -abs(edge["signed_E"]))[:2]


def measure_relay_edges(pair, frozen):
    rows = []
    for edge in frozen:
        sender, receiver = edge["source"], edge["sink"]
        record = dict(edge)
        for label, arm in zip(("pass", "off"), pair, strict=True):
            values = sequence_edge(arm.tap, arm.comps, arm.gates["ER"], sender[:2], receiver[:2],
                                   sender[2], receiver[2], arm.tokens["ER"], arm.q, source_positions=[arm.q])
            record[label] = {key: values[key].tolist() for key in ("first_order_context", "finite_effect")}
        rows.append(record)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "artifacts", "discovery", "initial", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    first = load_json(args.initial / "result.json")
    discover_path = args.discovery / "plan.json"
    discovered = load_json(discover_path)
    receipt = first["manifest"]
    assert not receipt["smoke"] and receipt["plan_sha256"] == sha256(discover_path)
    assert receipt["inputs_sha256"] == sha256(args.initial / "inputs.json")
    assert discovered["manifest"]["inputs_sha256"] == sha256(args.discovery / "inputs.json")
    assert len(first["rows"]) == 36
    protocol_sha = sha256(Path(__file__).with_name("FOLLOWUP.md"))
    archive_plan = args.artifacts / "discovery/plan.json"
    seed0 = receipt["loaded"][0]
    assert seed0["seed"] == 0 and sha256(archive_plan) == seed0["prior_graph_sha256"]
    checkpoint = Path(seed0["checkpoint"])
    assert sha256(checkpoint) == seed0["checkpoint_sha256"]
    population = args.archive / "runs/nat_v1"
    for model in receipt["source_models"]:
        assert sha256(population / Path(model["path"]).name) == model["sha256"]
    _, ev = legacy_modules(args.archive / "code")
    import data

    assert sha256(args.archive / "code/data.py") == receipt["tokenizer_sha256"]
    state, world, enc, _, comps = ev.load_state(str(population), str(checkpoint), torch.device("cpu"))
    candidate_path = Path("experiments/toy_completion_v1/results/phase2_groups/candidates.json")
    assert sha256(candidate_path) == seed0["candidates_sha256"]
    associations = load_json(candidate_path)["gate_function_associations"]["carry_propagation"]
    prior = load_json(archive_plan)["groups"]["carry_propagation:M10"]
    plan6 = discovered["plans"]["0:M6"]
    attention, mlp, plan10 = extension(discovered["plans"]["0:M10"], prior)
    original = load_json(args.discovery / "inputs.json")
    case = {key: torch.tensor(value) if key in ("D", "ER", "EC", "ES", "OR", "OC", "OS") else value
            for key, value in original[0].items()}
    arm = Arm(world.taps[10], comps, *make_arms(world, enc, state, data, case)[0])
    relay = select_relay_edges(arm, attention, mlp)

    args.out.mkdir(parents=True, exist_ok=False)
    plan_file = args.out / "plan.json"
    write_json(plan_file, dict(commit=git_sha(), checkpoint=seed0, protocol_sha256=protocol_sha,
                               first_result_sha256=sha256(args.initial / "result.json"),
                               first_plan_sha256=receipt["plan_sha256"], M6=plan6, M10=plan10,
                               attention=attention, mlp=mlp, relay_edges=relay))
    plan_file.chmod(0o444)
    frozen_digest = sha256(plan_file)
    excluded = {i for context in original + load_json(args.initial / "inputs.json") for row in context["input_ids"] for i in row}
    for filename, digest in receipt["prior_exclusion_sources"].items():
        path = Path(filename)
        assert sha256(path) == digest
        excluded.update(excluded_input_ids(load_json(path)))

    results, inputs = [], []
    for digit, chain, off in ANCHORS["confirmation"]:
        case = make_pairs(data, 96, digit, chain, off, "confirmation",
                          2026125910 + digit + 100 * chain + 1000 * off, excluded)
        excluded.update(i for row in case["input_ids"] for i in row)
        inputs.append({k: v.tolist() if isinstance(v, torch.Tensor) else v for k, v in case.items()})
        tensor_arms = make_arms(world, enc, state, data, case)
        source = supplies(data, case)[0]
        bit = case["recipient_bit"].numpy()
        for model, plan in ((6, plan6), (10, plan10)):
            pair = [Arm(world.taps[model], comps, *arm) for arm in tensor_arms]
            raw, controls = twins(*pair, plan, source, associations, bit, off)
            row = dict(seed=0, model=model, digit=digit, chain=chain, off_sum=off,
                       active_anchors=dict(source=source, sink=data.qpos(digit)), controls=controls)
            if model == 10:
                staged_replay(pair, plan, attention, mlp, source, raw)
                row["relay_edges"] = measure_relay_edges(pair, relay)
            row["finite_edges"] = finite_edges(pair, plan, source)
            row["evidence"] = statistics(raw, bit)
            name = f"m{model}_d{digit}_r{chain}_off{off}.json"
            sidecar = args.out / name
            write_json(sidecar, {**row, "raw": {k: {n: x.tolist() for n, x in v.items()} for k, v in raw.items()}})
            row.update(raw_file=name, raw_sha256=sha256(sidecar))
            results.append(row)
            print("followup", model, digit, chain, off, row["evidence"]["validated"], flush=True)
    assert sha256(plan_file) == frozen_digest
    path = args.out / "inputs.json"
    write_json(path, inputs)
    manifest = dict(commit=git_sha(), plan_sha256=frozen_digest, inputs_sha256=sha256(path),
                    device="cpu", torch=torch.__version__, tuples=96, protocol_sha256=protocol_sha,
                    checkpoint=seed0, exclusions=len(excluded) - 96 * 6 * len(inputs))
    write_json(args.out / "result.json", dict(manifest=manifest, rows=results))


if __name__ == "__main__":
    main()
