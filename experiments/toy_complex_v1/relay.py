"""Trace and test downstream MLP relay of the existing four-hop receiver."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.toy_completion_v1.audit import sha256, write_json
from experiments.toy_completion_v1.cases import excluded_input_ids
from experiments.toy_completion_v1.core import matrix_stage
from experiments.toy_distributed_v1.intervene import Arm
from experiments.toy_distributed_v1.run import load_json
from experiments.toy_shared_v1.edits import clean_coeff, donor_delta, run_edit, slots, unit_random
from experiments.toy_shared_v1.followup import measure_relay_edges, select_relay_edges
from experiments.toy_shared_v1.run import (
    bank,
    eq27_candidates,
    finite_edges,
    statistics,
    supplies,
    twins,
)

from .cases import make_case
from .run import STUDY_PATH, blocker_effects, exclusions, load_setup, make_arms, plan_key, serial


def nodes(plan, role):
    return list(map(tuple, plan[role]))


def receiver_replay(pair, plan, source):
    arm, other = pair
    A = slots(arm, nodes(plan, "source"), source, other)
    B = slots(arm, nodes(plan, "sink"), arm.q, arm)
    return B, [run_edit(arm, inject=(bank(A, donor_delta(arm, A, donor)),), capture=B)[1]
               for donor in ("EC", "ES")]


def downstream_group(pair, plan, source, *, direct=False):
    arm = pair[0]
    receiver = nodes(plan, "sink")
    layer = max(n[0] for n in receiver)
    latest = max(matrix_stage(n[:2]) for n in receiver)
    matrices = [j for j in arm.factors if j[1] in ("gate_proj", "up_proj", "down_proj")
                and j[0] >= layer and matrix_stage(j) > latest]
    if not matrices:
        return []
    stage = min(map(matrix_stage, matrices))
    candidates = [(*j, i) for j in matrices if matrix_stage(j) == stage for i in range(len(arm.factors[j][0]))]
    downstream = slots(arm, candidates, arm.q, arm)
    receiver_slots, payloads = receiver_replay(pair, plan, source)
    if direct:
        sender = slots(arm, nodes(plan, "source"), source, pair[1])
        payloads = [donor_delta(arm, sender, kind) for kind in ("EC", "ES")]
        reads = [run_edit(arm, inject=(bank(sender, payload),), capture=downstream)[1] for payload in payloads]
    else:
        reads = [run_edit(arm, clamp=(bank(receiver_slots, payload),), capture=downstream)[1] for payload in payloads]
    ranked = [(float(score), (*j, k)) for j in downstream
              for k, score in enumerate((reads[0][j] - reads[1][j]).abs().mean(dim=0))
              if score > 1e-7]
    return [n for _, n in sorted(ranked, key=lambda x: (-x[0], x[1]))[:6]]


def relay_arms(pair, source, plan, mid):
    output = {}
    for slot, label in enumerate(("pass", "off")):
        arm, other = pair[slot], pair[1 - slot]
        A = slots(arm, nodes(plan, "source"), source, other)
        B = slots(arm, nodes(plan, "sink"), arm.q, arm)
        C = slots(arm, mid, arm.q, arm)
        base_c = clean_coeff(arm, C)
        norm = unit_random(C, 73708 + arm.tap.n)
        trials = []
        # Match the numerical sender edit across off and pass recipients.
        for donor in ("EC", "ES"):
            shift = donor_delta(pair[0], A, donor)
            bounced, values = run_edit(arm, inject=(bank(A, shift),), capture=B)
            replay, captured = run_edit(arm, clamp=(bank(B, values),), capture=C)
            cut, _ = run_edit(arm, clamp=(bank(B, values), bank(C, base_c)))
            rest, _ = run_edit(arm, clamp=(bank(C, captured),))
            random, _ = run_edit(arm, clamp=(bank(C, captured, norm),))
            trials.append(np.stack([bounced, replay, replay - cut, rest, random]))
        sent, replay_b, block_c, replay_c, norm_c = trials[1] - trials[0]
        output[label] = dict(sender=sent, receiver_replay=replay_b, relay_block=block_c,
                             relay_replay=replay_c, relay_random=norm_c)
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "discovery", "ladder", "out"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    ladder = load_json(args.ladder / "result.json")
    assert ladder["manifest"]["smoke"] == args.smoke
    models = [m for m in range(1, 11) if m != 9
              and sum(r["model"] == m and r["context"] == "four" and r.get("passes", False)
                      for r in ladder["rows"]) == 2]
    additional = [m for m in (5, 6) if not args.smoke and m not in models]
    models.extend(additional)
    assert models
    world, enc, state, comps, _, association, _, manifest = load_setup(args)
    import data

    excluded, sources = exclusions()
    initial = args.discovery / "inputs.json"
    locked = load_json(args.discovery / "plan.json")
    assert sha256(initial) == locked["manifest"]["inputs_sha256"]
    assert sha256(args.discovery / "plan.json") == ladder["manifest"]["plan_sha256"]
    for fp, digest in ((initial, locked["manifest"]["inputs_sha256"]),
                       (args.ladder / "inputs.json", ladder["manifest"]["inputs_sha256"])):
        assert sha256(fp) == digest
        excluded.update(excluded_input_ids(load_json(fp)))
    probe = next(r for r in load_json(initial) if r["context"] == "chain" and r["off_sum"] == 8)
    probe.update({k: torch.tensor(probe[k]) for k in ("D", "BD", "ER", "EC", "ES", "OR", "OC", "OS")})
    arms = make_arms(world, enc, state, data, probe)
    source = supplies(data, probe)[0]
    plan = {}
    for model in models:
        pair = [Arm(world.taps[model], comps, *item) for item in arms]
        original = ladder["plans"][plan_key(model, "chain")]
        alternative = None
        prior_receiver = nodes(original, "sink")
        if model == 6 and model in additional:
            alternatives = [p for p in original["proposals"] if p["sink"] == original["sink"]
                            and p["source"] != original["source"]]
            if alternatives:
                alternative = max(alternatives, key=lambda p: p["score"])
                _, ref = eq27_candidates(*pair, prior_receiver, source, 24)
                edges = [e for e in ref if list(e["source"]) in alternative["source"]]
                original = {**original, **alternative, "edges": edges}
            mid = []
        else:
            mid = downstream_group(pair, original, source, direct=model == 5 and model in additional)
        plan[str(model)] = dict(original=original, mid=mid, coverage_followup=model in additional,
                                alternative_sender=alternative is not None,
                                edges=select_relay_edges(pair[0], prior_receiver, mid) if mid else [])
        print("relay discovery", model, mid, flush=True)
    args.out.mkdir(parents=True, exist_ok=False)
    path = args.out / "plan.json"
    write_json(path, dict(plans=plan, protocol_sha256=sha256(STUDY_PATH / "RELAY.md"),
                          ladder_sha256=sha256(args.ladder / "result.json"), discovery_sha256=sha256(initial)))
    path.chmod(0o444)
    sealed = sha256(path)
    rows, inputs = [], []
    for off in (8, 10):
        case = make_case(data, 8 if args.smoke else 96, 6, 4, off, "confirmation", 301891 + off, excluded)
        inputs.append(serial(case))
        excluded.update(i for record in case["input_ids"] for i in record)
        arms = make_arms(world, enc, state, data, case)
        for model in models:
            hypothesis = plan[str(model)]
            row = dict(model=model, off_sum=off, coverage_followup=hypothesis["coverage_followup"])
            if not hypothesis["mid"] and not hypothesis["alternative_sender"]:
                rows.append({**row, "status": "NO_LATER_MLP_GROUP"})
                print("relay confirmation", model, off, "no eligible later group", flush=True)
                continue
            pair = [Arm(world.taps[model], comps, *item) for item in arms]
            original, mid = hypothesis["original"], hypothesis["mid"]
            extended = {**original, "sink": nodes(original, "sink") + mid}
            raw, controls = twins(*pair, extended, source, association["carry_propagation"],
                                  case["recipient_bit"].numpy(), off)
            staged = relay_arms(pair, source, original, mid) if mid else {
                label: {measure: np.zeros_like(values["swap"]) for measure in
                        ("receiver_replay", "relay_block", "relay_replay", "relay_random")}
                for label, values in raw.items()
            }
            on, blocked = staged["pass"], staged["off"]
            for label, values in staged.items():
                raw[label].update(values)
            raw["pass"].update(
                relay_block_scale=on["relay_block"] - .20 * on["receiver_replay"],
                relay_block_specificity=on["relay_block"] - blocked["relay_block"],
                relay_replay_specificity=on["relay_replay"] - np.abs(blocked["relay_replay"]),
                relay_replay_control=on["relay_replay"] - on["relay_random"],
            )
            evidence = statistics(raw, case["recipient_bit"].numpy())
            positions = blocker_effects(raw, case["blocker_position"])
            passed = (evidence["validated"] and set(positions) == {"2", "3", "4", "5"}
                      and all(v["effects"]["swap"]["ci95"][0] > 0 for v in positions.values()))
            relay_pass = passed and all(evidence["arms"]["pass"][key]["ci95"][0] > 0 for key in
                                        ("relay_block_scale", "relay_block_specificity",
                                         "relay_replay_specificity", "relay_replay_control"))
            row.update(evidence=evidence, controls=controls, blocker_positions=positions, extended_pass=passed,
                       relay_pass=relay_pass, edges=measure_relay_edges(pair, hypothesis["edges"]),
                       finite_edges=finite_edges(pair, original, source) if hypothesis["coverage_followup"] else [])
            pfile = args.out / f"M{model}_off{off}.json"
            write_json(pfile, {**row, "raw": {k:{n: v.tolist() for n, v in a.items()} for k, a in raw.items()}})
            rows.append({**row, "raw_file": pfile.name, "raw_sha256": sha256(pfile)})
            print("relay confirmation", model, off, passed, relay_pass, flush=True)
    assert sha256(path) == sealed
    write_json(args.out / "inputs.json", inputs)
    manifest.update(plan_sha256=sealed, inputs_sha256=sha256(args.out / "inputs.json"),
                    input_exclusion_sources=sources, smoke=args.smoke)
    write_json(args.out / "result.json", dict(manifest=manifest, plans=plan, rows=rows))


if __name__ == "__main__":
    main()
