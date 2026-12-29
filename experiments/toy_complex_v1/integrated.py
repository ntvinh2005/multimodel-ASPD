"""Test exact local-addition and carry composition in the native model."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.toy_completion_v1.audit import sha256, write_json
from experiments.toy_completion_v1.cases import case_id, excluded_input_ids
from experiments.toy_completion_v1.core import frozen_gates, sequence_edge
from experiments.toy_distributed_v1.intervene import Arm
from experiments.toy_distributed_v1.run import load_json
from experiments.toy_shared_v1.edits import clean_coeff, donor_delta, run_edit, slots, unit_random
from experiments.toy_shared_v1.run import bank, direction_controls, eq27_candidates

from .run import STUDY_PATH, exclusions, load_setup, plan_key, serial

CELLS = ("ER", "EC", "EL", "EJ")
PAIRS = ((0, 1, "carry"), (2, 3, "carry"), (0, 2, "local"), (1, 3, "local"))


def factorial_cases(data, wrap, split, size, seed, excluded):
    rng = torch.Generator().manual_seed(seed)
    seen = set(excluded)
    accepted = [0, 0]
    rows = []
    keys = ("D", "DS", "ER", "EC", "EL", "EJ", "ES", "EX")
    for _ in range(1800):
        d, e = (torch.randint(0, 10, (65536, 5), generator=rng) for _ in (0, 1))
        local_step = torch.randint(2, 8, (len(d),), generator=rng)
        local_step *= 2 * torch.randint(0, 2, (len(d),), generator=rng) - 1
        carry_step = torch.randint(1, 5, (len(d),), generator=rng)
        distance = torch.randint(0, 4, (len(d),), generator=rng) % carry_step
        e[:, 0] %= 10 - d[:, 0]
        e[:, 2:4] = 9 - d[:, 2:4]
        bit = torch.randint(0, 2, (len(d),), generator=rng)
        e[:, 1] = 9 - d[:, 1] + bit + (2 * bit - 1) * distance
        c, local, joint, sham = (e.clone() for _ in range(4))
        for x in (c, joint):
            x[:, 1] += (1 - 2 * bit) * carry_step
        for x in (local, joint):
            x[:, 4] += local_step
        sham[:, 1] -= (1 - 2 * bit) * carry_step
        ds = d.clone()
        ds[:, 4] -= local_step
        streams = (e, c, local, joint, sham, local)
        operands = (d,) * 5 + (ds,)
        base_digit = (d[:, 4] + e[:, 4]) % 10
        local_result = base_digit + local_step
        keep = ((base_digit == 9) | (local_result >= 9) | (local_result < 0)) == wrap
        keep &= torch.stack([(v >= 0).all(1) & (v < 10).all(1) for v in (*operands, *streams)]).all(0)
        for a, b in zip(operands, streams, strict=True):
            keep &= data.in_split(a, b, split)
        for i in keep.nonzero().flatten().tolist():
            direction = int(bit[i])
            if accepted[direction] == size // 2:
                continue
            ids = [case_id(a[i], b[i]) for a, b in zip(operands, streams, strict=True)]
            if seen.intersection(ids):
                continue
            seen.update(ids)
            values = (d, ds, *streams)
            rows.append((tuple(v[i] for v in values), direction, ids, int(local_step[i]), int(carry_step[i])))
            accepted[direction] += 1
            if len(rows) == size:
                out = {key: torch.stack([row[0][j] for row in rows]) for j, key in enumerate(keys)}
                y = torch.stack([data.labels(out["D"], out[key], "sum")[:, 5] for key in CELLS]).T
                bits = torch.tensor([r[1] for r in rows])
                assert torch.equal(y[:, 1], (y[:, 0] + 1 - 2 * bits) % 10)
                increments = torch.tensor([r[3] for r in rows])
                assert torch.equal(y[:, 2], (y[:, 0] + increments) % 10)
                assert torch.equal(y[:, 3], (y[:, 1] + increments) % 10)
                assert torch.equal(y[:, 0], data.labels(out["DS"], out["EX"], "sum")[:, 5])
                assert torch.equal(y[:, 0], data.labels(out["D"], out["ES"], "sum")[:, 5])
                return dict(**out, answers=y, recipient_bit=bits, input_ids=[r[2] for r in rows],
                            carry_step=[r[4] for r in rows], local_step=increments, wrap=wrap)
    raise RuntimeError(f"insufficient factorial cases for stratum {wrap}: {accepted}")


class DigitArm(Arm):
    def score(self, logits):
        return logits[:, self.q, :10].float().cpu().numpy()


def encoded_case(data, world, encoder, state, case):
    tokens = {k: data.tokens(case["DS" if k == "EX" else "D"], case[k])
              for k in (*CELLS, "ES", "EX")}
    gates = {"ER": frozen_gates(world, encoder, state["S0"], tokens["ER"])}
    return tokens, gates, data.qpos(5), case["answers"][:, 0], case["answers"][:, 1]


def proposals(arm, receiver, data):
    groups = {}
    for name, donor, position in (("local_e", "EL", data.epos(5)), ("local_d", "EX", data.dpos(5))):
        native_c, sham = arm.inputs["EC"], arm.inputs["ES"]
        arm.inputs["EC"], arm.inputs["ES"] = arm.inputs[donor], arm.inputs["ER"]
        # The cached reads are specific to the temporary changed/sham pair.
        arm.reads.clear()
        sender, edges = eq27_candidates(arm, arm, list(map(tuple, receiver)), position, 24)
        arm.inputs["EC"], arm.inputs["ES"] = native_c, sham
        arm.reads.clear()
        groups[name] = dict(source=sender, sink=receiver, edges=edges, token=position)
    return groups


def margins(predictions, left, right):
    index = np.arange(len(left))
    return predictions[index, right] - predictions[index, left]


def outcome(arm, case, path, association):
    carry = path["carry"]
    nodes = {name: list(map(tuple, plan["source"])) for name, plan in path.items()}
    receiver = list(map(tuple, carry["sink"]))
    A, E, D = (slots(arm, nodes[name], path[name]["token"], arm) for name in ("carry", "local_e", "local_d"))
    B = slots(arm, receiver, arm.q, arm)
    base_b = clean_coeff(arm, B)
    carry_edit = bank(A, donor_delta(arm, A, "EC"))
    carry_sham = bank(A, donor_delta(arm, A, "ES"))
    local_edit = bank(E, donor_delta(arm, E, "EL"))
    local_sham = (bank(E, donor_delta(arm, E, "EX")), bank(D, donor_delta(arm, D, "EX")))
    configurations = ((), (carry_edit,), (local_edit,), (carry_edit, local_edit))
    expected = case["answers"].numpy()
    all_edits = [*nodes["carry"], *nodes["local_e"], *nodes["local_d"], *receiver]
    random_controls = []
    control_manifest = {}
    for name, (shape, values, _) in (("carry", carry_edit), ("local", local_edit)):
        irrelevant, random, receipt = direction_controls(shape, arm, association, all_edits)
        control_manifest[name] = receipt
        random_controls.append([bank(shape, values, axes)
                                for axes in (irrelevant, *random, unit_random(shape, 793315 + arm.tap.n))])
    result = {}
    trials = []
    for i, banks in enumerate(configurations):
        logits, changed = run_edit(arm, inject=banks, capture=B)
        cut, _ = run_edit(arm, inject=banks, clamp=(bank(B, base_b),))
        replay, _ = run_edit(arm, clamp=(bank(B, changed),))
        replay_control, _ = run_edit(arm, clamp=(bank(B, changed, unit_random(B, 893312 + arm.tap.n)),))
        result[f"accuracy_{CELLS[i]}"] = (logits.argmax(1) == expected[:, i]).astype(float)
        result[f"native_accuracy_{CELLS[i]}"] = (arm.score(arm.clean[CELLS[i]]).argmax(1) == expected[:, i]).astype(float)
        trials.append(dict(main=logits, cut=cut, replay=replay, replay_control=replay_control))
    for low, high, role in PAIRS:
        left, right = expected[:, low], expected[:, high]
        def diff(key, left=left, right=right, low=low, high=high):
            return margins(trials[high][key] - trials[low][key], left, right)

        other = configurations[low]
        sham = (carry_sham,) if role == "carry" else local_sham
        sham_logits, _ = run_edit(arm, inject=(*other, *sham))
        effect = diff("main")
        baseline = trials[low]["main"]
        native = margins(arm.score(arm.clean[CELLS[high]]) - arm.score(arm.clean[CELLS[low]]), left, right)
        scores = dict(effect=effect, native=native, transfer=effect - .10 * native,
                      mediated=effect - diff("cut"), blocking=.80 * effect - diff("cut"),
                      replay=diff("replay"), replay_control=diff("replay") - diff("replay_control"))
        sham_effect = margins(sham_logits - baseline, left, right)
        scores.update(sham=sham_effect, leakage_lower=.25 * effect + sham_effect,
                      leakage_upper=.25 * effect - sham_effect)
        controls = random_controls[0 if role == "carry" else 1]
        effects = [margins(run_edit(arm, inject=(*other, edit))[0] - baseline, left, right) for edit in controls]
        scores.update(irrelevant_control=effect - effects[0], random_learned_control=effect - np.stack(effects[1:-1]).mean(0),
                      norm_control=effect - effects[-1])
        result[f"{role}_{low}_{high}"] = scores
    lesion_banks = tuple(bank(shape) for shape in (A, D, E, B))
    destroyed, _ = run_edit(arm, lesion=lesion_banks)
    cut_and, _ = run_edit(arm, lesion=lesion_banks[:-1])
    restore, _ = run_edit(arm, lesion=lesion_banks[:-1], clamp=(bank(B, base_b),))
    norm, _ = run_edit(arm, lesion=tuple(bank(shape, direction=unit_random(shape, 30419))
                                        for shape in (A, D, E, B)))
    norm_restore, _ = run_edit(arm, lesion=lesion_banks[:-1], clamp=(bank(B, base_b, unit_random(B, 30421)),))
    left, right = expected[:, 1], expected[:, 0]
    result["supplementary"] = dict(clean_lesion=margins(trials[0]["main"] - destroyed, left, right),
                                   lesion_matched=margins(norm - destroyed, left, right),
                                   clean_restore=margins(restore - cut_and, left, right),
                                   restore_matched=margins(restore - norm_restore, left, right))
    return result, control_manifest


def summarize(raw, bit):
    generator = np.random.default_rng(28191)
    subsets = [np.flatnonzero(bit == b) for b in (0, 1)]
    draw = np.concatenate([generator.choice(n, (4000, len(n))) for n in subsets], axis=1)

    def statistics(x):
        return dict(mean=float(x.mean()), ci95=np.quantile(x[draw].mean(1), [.025, .975]).tolist())

    groups = {k: {n: statistics(v) for n, v in x.items()} if isinstance(x, dict) else statistics(x)
              for k, x in raw.items()}
    checks = {}
    for key, value in groups.items():
        if key.startswith("accuracy_"):
            checks[key] = value["mean"] >= .95
        elif key.startswith(("carry_", "local_")):
            checks[key] = all(v["ci95"][0] > 0 for n, v in value.items() if n not in ("effect", "native", "mediated", "sham"))
    return dict(contrasts=groups, checks=checks, passed=all(checks.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("archive", "ladder", "ladder-discovery", "out"):
        parser.add_argument("--" + field, required=True, type=Path)
    parser.add_argument("--relay-inputs", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    result_path = args.ladder / "result.json"
    ladder = load_json(result_path)
    assert ladder["manifest"]["smoke"] == args.smoke
    if args.smoke:
        models = [10]
    else:
        models = [n for n in range(1, 11) if n != 9 and
                  sum(r["model"] == n and r["context"] == "two" and r.get("passes", False)
                      for r in ladder["rows"]) == 2]
    assert models
    world, enc, state, components, _, associations, _, receipt = load_setup(args)
    import data

    excluded, prior = exclusions()
    inputs = args.ladder / "inputs.json"
    assert sha256(inputs) == ladder["manifest"]["inputs_sha256"]
    excluded.update(excluded_input_ids(load_json(inputs)))
    discovery_receipt = args.ladder_discovery / "plan.json"
    assert sha256(discovery_receipt) == ladder["manifest"]["plan_sha256"]
    discovery_inputs = args.ladder_discovery / "inputs.json"
    assert sha256(discovery_inputs) == load_json(discovery_receipt)["manifest"]["inputs_sha256"]
    excluded.update(excluded_input_ids(load_json(discovery_inputs)))
    if args.relay_inputs:
        excluded.update(excluded_input_ids(load_json(args.relay_inputs)))
        prior[str(args.relay_inputs)] = sha256(args.relay_inputs)
    path = args.out
    path.mkdir(parents=True, exist_ok=False)
    discovery = factorial_cases(data, False, "discovery", 8 if args.smoke else 48, 441710, excluded)
    excluded.update(i for row in discovery["input_ids"] for i in row)
    write_json(path / "discovery.json", [serial(discovery)])
    encoded = encoded_case(data, world, enc, state, discovery)
    plans = {}
    for model in models:
        arm = DigitArm(world.taps[model], components, *encoded)
        carry_family = "chain" if args.smoke else "transit"
        carry = ladder["plans"][plan_key(model, carry_family)]
        ranked = proposals(arm, carry["sink"], data)
        plans[str(model)] = dict(carry={**carry, "token": data.epos(2)}, **ranked)
        print("integrated discovery", model, {name: len(q["source"]) for name, q in ranked.items()}, flush=True)
    plan_path = path / "plan.json"
    write_json(plan_path, dict(ladder_sha256=sha256(result_path), discovery_sha256=sha256(path / "discovery.json"),
                               protocol_sha256=sha256(STUDY_PATH / "INTEGRATION.md"), plans=plans))
    plan_path.chmod(0o444)
    sealed = sha256(plan_path)
    cases, evaluated = [], []
    for wrap in (False, True):
        case = factorial_cases(data, wrap, "confirmation", 8 if args.smoke else 96, 511207 + wrap, excluded)
        cases.append(serial(case))
        excluded.update(i for row in case["input_ids"] for i in row)
        encoded = encoded_case(data, world, enc, state, case)
        for model in models:
            arm = DigitArm(world.taps[model], components, *encoded)
            plan = plans[str(model)]
            raw, controls = outcome(arm, case, plan, associations["carry_propagation"])
            output = dict(model=model, wrap=wrap, controls=controls, evidence=summarize(raw, case["recipient_bit"].numpy()))
            for key in ("carry", "local_e", "local_d"):
                output[key + "_edges"] = []
                for edge in sorted(plan[key]["edges"], key=lambda e: -abs(e["signed_E"]))[:2]:
                    source, target = edge["source"], edge["target"]
                    measured = sequence_edge(arm.tap, components, arm.gates["ER"], tuple(source[:2]), tuple(target[:2]),
                                             source[2], target[2], arm.tokens["ER"], arm.q,
                                             source_positions=[plan[key]["token"]])
                    output[key + "_edges"].append(dict(source=source, target=target,
                                                      first_order=measured["first_order_context"].tolist(),
                                                      finite=measured["finite_effect"].tolist()))
            raw_path = path / f"M{model}_wrap{int(wrap)}.json"
            write_json(raw_path, {**output, "raw": {k:{n: v.tolist() for n, v in x.items()}
                                                  if isinstance(x, dict) else x.tolist() for k, x in raw.items()}})
            evaluated.append({**output, "raw_file": raw_path.name, "raw_sha256": sha256(raw_path)})
            print("integrated confirmation", model, "wrap", wrap, output["evidence"]["passed"], flush=True)
    assert sha256(plan_path) == sealed
    write_json(path / "inputs.json", cases)
    receipt.update(plan_sha256=sealed, inputs_sha256=sha256(path / "inputs.json"),
                   ladder_sha256=sha256(result_path), prior_exclusion_sources=prior, smoke=args.smoke)
    write_json(path / "result.json", dict(manifest=receipt, rows=evaluated, plans=plans))


if __name__ == "__main__":
    main()
