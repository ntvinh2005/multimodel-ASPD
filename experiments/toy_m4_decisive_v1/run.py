"""Run the sealed E5 K/V attribution and single compact extension experiment."""

from __future__ import annotations

import argparse
import gzip
import hashlib
from pathlib import Path

import numpy as np
import torch

from experiments.toy_completion_v1.audit import sha256
from experiments.toy_completion_v1.cases import excluded_input_ids
from experiments.toy_completion_v1.core import frozen_gates, sequence_edge
from experiments.toy_complex_v1.run import load_setup
from experiments.toy_distributed_v1.run import load_json
from experiments.toy_m4_circuit_v1.aggregate import (
    bootstrap_outputs,
    flatten,
    measure,
    routes,
    summarize_precedence,
)
from experiments.toy_m4_circuit_v1.common import inputs_and_plan, physical, probe, write
from experiments.toy_m4_circuit_v1.states import carry, configurations, sample
from experiments.toy_mechanism_v1.edits import bank_group, controls_for
from experiments.toy_mechanism_v1.stats import draws, summary
from experiments.toy_shared_v1.edits import clean_coeff, run_edit, unit_random
from experiments.toy_shared_v1.run import bank
from experiments.toy_split_carry_v1.global_probe import build_arm
from experiments.toy_split_carry_v1.local import forward, transfers

from .physics import (
    MATRICES,
    fixed_support_span,
    residual_parts,
    select_rank_one,
    summarize_gaps,
    trace,
)

PAST = Path("experiments/toy_m4_circuit_v1/results")
STUDY = Path("experiments/toy_m4_decisive_v1")
TOKEN = 6
BUDGET = 6
CONTROL_NAMES = ("irrelevant", "learned", "norm")


def past():
    seen, hashes, _, _ = inputs_and_plan()
    for stage in ("digit3", "local", "global", "residual", "precedence"):
        folder = PAST / stage
        result = load_json(folder / "result.json.gz")
        manifest = result["manifest"]
        assert manifest["seed"] == 2 and not manifest["smoke"]
        sets = [("inputs.json.gz", "inputs_sha256"), ("plan.json.gz", "plan_sha256")]
        if stage == "global":
            sets.append(("discovery_inputs.json.gz", "discovery_sha256"))
        for filename, expected in sets:
            address = folder / filename
            assert (
                hashlib.sha256(gzip.decompress(address.read_bytes())).hexdigest()
                == manifest[expected]
            )
            hashes[str(address)] = sha256(address)
            if "inputs" in filename:
                seen.update(excluded_input_ids(load_json(address)))
    primary = load_json(PAST / "global/plan.json.gz")
    targets = load_json(PAST / "precedence/plan.json.gz")["cells"]
    assert len(targets) == 8 and all(row[1][-1] in (8, 10) for row in targets)
    return seen, hashes, primary["path"], primary["plans"], targets


def collect(case, arm, native_gate, original):
    locations = {matrix: [TOKEN] for matrix in MATRICES}
    paired, _ = physical(arm, "J1", locations)
    isolated, _ = physical(arm, "T5", locations)
    recorder, tap = trace(probe(arm), TOKEN)
    ref, _ = forward(recorder, original, ordered=True)
    result = {}
    for matrix in MATRICES:
        x, y, y_circuit = tap.reads[matrix]
        target = paired[matrix][0][1].float()
        v, u = arm.factors[matrix]
        site = arm.tap.site_of[matrix[1]]
        g0, g1 = arm.gates["ER"][site][:, TOKEN], native_gate[site][:, TOKEN]
        read = x @ v.T
        joint = arm.get_reads(matrix, "J1")[:, TOKEN]
        independent = arm.get_reads(matrix, "T5")[:, TOKEN]
        bias = arm.comps.b[f"4|{matrix[0]}|{matrix[1]}"].detach()
        gap = target - y_circuit
        parts, diagnostics = residual_parts(
            y, y_circuit, target, read, independent, joint, g0, g1, u, bias
        )
        delta = (independent - read) * g0
        # Bias cancels in deltas but remains in absolute reconstruction errors.
        closure = float((gap - sum(parts.values())).abs().max())
        if closure > 2e-4:
            raise ValueError(
                f"Fixed-support K/V accounting failed at {case['carry'], case['states']}"
            )
        result[matrix] = dict(
            gap=gap,
            terms=parts,
            diagnostics=diagnostics,
            unit_u=u,
            delta=delta,
            y_circuit=y_circuit,
            native_error=target - ((joint * g1) @ u + bias),
            base_error=y - ((read * g0) @ u + bias),
            span_residual_norm=fixed_support_span(gap, g0, u),
            donor_on_off=g1 & ~g0,
            donor_gate=g1,
            closure=closure,
        )
    return result, ref, paired, isolated


def interventions(arm, original, paired, isolated, records):
    result = {
        "native_joint_on_circuit": forward(probe(arm, replace=paired), original, ordered=True)[0],
        "native_joint_on_clean": run_edit(probe(arm, replace=paired))[0],
        "native_independent_on_circuit": forward(
            probe(arm, replace=isolated), original, ordered=True
        )[0],
    }
    for name in records[MATRICES[0]]["diagnostics"]:
        stage = {matrix: [(TOKEN, records[matrix]["diagnostics"][name])] for matrix in MATRICES}
        result[name] = forward(probe(arm, replace=stage), original, ordered=True)[0]
    return result


def control_trial(arm, native, original, nodes, path, record, association):
    receiver = bank_group(arm, path["R"])[0]
    original_result, original_reads = forward(probe(arm), original, ordered=True, capture=receiver)
    extension = transfers(arm, bank_group(arm, nodes), "T5", ordered=True)
    extended = original + extension
    recorder, tap = trace(probe(arm), TOKEN)
    predicted, _ = forward(recorder, extended, ordered=True)
    correct_receiver = bank(receiver, original_reads)
    blocked, _ = forward(probe(arm), extended, ordered=True, downstream=(correct_receiver,))

    native_receiver = bank_group(native, path["R"])[0]
    native_shape = bank_group(native, nodes)
    lesion = tuple(bank(shape) for shape in native_shape)
    actual = probe(native)
    native_original = run_edit(actual)[0]
    native_lesion = run_edit(actual, lesion=lesion)[0]
    baseline = clean_coeff(native, native_receiver)
    restored = run_edit(actual, lesion=lesion, clamp=(bank(native_receiver, baseline),))[0]
    restore_norm = run_edit(
        actual,
        lesion=lesion,
        clamp=(bank(native_receiver, baseline, unit_random(native_receiver, 44902)),),
    )[0]

    blocked_ops = [tuple(n[:3]) for group in (path["R"], path["A"], nodes) for n in group]
    blocked_ops.extend(
        (*matrix, feature)
        for shape, _, _ in original
        for matrix, slot in shape.items()
        for feature in slot.ids
    )
    controls, control_receipt = controls_for(arm, extension, association, blocked_ops)
    native_controls, lesion_receipt = controls_for(native, lesion, association, blocked_ops)
    outcomes = dict(
        original=original_result,
        extension=predicted,
        receiver_block=blocked,
        native=native_original,
        native_lesion=native_lesion,
        restore=restored,
        restore_norm=restore_norm,
    )
    for label, control, lesion_control in zip(
        CONTROL_NAMES, controls, native_controls, strict=True
    ):
        outcomes[f"control_{label}"] = forward(probe(arm), original + control, ordered=True)[0]
        outcomes[f"lesion_{label}"] = run_edit(actual, lesion=lesion_control)[0]

    residuals = {}
    for matrix in MATRICES:
        delta = record[matrix]["delta"]
        u = record[matrix]["unit_u"]
        base = record[matrix]["y_circuit"]
        ids = [n[2] for n in nodes if tuple(n[:2]) == matrix]
        write_added = delta[:, ids] @ u[ids]
        output = tap.reads[matrix][2]
        torch.testing.assert_close(output, base + write_added, atol=2e-4, rtol=2e-5)
        residuals[matrix] = record[matrix]["gap"] - write_added
    return outcomes, residuals, dict(transfer=control_receipt, lesion=lesion_receipt)


def summarize_confirmation(rows):
    outcomes = {
        name: np.concatenate([r["outcomes"][name] for r in rows]) for name in rows[0]["outcomes"]
    }
    targets = np.concatenate([np.full(r["n"], r["target"]) for r in rows])
    sizes = np.concatenate([np.full(r["n"], i) for i, r in enumerate(rows)])
    boot = draws(sizes)
    sign = 2 * targets - 1

    def gain(left, right):
        return sign * (outcomes[left][:, 0] - outcomes[right][:, 0])

    added = gain("extension", "original")
    loss = gain("native", "native_lesion")
    bounds = dict(
        transfer=added,
        receiver_block=gain("extension", "receiver_block") - 0.20 * added,
        native_lesion=loss,
        native_restore=gain("restore", "native_lesion") - 0.20 * loss,
        native_restore_control=gain("restore", "restore_norm"),
    )
    for name in CONTROL_NAMES:
        bounds[f"write_vs_{name}"] = gain("extension", "control_" + name)
        bounds[f"lesion_vs_{name}"] = gain("lesion_" + name, "native_lesion")
    intervals = {k: summary(v, boot) for k, v in bounds.items()}
    accuracy = {
        name: summary((values[:, 1] == targets).astype(float), boot)
        for name, values in outcomes.items()
    }
    contexts = [
        dict(carry=r["carry"], states=r["states"], target=r["target"], n=r["n"], exact=r["exact"])
        for r in rows
    ]
    passes = all(r["exact"]["extension"] / r["n"] >= 0.95 for r in rows) and all(
        v["ci95"][0] > 0 for v in intervals.values()
    )
    return dict(passes=passes, checks=intervals, accuracy=accuracy, contexts=contexts)


def verify_edges(arm, gates, nodes):
    output = []
    for matrix in MATRICES:
        feature = next((n for n in nodes if tuple(n[:2]) == matrix), None)
        if feature is None:
            continue
        target = [1, "o_proj", 117, 12]
        edge = sequence_edge(
            arm.tap,
            arm.comps,
            gates,
            matrix,
            tuple(target[:2]),
            feature[2],
            target[2],
            arm.tokens["J1"],
            12,
            source_positions=[TOKEN],
        )
        output.append(
            dict(
                source=feature,
                target=target,
                finite=edge["finite_effect"],
                equation27=edge["first_order_context"],
            )
        )
    return output


def record_set(case, outcomes):
    target = carry(case["carry"], case["states"])
    return dict(
        carry=case["carry"],
        states=case["states"],
        target=target,
        n=len(case["input_ids"]),
        outcomes=outcomes,
        exact={name: int((obs[:, 1] == target).sum()) for name, obs in outcomes.items()},
    )


def full_evaluation(data, world, enc, state, comps, assoc, paths, plans, extension, seen, out):
    out.mkdir(exist_ok=False)
    extended = {
        **plans,
        "5": {
            **plans["5"],
            "keys": plans["5"]["keys"] + [n for n in extension if n[1] == "k_proj"],
            "generate": plans["5"]["generate"] + [n for n in extension if n[1] == "v_proj"],
        },
    }
    cases, outputs, interactions = [], [], []
    for index, (bit, transit) in enumerate(configurations()):
        case = sample(data, bit, transit, 16, "confirmation", 28523315 + index, seen)
        seen.update(excluded_input_ids([case]))
        arm = build_arm(data, world, enc, state, comps, 4, case)
        matched = {"cells": {**case["cells"], "ER": case["cells"]["J1"]}}
        native = build_arm(data, world, enc, state, comps, 4, matched)
        values, details, receipts = measure(
            arm, native, paths, extended, case, assoc, detailed=True
        )
        values["original"] = forward(
            probe(arm), flatten(routes(arm, paths, plans, transit)), ordered=True
        )[0]
        cases.append(case)
        outputs.append(values)
        interactions.append((bit, details))
        write(
            out / f"cell_{index:03d}.json", dict(outputs=values, effects=details, controls=receipts)
        )
        if index % 9 == 0 or index == 161:
            print("full state confirmation", index + 1, "/ 162", flush=True)
    stats = bootstrap_outputs(cases, outputs)
    stats["precedence_pairs"] = summarize_precedence(interactions)
    stats["supported"] = all(
        v["exact"]["component_joint"] / v["n"] >= 0.95 for v in stats["exact_contexts"]
    ) and all(v["ci95"][0] > 0 for v in stats["checks"].values())
    write(out / "inputs.json", cases)
    write(out / "result.json", stats)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    a = parser.parse_args()
    torch.set_num_threads(2)
    world, enc, state, comps, _, associations, _, manifest = load_setup(a)
    import data

    seen, hashes, path, plans, targets = past()
    if a.smoke:
        targets = [(1, (10, 9, 8, 10)), (0, (9, 10, 9, 8))]
    a.out.mkdir(parents=True, exist_ok=False)
    cases, records, discovery_audit = [], [], []
    count = 4 if a.smoke else 32
    for i, (bit, pattern) in enumerate(targets):
        case = sample(
            data, bit, pattern, count, "discovery", (733161 if a.smoke else 41121279) + i, seen
        )
        cases.append(case)
        seen.update(excluded_input_ids([case]))
        arm = build_arm(data, world, enc, state, comps, 4, case)
        g1 = frozen_gates(world, enc, state["S0"], arm.tokens["J1"])
        original = flatten(routes(arm, path, plans, pattern))
        captured, baseline, paired, isolated = collect(case, arm, g1, original)
        records.append(captured)
        outcomes = {"original": baseline} | interventions(arm, original, paired, isolated, captured)
        discovery_audit.append(record_set(case, outcomes))
    proposals = {}
    for matrix in MATRICES:
        tag = "keys" if matrix[1] == "k_proj" else "generate"
        blocked = [n[2] for n in plans["5"][tag] if tuple(n[:2]) == matrix]
        # Technical smoke exercises hooks on a fixed arbitrary operator with no ranking.
        if a.smoke:
            operations = [dict(id=next(n for n in range(1024) if n not in blocked))]
        else:
            operations = select_rank_one(
                torch.cat([r[matrix]["gap"] for r in records]),
                torch.cat([r[matrix]["delta"] for r in records]),
                records[0][matrix]["unit_u"],
                blocked,
                BUDGET,
            )
        proposals[matrix[1]] = operations
    nodes = [[*matrix, entry["id"], TOKEN] for matrix in MATRICES for entry in proposals[matrix[1]]]
    plan = a.out / "plan.json"
    write(
        plan,
        dict(
            base=sha256(PAST / "global/plan.json.gz"),
            protocol=sha256(STUDY / "PROTOCOL.md"),
            targets=targets,
            selected=nodes,
            ranking=proposals,
            budget_per_matrix=BUDGET,
        ),
    )
    plan.chmod(0o444)
    diagnostic_discovery = summarize_gaps(records)
    write(a.out / "discovery.json", dict(records=discovery_audit, discrepancy=diagnostic_discovery))
    # Do not draw confirmation inputs until the plan is written and sealed.
    print("sealed", nodes, "discovery targets", len(targets), flush=True)

    rows, held = [], []
    for i, (bit, pattern) in enumerate(targets):
        case = sample(
            data, bit, pattern, count, "confirmation", (662339 if a.smoke else 2097151) + i, seen
        )
        cases.append(case)
        seen.update(excluded_input_ids([case]))
        arm = build_arm(data, world, enc, state, comps, 4, case)
        actual_case = {"cells": {**case["cells"], "ER": case["cells"]["J1"]}}
        native = build_arm(data, world, enc, state, comps, 4, actual_case)
        original = flatten(routes(arm, path, plans, pattern))
        captured, _, paired, isolated = collect(case, arm, native.gates["ER"], original)
        outcomes, residuals, controls = control_trial(
            arm, native, original, nodes, path, captured, associations["carry_propagation"]
        )
        outcomes.update(interventions(arm, original, paired, isolated, captured))
        row = record_set(case, outcomes)
        key = f"cell_{i:02d}.json"
        # Preserve physical residual vectors and all component/control predictions.
        write(
            a.out / key,
            dict(
                **row,
                physical={
                    matrix[1]: dict(
                        gap=captured[matrix]["gap"],
                        terms=captured[matrix]["terms"],
                        residuals=residuals[matrix],
                        span_residual_norm=captured[matrix]["span_residual_norm"],
                        donor_on_recipient_off=captured[matrix]["donor_on_off"].sum(1),
                    )
                    for matrix in MATRICES
                },
                controls=controls,
                edges=verify_edges(arm, native.gates["ER"], nodes)
                if i in (0, len(targets) - 1)
                else [],
            ),
        )
        rows.append(row)
        held.append(captured)
        print(
            "confirm",
            bit,
            pattern,
            row["exact"]["original"],
            row["exact"]["extension"],
            row["exact"]["native_joint_on_circuit"],
            flush=True,
        )
    result = summarize_confirmation(rows)
    result["discovery_gap"] = diagnostic_discovery
    result["confirmation_gap"] = summarize_gaps(held)
    for matrix in MATRICES:
        baseline = torch.cat([r[matrix]["gap"] for r in held])
        u = held[0][matrix]["unit_u"]
        delta = torch.cat([r[matrix]["delta"] for r in held])
        ids = [n[2] for n in nodes if tuple(n[:2]) == matrix]
        result["confirmation_gap"][matrix[1]]["extension_relative_sse_reduction"] = float(
            1 - (baseline - delta[:, ids] @ u[ids]).square().sum() / baseline.square().sum()
        )
    inputs = a.out / "inputs.json"
    write(inputs, cases)
    manifest.update(
        smoke=a.smoke,
        plan_sha256=sha256(plan),
        inputs_sha256=sha256(inputs),
        prior_archive_sha256=hashes,
    )
    print("qualification", result["passes"], flush=True)
    if result["passes"] and not a.smoke:
        result["complete_state_passes"] = full_evaluation(
            data,
            world,
            enc,
            state,
            comps,
            associations["carry_propagation"],
            path,
            plans,
            nodes,
            seen,
            a.out / "all_states",
        )["supported"]
    write(a.out / "result.json", dict(manifest=manifest, selected=nodes, **result))


if __name__ == "__main__":
    main()
