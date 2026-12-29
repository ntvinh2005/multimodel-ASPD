"""Use the archived factorial and split tests to validate each frozen role."""

from __future__ import annotations

from experiments.toy_completion_v1.core import sequence_edge
from experiments.toy_m4_circuit_v1.common import probe
from experiments.toy_mechanism_v1.edits import (
    bank_group,
    combo,
    contrast,
    controls_for,
    edits,
    factorial,
    operator_receipt,
    source_tests,
    view,
)
from experiments.toy_mechanism_v1.stats import draws, statistics, summary
from experiments.toy_shared_v1.edits import clean_coeff, run_edit, unit_random
from experiments.toy_shared_v1.run import bank
from experiments.toy_split_carry_v1.local import confirm

SHARED_RECEIVERS = {139, 693, 702}
OFF = (8, 10)


def final_digits(cube, path, nodes):
    outcome = {}
    for off in OFF:
        by_bit = {}
        for bit in (0, 1):
            arm = probe(view(cube, f"c{bit}s9"))
            a = edits(arm, bank_group(arm, path["A"]), f"c{1 - bit}s9")
            b = edits(arm, bank_group(arm, nodes), f"c{bit}s{off}")
            target = (bit, 1 - bit, int(off == 10), int(off == 10))
            by_bit[bit] = {
                label: {"correct": int((s[:, 1] == y).sum()), "n": len(s), "predictions": s[:, 1]}
                for label, (s, _), y in zip(
                    ("clean", "source", "transit", "joint"), combo(arm, a, b), target, strict=True
                )
            }
        outcome[off] = by_bit
    return outcome


def restoration(cube, path, combination, association, bootstrap):
    """Necessity and downstream restoration of the native conditional contrast."""
    state = {}
    nodes = path["A"] + combination
    deny = [tuple(n[:3]) for n in nodes + path["receiver"]]
    for bit in (0, 1):
        for total in (8, 9, 10):
            label = f"c{bit}s{total}"
            arm = view(cube, label)
            shapes = bank_group(arm, nodes)
            lesion = tuple(bank(s) for s in shapes)
            receiver = bank_group(arm, path["receiver"])[0]
            payload = clean_coeff(arm, receiver)
            controls, receipt = controls_for(arm, lesion, association, deny)
            state[label] = dict(
                native=run_edit(arm)[0],
                lesioned=run_edit(arm, lesion=lesion)[0],
                restored=run_edit(arm, lesion=lesion, clamp=(bank(receiver, payload),))[0],
                restore_norm=run_edit(
                    arm,
                    lesion=lesion,
                    clamp=(bank(receiver, payload, unit_random(receiver, 770319)),),
                )[0],
                control=receipt,
            )
            state[label].update(
                {
                    k: run_edit(arm, lesion=c)[0]
                    for k, c in zip(("irrelevant", "learned", "norm"), controls, strict=True)
                }
            )
    reports = {}
    for off in OFF:
        labels = ("c0s9", "c1s9", f"c0s{off}", f"c1s{off}")
        effects = {
            key: contrast([state[label][key] for label in labels], 1)
            for key in state[labels[0]]
            if key != "control"
        }
        loss = effects["native"] - effects["lesioned"]
        recovery = effects["restored"] - effects["lesioned"]
        checks = dict(
            necessity=loss - 0.10 * effects["native"],
            restored=recovery - 0.20 * loss,
            restore_control=effects["restored"] - effects["restore_norm"],
            **{k: effects[k] - effects["lesioned"] for k in ("irrelevant", "learned", "norm")},
        )
        bounds = {k: summary(x, bootstrap) for k, x in checks.items()}
        reports[off] = dict(
            supported=all(x["ci95"][0] > 0 for x in bounds.values()),
            checks=bounds,
            effects={
                k: summary(x, bootstrap)
                for k, x in (effects | dict(loss=loss, recovery=recovery)).items()
            },
        )
    return reports, state


def singletons(cube, path, nodes, factorial_raw, bootstrap):
    candidates = [n for n in path["receiver"] if n[2] in SHARED_RECEIVERS]
    output = []
    for node in candidates:
        cases = {}
        for off in OFF:
            by_bit = {}
            for bit in (0, 1):
                arm = view(cube, f"c{bit}s9")
                a = edits(arm, bank_group(arm, path["A"]), f"c{1 - bit}s9")
                b = edits(arm, bank_group(arm, nodes), f"c{bit}s{off}")
                shape = bank_group(arm, [node])[0]
                baseline = factorial_raw[off][bit]["intersection"]
                coefficient = clean_coeff(arm, shape)
                raw = combo(arm, a, b, capture=shape)
                clamped = combo(arm, a, b, clamp=(bank(shape, coefficient),))
                orientation = 1 - 2 * bit
                blocked = baseline - contrast([v for v, _ in clamped], orientation)
                replay = [run_edit(arm, clamp=(bank(shape, x),))[0] for _, x in raw]
                norm = unit_random(shape, 17422)
                corrected = [run_edit(arm, clamp=(bank(shape, x, norm),))[0] for _, x in raw]
                replayed = contrast(replay, orientation)
                checks = dict(
                    block=blocked - 0.20 * baseline,
                    replay=replayed,
                    random=replayed - contrast(corrected, orientation),
                )
                bounds = {k: summary(v, bootstrap) for k, v in checks.items()}
                by_bit[bit] = dict(
                    supported=all(v["ci95"][0] > 0 for v in bounds.values()),
                    checks=bounds,
                    block=summary(blocked, bootstrap),
                    replay=summary(replayed, bootstrap),
                    coalition=summary(factorial_raw[off][bit]["receiver_block"], bootstrap),
                    raw=dict(block=blocked, replay=replayed, checks=checks),
                )
            cases[off] = by_bit
        output.append(
            dict(
                node=node,
                contexts=cases,
                supported=all(
                    row["supported"] for options in cases.values() for row in options.values()
                ),
            )
        )
    return output


def edges(cube, nominated, bootstrap):
    rows = []
    for item in nominated:
        a, b = item["source"], item["target"]
        arm = view(cube, item["state"])
        data = sequence_edge(
            arm.tap,
            arm.comps,
            arm.gates["ER"],
            tuple(a[:2]),
            tuple(b[:2]),
            a[2],
            b[2],
            arm.tokens["ER"],
            b[3],
            source_positions=[a[3]],
        )
        raw = data["finite_effect"].cpu().numpy()
        approx = data["first_order_context"].cpu().numpy()
        finite = summary(raw, bootstrap)
        rows.append(
            dict(
                **item,
                finite=finite,
                equation27=summary(approx, bootstrap),
                supported=bool(finite["ci95"][0] * finite["ci95"][1] > 0),
                raw=dict(finite=raw, equation27=approx),
            )
        )
    return rows


def measure(cube, path, plan, case, association, *, test_singletons):
    bootstrap = draws(case["source_changed_d"].numpy())
    combo_raw, receipts = {}, {}
    for off in OFF:
        combo_raw[off], receipts[off] = factorial(
            cube,
            path["A"],
            plan["combine"],
            path["receiver"],
            path["relay"],
            [],
            off,
            association,
            singles=False,
        )
    a = source_tests(cube, path["A"], path["receiver"])
    phenotype = statistics(a, combo_raw, case, {})
    split = confirm(
        cube,
        path,
        {"keys": plan["fixed_generate_keys"], "generate": plan["generate"]},
        case,
        association,
        propagate_group=plan["propagate"],
    )
    digits = final_digits(cube, path, plan["combine"])
    med, lesion_raw = restoration(cube, path, plan["combine"], association, bootstrap)
    details = (
        singletons(cube, path, plan["combine"], combo_raw, bootstrap) if test_singletons else []
    )
    exact = all(
        v["correct"] / v["n"] >= 0.95
        for arm in digits.values()
        for contexts in arm.values()
        for v in contexts.values()
    )
    g = split["generate"]
    rules = {
        "incoming_carry": all(row["carry_detection"] for row in phenotype.values()),
        "transit_class": all(row["transit_detection"] for row in phenotype.values()),
        "propagate": all(row["supported"] for row in split["propagate"].values()),
        "independent_generate": g["generation_role"],
        "generate_receiver": g["supported"],
        "conditional_combination": all(row["receiver_combination"] for row in phenotype.values()),
        "same_layer_attention": all(row["attention_localization"] for row in phenotype.values()),
        "receiver_mlp": all(row["relay_combination"] for row in phenotype.values()),
        "native_restoration": all(row["supported"] for row in med.values()),
        "exact_factorial": exact,
    }
    rules["connected_conditional"] = all(
        rules[k]
        for k in (
            "incoming_carry",
            "propagate",
            "conditional_combination",
            "receiver_mlp",
            "exact_factorial",
        )
    )
    rules["connected_split"] = all(
        rules[k]
        for k in (
            "connected_conditional",
            "generate_receiver",
            "native_restoration",
        )
    )
    groups = {
        "incoming_carry": path["A"],
        "propagate": plan["propagate"],
        "independent_generate": plan["generate"],
        "conditional_combination": plan["combine"],
        "receiver": path["receiver"],
        "receiver_mlp": path["relay"],
    }
    operators = {
        role: operator_receipt(
            cube,
            group,
            "c0s9",
            {
                "propagate": "c0s8",
                "independent_generate": "c0s10",
                "conditional_combination": "c0s8",
            }.get(role, "c1s9"),
        )
        for role, group in groups.items()
    }
    return dict(
        model=cube.tap.n,
        digit=case["digit"],
        n=len(case["input_ids"]),
        roles=rules,
        groups=groups,
        fixed_generate_keys=plan["fixed_generate_keys"],
        operator_receipts=operators,
        finite=edges(cube, plan["edges"], bootstrap),
        exact=digits,
        singletons=details,
        effects=dict(combination=phenotype, split=split, restoration=med),
        raw=dict(factorial=combo_raw, controls=receipts, carry=a, restoration=lesion_raw),
    )
