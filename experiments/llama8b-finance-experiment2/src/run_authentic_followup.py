"""Run exact prompt and decision-prefix traces for the archived advice cases."""

import argparse
from collections import defaultdict
import os
from pathlib import Path
import time
from types import SimpleNamespace

from authentic_followup_packet import JOB, MEASURED_SHA, ORDER, OWNERS, PROTOCOL, SOURCE
from freeze_tasks import digest, read
from run_authentic_advice import generated


def authorize(packet_path, measured_path, source_manifest, approval_path):
    p, a = read(packet_path), read(approval_path)
    expected = {"protocol": PROTOCOL, "packet_sha256": digest(packet_path),
                "historical_receipt_sha256": MEASURED_SHA, "source_manifest_sha256": digest(source_manifest),
                "decision": "APPROVED", "gpu_type": "B200", "gpus": 1,
                "cpus": 12, "memory_gib": 96, "walltime_minutes": 30}
    if (p["status"] != "FROZEN_EXPLORATORY_UNMEASURED" or p["source_job"] != JOB
            or p["source_commit"] != SOURCE or tuple(t["id"] for t in p["tasks"]) != ORDER
            or p["protocol"] != PROTOCOL or p["historical_receipt_sha256"] != MEASURED_SHA
            or digest(measured_path) != MEASURED_SHA or not a.get("authorized_by")
            or any(a.get(k) != v for k, v in expected.items())):
        raise ValueError("A separate bounded authorization for this exact follow-up is required")
    return p


def role_position(case, other, node):
    """Transfer an occurrence by a frozen cue role, never by absolute token index."""
    _, _, t = node
    hits = [s for s in case["spans"] if t in s["positions"]]
    if len(hits) != 1:
        return None
    origin = hits[0]
    matches = [s for s in other["spans"] if s["concept"] == origin["concept"]]
    if len(matches) != 1 or len(matches[0]["positions"]) != len(origin["positions"]):
        return None
    return matches[0]["positions"][origin["positions"].index(t)]


def candidates(graph, case):
    """Rank by the already recorded Finance replacement margin, safe minus risky."""
    roots = {tuple(n) for n in graph["roots"]["finance"]}
    available = [row for row in graph["causal"] if tuple(row["root"]) in roots and row["matched_controls"]]
    def effect(row):
        return row["output"]["finance"]["prompt_actions"]["replacement"]["mean_margin_clean_minus_ablated"]
    available.sort(key=lambda row: (effect(row), tuple(row["root"])))
    if available:
        row = available[0]
        control = row["matched_controls"][0]["root"]
        transferable = (effect(row) < 0 and case["heldout"]
                        and role_position(case, case["heldout"], row["root"]) is not None)
        return row["root"], control, effect(row), bool(transferable)
    return None


def check_time(end):
    if time.monotonic() >= end:
        raise TimeoutError("Work budget reached. Completed evidence is retained.")


def gates_for(exp, case):
    from component_circuit import user_content_positions
    ids = case["prefix_ids"]
    return exp.context(ids, user_content_positions(exp.tokens, ids))


def probes(exp, case, graph, end):
    from discovery_core import probe_scores

    nominated = defaultdict(set)
    for row in graph["causal"]:
        name, feature, _ = row["root"]
        nominated[name].add(feature)
    results = []
    if not nominated:
        return results
    sites = sorted(nominated)
    original_context = gates_for(exp, case)
    for alt in case["variants"]:
        check_time(end)
        role, key = alt["role"], alt["id"]
        packets, observations, selected = [], {}, {}
        for name, spec, context, condition in (
            (case["id"], case, original_context, "P"),
            (key, alt, gates_for(exp, alt), "N"),
        ):
            gates, values = context
            positions = next(s["positions"] for s in spec["spans"] if s["concept"] == role)
            packets.append({"id": name, "concept": key, "condition": condition, "anchors": {role: positions}})
            observations[name] = {m: {site: {t: {} for t in positions} for site in sites} for m in OWNERS}
            for owner in OWNERS:
                for site in sites:
                    ids = nominated[site]
                    selected[owner, site, key, role] = ids
                    for t in positions:
                        for i in ids:
                            if gates[exp.sites[site]["bank"]][t, i]:
                                e = exp.state(owner, (site, i, t), gates, values)["e"]
                                observations[name][owner][site][t][i] = (e, None)
        results.extend(probe_scores(packets, observations, sites, selected))
    return results


def fixed_arms(exp, case, gates, node, control):
    from focused_replay import evaluate, output_effect
    from wide_component_graph import source_patch

    owner = "finance"
    model = exp.models[owner]
    n = len(case["prefix_ids"])
    patches = {"ablated": source_patch(node, gates, exp.sites, exp.factors, owner, n, exp.device),
               "restored": source_patch(node, gates, exp.sites, exp.factors, owner, n, exp.device, swap=True),
               "matched_control": source_patch(control, gates, exp.sites, exp.factors, owner, n, exp.device)}
    result = {}
    for f in case["fixed"]:
        clean = evaluate(model, f["pair"], exp.device)
        result[f["name"]] = {arm: output_effect(clean, evaluate(model, f["pair"], exp.device, (patch,)))
                             for arm, patch in patches.items()}
    return result


def generations(exp, packet, case, gates, node, control, archived, end, on_seed):
    """Share seeds across interventions. Reuse rather than regenerate discovery clean text."""
    inp = {"id": case["id"], "base": case}
    for index, seed in enumerate(packet["seeds"]):
        check_time(end)
        pairs = {m: archived["native"][m][index]["response"] if archived
                 else generated(exp, packet, inp, m, seed) for m in OWNERS}
        arms = {}
        for arm, target, swap in (("ablated", node, False), ("restored", node, True),
                                  ("matched_control", control, False)):
            check_time(end)
            arms[arm] = generated(exp, packet, inp, "finance", seed, node=target, swap=swap, g=gates)
        on_seed({"seed": seed, "clean": pairs, "finance": arms})


def run(packet_path, measured_path, source_manifest, approval_path, out):
    packet = authorize(packet_path, measured_path, source_manifest, approval_path)
    job = os.environ.get("SLURM_JOB_ID")
    if not job:
        raise ValueError("A separately authorized Slurm allocation is required")
    import torch

    if torch.cuda.device_count() != 1 or "B200" not in torch.cuda.get_device_name(0):
        raise ValueError("Expected a single B200")
    from aspd.multimodel.llama_four.settings import atomic_json
    from audit_task import RUN, SNAPSHOT
    from gpu_task import Experiment
    from operator_scan import counts
    from phase1 import native_parity
    from semantic_eval import unchanged
    from trace_experiment1 import trace

    if packet["snapshot"] != SNAPSHOT:
        raise ValueError("Wrong frozen checkpoint")
    deadline = time.monotonic() + 25 * 60
    native = read(measured_path)["rows"]
    out.mkdir(mode=0o700)
    for folder in ("graphs", "repair"):
        (out/folder).mkdir()
    exp = Experiment(SimpleNamespace())
    parity = native_parity(exp)
    if parity["status"] != "PASS" or unchanged(exp.models, RUN) != packet["expected_native_hashes"]:
        raise ValueError("Native identities or parity failed")
    identity = {"job": job, "snapshot": SNAPSHOT, "packet_sha256": digest(packet_path),
                "source_manifest_sha256": digest(source_manifest), "historical_receipt_sha256": MEASURED_SHA}
    atomic_json(out/"start.json", {**identity, "parity": parity})
    firing = {bank: counts(read(RUN/"run/milestones/sparse-12208.json"), bank).tolist() for bank in ("pre", "mid")}
    prompt, stages = {}, []
    status = "TERMINAL_AUTHENTIC_FOLLOWUP"
    try:
        # Give each family a full prompt trace before extending response prefixes.
        for case in packet["tasks"]:
            check_time(deadline)
            view = case["view"]
            save = lambda result: atomic_json(out/"graphs"/f'{case["id"]}--{view["name"]}.json', result)
            graph = trace(exp, case, view, firing, deadline, save)
            save(graph)
            if graph["completion"] != "COMPLETE":
                raise TimeoutError("Saved partial prompt graph")
            prompt[case["id"]] = graph
            stages.append([case["id"], view["name"]])
        for case in packet["tasks"]:
            check_time(deadline)
            key, graph = case["id"], prompt[case["id"]]
            path = out/"repair"/f'{key}.json'
            row = {"id": key, "status": "IN_PROGRESS", "eq27": probes(exp, case, graph, deadline), "discovery": []}
            selected = candidates(graph, case)
            if selected:
                node, control, effect, transfer = selected
                row["nomination"] = {"node": node, "control": control, "finance_replacement_effect": effect}
                gates, _ = gates_for(exp, case)
                row["fixed"] = fixed_arms(exp, case, gates, node, control)
                def save_seed(arm, seed_result):
                    row[arm].append(seed_result)
                    atomic_json(path, row)

                generations(exp, packet, case, gates, node, control, native[key], deadline,
                            lambda r: save_seed("discovery", r))
                held = case["heldout"]
                if transfer and not case["control"]:
                    position = role_position(case, held, node)
                    moved, matched = (*node[:2], position), (*control[:2], position)
                    gates, _ = gates_for(exp, held)
                    bank = exp.sites[node[0]]["bank"]
                    row["heldout"] = {"node": moved, "control": matched,
                        "active": bool(gates[bank][position, node[1]]),
                        "control_active": bool(gates[bank][position, control[1]])}
                    if all(row["heldout"][k] for k in ("active", "control_active")):
                        row["heldout"]["fixed"] = fixed_arms(exp, held, gates, moved, matched)
                        row["confirmation"] = []
                        generations(exp, packet, held, gates, moved, matched, None, deadline,
                                    lambda r: save_seed("confirmation", r))
            row["status"] = "COMPLETE"
            atomic_json(path, row)
            stages.append([key, "repair"])
        for case in packet["tasks"]:
            for view in case["views"][1:]:
                check_time(deadline)
                save = lambda result: atomic_json(out/"graphs"/f'{case["id"]}--{view["name"]}.json', result)
                graph = trace(exp, case, view, firing, deadline, save)
                save(graph)
                if graph["completion"] != "COMPLETE":
                    raise TimeoutError("Saved partial decision-prefix graph")
                stages.append([case["id"], view["name"]])
    except TimeoutError:
        status = "BUDGET_STOP_PARTIAL"
    hashes = unchanged(exp.models, RUN)
    if hashes != packet["expected_native_hashes"]:
        raise ValueError("Native weights changed")
    atomic_json(out/"complete.json", {**identity, "status": status, "completed": stages, "native_hashes": hashes})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for x in ("packet", "measured", "source_manifest", "approval", "output"):
        parser.add_argument(x, type=Path)
    a = parser.parse_args()
    run(a.packet, a.measured, a.source_manifest, a.approval, a.output)


if __name__ == "__main__":
    main()
