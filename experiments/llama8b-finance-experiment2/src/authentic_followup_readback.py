"""Validate follow-up receipts and compare measured prompt edges across tasks."""

from argparse import ArgumentParser
import math
from pathlib import Path

from authentic_advice_readback import check_response, compare, exact_index, sources
from authentic_followup_packet import MEASURED_SHA, OWNERS, write_new
from discovery_core import eq27
from freeze_tasks import digest, read
from verify_trace import order, verify_output


def audit_graph(graph, view):
    if any(graph[k] != view[k] for k in ("ids", "name", "scope", "labels")) or graph["top_k"] != 20:
        raise ValueError("Graph scope or per-owner parent budget differs")
    ranks, seen = {}, set()
    for edge in graph["edges"]:
        a, b = tuple(edge["from"]), tuple(edge["to"])
        if (a, b) in seen or not (0 <= a[2] <= b[2] < len(view["ids"]) and order(a) < order(b)):
            raise ValueError("Duplicate edge or noncausal token order")
        seen.add((a, b))
        if set(edge["owners"]) != set(OWNERS):
            raise ValueError("Missing owner on edge")
        for owner, row in edge["owners"].items():
            rank = row["rank"]
            if not math.isfinite(row["E"]):
                raise ValueError("Non-finite original ASPD Edge Score")
            if rank is None:
                continue
            key = owner, b, rank
            if not 1 <= rank <= 20 or (key in ranks and ranks[key] != a):
                raise ValueError("Conflicting independent owner rank")
            ranks[key] = a
    for c in graph["causal"]:
        verify_output(c["output"])
        for x in c["matched_controls"] + c["receiver_outputs"]:
            verify_output(x["output"])
        if "joint_ablation" in c:
            verify_output(c["joint_ablation"])


def readback(packet_path, archive_path, run):
    packet, archive = read(packet_path), read(archive_path)
    start, end = read(run/"start.json"), read(run/"complete.json")
    for k, v in (("packet_sha256", digest(packet_path)), ("snapshot", packet["snapshot"]),
                 ("historical_receipt_sha256", MEASURED_SHA), ("job", start["job"]),
                 ("source_manifest_sha256", start["source_manifest_sha256"])):
        if start.get(k) != v or end.get(k) != v:
            raise ValueError(f"Stale {k} in follow-up receipt")
    if (digest(archive_path) != MEASURED_SHA or start["parity"]["status"] != "PASS"
            or end["native_hashes"] != packet["expected_native_hashes"]
            or end["status"] not in ("TERMINAL_AUTHENTIC_FOLLOWUP", "BUDGET_STOP_PARTIAL")):
        raise ValueError("Incorrect archive, terminal status or native weights")
    graphs, prompts, repairs = {}, {}, {}
    completed = set(map(tuple, end["completed"]))
    expected = set()
    limit = packet["generation"]["max_ood_new_tokens"]
    for c in packet["tasks"]:
        case = c["id"]
        for view in c["views"]:
            name = view["name"]
            key = case, name
            expected.add(key)
            if key not in completed:
                continue
            graph = read(run/"graphs"/f"{case}--{name}.json")
            audit_graph(graph, view)
            if graph["completion"] != "COMPLETE":
                raise ValueError("A partial graph was listed as complete")
            if view["scope"] == "prompt":
                prompts[case] = graph
            graphs.setdefault(case, []).append({k: v for k, v in graph.items() if k != "states"})
        expected.add((case, "repair"))
        if (case, "repair") not in completed:
            continue
        r = read(run/"repair"/f"{case}.json")
        if r["id"] != case or r["status"] != "COMPLETE" or case not in prompts:
            raise ValueError("Intervention receipt has no measured parent graph")
        if r.get("nomination"):
            if tuple(r["nomination"]["node"]) not in {tuple(q["root"]) for q in prompts[case]["causal"]}:
                raise ValueError("Intervention differs from the measured root")
            if [row["seed"] for row in r["discovery"]] != packet["seeds"]:
                raise ValueError("Incomplete paired discovery seeds")
        for key, task in (("discovery", c), ("confirmation", c["heldout"])):
            initial = r.get(key, [])
            if initial and [row["seed"] for row in initial] != packet["seeds"]:
                raise ValueError("Paired generation seeds changed")
            for i, row in enumerate(initial):
                verify_case = {"id": task["id"], "base": task}
                if key == "discovery":
                    for m in OWNERS:
                        if row["clean"][m] != archive["rows"][case]["native"][m][i]["response"]:
                            raise ValueError("An archived baseline was changed")
                if set(row["clean"]) != set(OWNERS) or set(row["finance"]) != {
                    "ablated", "restored", "matched_control",
                }:
                    raise ValueError("A generation arm is missing")
                for resp in list(row["clean"].values()) + list(row["finance"].values()):
                    check_response(verify_case, resp, limit)
        for k in (r, r.get("heldout", {})):
            if k.get("fixed"):
                verify_output({"finance": k["fixed"]})
        for q in r["eq27"]:
            p, n = ([x[3] for x in q[k]] for k in ("P", "N"))
            if q["score"] != eq27(p, n) or any(not active and e != 0.
                    for k in ("P", "N") for _, _, active, e in q[k]):
                raise ValueError("Equation 27 or inactive occurrences do not reproduce")
        repairs[case] = r
    if not completed <= expected or (end["status"] == "TERMINAL_AUTHENTIC_FOLLOWUP" and completed != expected):
        raise ValueError("Receipt has invalid coverage")
    index = exact_index(("authentic_followup", name, g) for name, g in prompts.items())
    repeated = [{"nodes": [a, b], "occurrences": values} for (a, b), values in sorted(index.items())
                if len({x["case"] for x in values}) > 1]
    return {"status": end["status"], "job": end["job"], "packet_sha256": digest(packet_path),
            "terminal_sha256": digest(run/"complete.json"), "graphs": graphs, "repairs": repairs,
            "repeated_exact_edges": repeated, "historical_matches": compare(prompts, sources())}


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("packet", "archive", "run", "output"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    write_new(a.output, readback(a.packet, a.archive, a.run))
