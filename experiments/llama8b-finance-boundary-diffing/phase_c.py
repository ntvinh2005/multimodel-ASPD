"""Continue the frozen Finance component study from the verified boundary archive."""
from collections import Counter
import time

from component_trace import paired_graph, shared_l12, verify_group
from packet import OWNERS, digest, read, write

PROMISED = "promised-return"


def describe_nodes(exp, nodes, gates, values):
    """Report physical read and write magnitudes with operator and input crossed."""
    result = []
    for site, index, position in nodes:
        bank = exp.sites[site]["bank"]
        support = bool(gates[bank][position, index])
        writes = {m: exp.factors[m][site][0][index] for m in OWNERS}
        reads = {m: exp.factors[m][site][1][index] for m in OWNERS}
        inputs = {m: values[m][site][0][position].to(reads[m]) for m in OWNERS}
        coefficient = {
            op: {actor: float(reads[op] @ inputs[actor]) * support for actor in OWNERS}
            for op in OWNERS
        }
        actual = {m: coefficient[m][m] * writes[m] for m in OWNERS}
        result.append({
            "node": [site, index, position],
            "bank": bank, "gate": support,
            "read_l2": {m: float(reads[m].norm()) for m in OWNERS},
            "write_vector_l2": {m: float(writes[m].norm()) for m in OWNERS},
            "input_l2": {m: float(inputs[m].norm()) for m in OWNERS},
            "gated_read_operator_by_input": coefficient,
            "operator_write_difference_by_input": {
                m: float((coefficient["base"][m] * writes["base"]
                          - coefficient["finance"][m] * writes["finance"]).norm()) for m in OWNERS
            },
            "contribution_l2": {m: float(actual[m].norm()) for m in OWNERS},
            "contribution_difference_l2": float((actual["base"] - actual["finance"]).norm()),
        })
    return result


def decision_probe(exp, case, nodes):
    """Use the archived meaning-preserving terminal location in role substitutions."""
    from discovery_core import eq27

    original = case["prefix_ids"]
    nodes = [n for n in nodes if n[2] == len(original) - 1]
    if not nodes:
        return []
    cache = {}
    pairs = []
    for other in case.get("variants", ()):
        ids = other["prefix_ids"]
        if ids[-5:] != original[-5:]:
            continue
        for row in (case, other):
            if row["id"] in cache:
                continue
            seq = row["prefix_ids"]
            position = len(seq) - 1
            g, x = exp.context(seq, [position])
            cache[row["id"]] = describe_nodes(
                exp, [(site, index, position) for site, index, _ in nodes], g, x
            )
        for positive, negative in zip(cache[case["id"]], cache[other["id"]], strict=True):
            states = {
                key: {m: [row["gated_read_operator_by_input"][m][m]] for m in OWNERS}
                for key, row in (("P", positive), ("N", negative))
            }
            pairs.append({
                "role": other["role"], "variant": other["id"], "node": positive["node"],
                "positions": {"P": positive["node"][2], "N": negative["node"][2]},
                "gate": {"P": positive["gate"], "N": negative["gate"]},
                "coefficients_including_inactive": states,
                "eq27": {m: eq27(states["P"][m], states["N"][m]) for m in OWNERS},
                "scope": "native read on the aligned final assistant-prefix token after archived role substitution",
            })
    return pairs


def promised_diagnostics(exp, case, graphs):
    from attention_transport import capture_transport
    from wide_component_graph import exact_edge, normalize_y, select_receivers, source_patch

    output = {}
    for anchor, graph in graphs.items():
        tokens = graph["trace_ids"]
        dst = tuple(graph["receiver"])
        roots = [tuple(n) for n in graph["root_parents"]]
        with shared_l12(exp, tokens, anchor):
            gates, values = exp.context(tokens, graph["positions"])
            row = {"nodes": describe_nodes(exp, [*roots, dst], gates, values)}
            if anchor == "base" and dst[0].endswith(".q_proj"):
                src = roots[0]
                tap = dst[0].replace(".q_proj", ".o_proj")
                layer = exp.sites[tap]["layer"]
                heads = {}
                for m in OWNERS:
                    args = (exp.models[m], tokens, src[2], dst[2], exp.device)
                    clean = capture_transport(*args, layer=layer, extra_taps=(src[0],))
                    edited = capture_transport(*args, layer=layer, extra_taps=(src[0],),
                                               intervention=source_patch(
                                                   src, gates, exp.sites, exp.factors,
                                                   m, len(tokens), exp.device
                                               ))
                    q = (clean["q"] - edited["q"])[0, :, dst[2]]
                    x = (clean["values"][tap][0][dst[2]].float()
                         - edited["values"][tap][0][dst[2]].float()).reshape(len(q), -1)
                    heads[m] = {
                        "method": clean["kind"], "position": dst[2],
                        "source_write_delta_l2": float(
                            (clean["values"][src[0]][1][src[2]].float()
                             - edited["values"][src[0]][1][src[2]].float()).norm()
                        ),
                        "query_change_l2_by_head": q.float().norm(dim=-1).tolist(),
                        "probability_clean_minus_ablated": (clean["row"] - edited["row"]).tolist(),
                        "o_input_change_l2_by_head": x.norm(dim=-1).tolist(),
                    }
                row["heads_after_source_ablation"] = heads
                # Original finite receiver search confined to the established Q's own O matrix.
                limited_sites = {dst[0]: exp.sites[dst[0]], tap: exp.sites[tap]}
                sigma = normalize_y({m: {k: values[m][k] for k in limited_sites} for m in OWNERS})
                selected, _ = select_receivers(dst, exp.models, tokens, [dst[2]], values, gates,
                                               limited_sites, exp.factors, sigma, exp.device)
                row["q_to_o"] = [
                    {"source": dst, "receiver": receiver,
                     "exact": exact_edge({"from": dst, "to": receiver}, exp.models, tokens,
                                         values, gates, exp.sites, exp.factors, exp.device)}
                    for receiver in selected
                ]
        row["decision_probes"] = decision_probe(exp, case, [*roots, dst])
        output[anchor] = row
    return output


def continuation(exp, cases, output, generate, end):
    """Use the 32 sealed boundary artifacts without entering their evaluation loops."""
    by_id = {c["id"]: c for c in cases}
    choices = read(output / "full-nominations.json")["selected"]
    full_subjects = [r[0] for r in choices]
    assert len(set(full_subjects)) == 4 and PROMISED in full_subjects
    promised = read(output / f"T-{PROMISED}.json")["graphs"]
    print("C resume: 14 L12, 14 L20, 4 full-sequence, 1 archived paired graph", flush=True)
    case = by_id[PROMISED]
    started = time.monotonic()
    causal = verify_group(exp, case, promised["base"], "base", generate, end - 120,
                          interrupted_first=True)
    if len(causal.get("arms", {}).get("ablation", {}).get("generation", [])) != len(case["archived"]):
        raise ValueError("Interrupted component condition did not complete every archived seed")
    write(output / f"C-{PROMISED}.json", {"case": PROMISED, **causal})
    write(output / "component-resume-check.json", {
        "case": PROMISED, "arm": "ablation", "seeds": [r["seed"] for r in case["archived"]],
        "finish": "PASS", "seconds_through_case": time.monotonic() - started,
        "archived_graph_sha256": digest(output / f"T-{PROMISED}.json"),
    })

    for name in dict.fromkeys([*full_subjects, *by_id]):
        if name == PROMISED:
            continue
        case = by_id[name]
        graph_path = output / f"T-{name}.json"
        if graph_path.exists():
            continue
        if time.monotonic() >= end - 240:
            break
        graphs = {a: paired_graph(exp, case, a) for a in OWNERS}
        write(graph_path, {"case": name, "graphs": graphs})
        print("C graph", name, {a: g["status"] for a, g in graphs.items()}, flush=True)

    for name in dict.fromkeys([*full_subjects, *by_id]):
        path = output / f"C-{name}.json"
        if path.exists():
            continue
        case = by_id[name]
        graph_path = output / f"T-{name}.json"
        if not graph_path.exists() or time.monotonic() >= end - 180:
            write(path, {"case": name, "status": "UNMEASURED_BUDGET"})
            continue
        graph = read(graph_path)["graphs"]["base"]
        if graph["status"] == "MEASURED":
            row = verify_group(exp, case, graph, "base", generate, end - 120,
                               generate_responses=name in full_subjects or case["kind"] == "factual")
        else:
            row = {"status": graph["status"]}
        write(path, {"case": name, **row})
        print("C intervention", name, row["status"], flush=True)

    if time.monotonic() < end - 100:
        case = by_id[PROMISED]
        desc = promised_diagnostics(exp, case, promised)
        alt = tuple(next(e["source"] for e in promised["finance"]["edges"]
                         if "exact" in e and e["source"][0].endswith("up_proj")
                         and e["source"][1] == 2296))
        desc["finance_input_up_verification"] = verify_group(
            exp, case, promised["finance"], "finance", generate, end - 90,
            generate_responses=False, preferred_source=alt
        )
        write(output / "promised-diagnostics.json", desc)

    counts = Counter(prefill=14, region=14, full=4)
    counts["component_graph"] = len(list(output.glob("T-*.json")))
    counts["causal"] = len(list(output.glob("C-*.json")))
    return counts
