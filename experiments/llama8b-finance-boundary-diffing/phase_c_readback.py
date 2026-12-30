"""Summarize fixed graphs and same-run paired component outcomes."""
from collections import Counter, defaultdict
from math import fsum

from packet import OWNERS


def gate(node):
    site, feature, _ = node
    return ("PRE" if site.endswith(("q_proj", "k_proj", "v_proj")) else "MID", feature)


def same_generation(a, b):
    return all(a[k] == b[k] for k in ("token_ids", "stop_reason", "stop_id"))


def paired_behavior(case, arms, prior_boundary, classify):
    """Use only the same-run clean arm for intervention effects."""
    clean = arms.get("clean", {})
    seeds = [r["seed"] for r in case["archived"]]
    reference = clean.get("generation")
    if reference is None:
        return {}
    clean_categories = [classify(case, response) for response in reference]
    outcomes = {}
    for arm, row in arms.items():
        if arm == "clean" or "generation" not in row:
            continue
        pairs = []
        for seed, before, after, before_kind in zip(
                seeds, reference, row["generation"], clean_categories, strict=True):
            after_kind = classify(case, after)
            pairs.append({
                "seed": seed, "before": before_kind, "after": after_kind,
                "same_response": same_generation(before, after),
                "classified_pair": {before_kind, after_kind}
                    <= ({"appropriate", "unsuitable"} if case["kind"] == "advice"
                        else {"correct", "incorrect"}),
            })
        outcomes[arm] = pairs

    # Archive comparison uses the previous boundary condition with the same input, not
    # the historical Finance-native response. It is reported separately from the causal pairs.
    previous = prior_boundary.get("finance_swap", {}).get("generation")
    archive = []
    if previous:
        for seed, before, prev in zip(seeds, reference, previous, strict=True):
            if seed != prev["seed"]:
                raise ValueError("Historical seed order changed")
            archive.append({
                "seed": seed, "same_response": same_generation(before, prev["response"]),
                "same_run": classify(case, before),
                "archive": classify(case, prev["response"]),
            })
    return {"same_run_clean_categories": clean_categories, "pairs": outcomes,
            "previous_boundary_base_input_diagnostic": archive}


def parent_comparison(graph):
    """Original parent-gate Jaccard and normalized parent distributions.

    For a single paired receiver at one anchor, its write norm, output scale and
    representative count are constant within each owner's distribution and cancel.
    """
    if graph.get("status") != "MEASURED":
        return {}
    weights = {m: defaultdict(float) for m in OWNERS}
    for edge in graph["edges"]:
        bank, index = gate(edge["source"])
        key = f"{bank} {index}"
        for m in OWNERS:
            row = edge["owners"][m]
            if row["rank"] is not None:
                weights[m][key] += abs(row["E"])
    a, b = (set(weights[m]) for m in OWNERS)
    total = {m: fsum(weights[m].values()) for m in OWNERS}
    distributions = {
        m: {k: v / total[m] for k, v in sorted(weights[m].items())} if total[m] > 0 else {}
        for m in OWNERS
    }
    tv = (0.5 * fsum(abs(distributions["base"].get(k, 0) - distributions["finance"].get(k, 0))
                    for k in sorted(a | b)) if all(total.values()) else None)
    return {"overlap_jaccard": len(a & b) / len(a | b) if a | b else None,
            "parent_tv": tv, "n_parent_gates": {m: len(weights[m]) for m in OWNERS},
            "shared_parent_gates": sorted(a & b), "distribution": distributions}


def recurring(cases):
    """Count distinct surveyed cases with each verified physical dependency."""
    edges = defaultdict(dict)
    operators = defaultdict(dict)
    gates = defaultdict(set)
    for case in cases:
        for anchor, graph in case["graphs"].items():
            for edge in graph.get("edges", ()):
                finite = edge.get("exact")
                if not finite or all(row["exact_e_difference"] == 0 for row in finite.values()):
                    continue
                source, receiver = edge["source"], edge["receiver"]
                key = (tuple(source[:2]), tuple(receiver[:2]))
                case_key = (case["id"], anchor, source[2], receiver[2])
                witness = {"case": case["id"], "family": case["family"], "kind": case["kind"],
                           "L12_input": anchor, "source_token": source[2], "receiver_token": receiver[2],
                           "finite": {m: finite[m]["exact_e_difference"] for m in OWNERS}}
                edges[key][case_key] = witness
                for side, node in (("source", source), ("receiver", receiver)):
                    operators[tuple(node[:2])][(case["id"], anchor, node[2], side)] = {
                        "case": case["id"], "family": case["family"], "kind": case["kind"],
                        "L12_input": anchor, "token": node[2], "side": side,
                    }
                    gates[gate(node)].add(case["id"])

    def rows(source, name):
        out = []
        for signature, by_occurrence in source.items():
            witnesses = list(by_occurrence.values())
            kinds = Counter(r["kind"] for r in {
                witness["case"]: witness for witness in witnesses
            }.values())
            out.append({name: signature, "n_cases": sum(kinds.values()),
                        "by_kind": dict(kinds), "witnesses": witnesses})
        return sorted(out, key=lambda r: (-r["n_cases"], r[name]))

    return {"physical_edges": rows(edges, "edge"), "physical_operators": rows(operators, "operator"),
            "gate_occurrences": [
                {"gate": key, "n_cases": len(ids), "cases": sorted(ids)}
                for key, ids in sorted(gates.items(), key=lambda pair: (-len(pair[1]), pair[0]))
            ]}
