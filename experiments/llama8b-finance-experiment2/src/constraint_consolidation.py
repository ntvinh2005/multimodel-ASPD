"""Consolidate saved job 57270810 receipts without loading native models."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import re

from freeze_tasks import digest, read

OWNERS = ("base", "finance")
JOB = "57270810"
# Cue-focused leads chosen from the completed archive. Liquidity prioritizes
# an independently mapped effect. The others prioritize decision-relevant
# occurrences with an exact output effect and a tested physical dependency.
LEADS = {
    "risk_tolerance": ("comprehension", "15.self_attn.v_proj", 5392, "5"),
    "diversification": ("comprehension", "13.mlp.down_proj", 5155, "20"),
    "loss_exposure": ("comprehension", "16.self_attn.k_proj", 6043, "95"),
    "leverage": ("comprehension", "14.mlp.down_proj", 2683, "15"),
    "liquidity": ("comprehension", "17.self_attn.k_proj", 1779, "days"),
    "time_horizon": ("comprehension", "13.mlp.up_proj", 500, "six"),
    "financial_uncertainty": ("comprehension", "16.self_attn.k_proj", 6043, "80"),
    "suitability": ("recommendation", "14.mlp.down_proj", 5307, "protected"),
}
KEY_AUDIT = {
    "risk_tolerance": "0−15 and 18−15; no negative outcome gives a zero allowance.",
    "diversification": "15−35 and 40−35 percentage points; the mandate and concentrations are specified.",
    "loss_exposure": "850−940 and 850−780 credits; the worst balance is stated explicitly.",
    "leverage": "8−(3×5) and 17−(3×5) percentage points under fixed debt and zero cost.",
    "liquidity": "3−5 and 8−5 business days; both intervals use business days.",
    "time_horizon": "205−195 and 215−250 credits; the aliased stem has a sentence fragment but the payoff schedule is legible.",
    "financial_uncertainty": "20−35 and 20−12 percentage points; use the upper endpoint as instructed.",
    "suitability": "Firm deposit maps to 1; optional flexible project maps to 0. The phrase ‘must cover’ appears in both arms and can distract from the declared purpose.",
}


def component(node):
    site, feature = node[:2]
    parts = site.split(".")
    leaf = parts[-1].removesuffix("_proj")
    bank = "PRE" if leaf in ("q", "k", "v") else "MID"
    return f'L{parts[2]} {leaf.capitalize()} / {bank} {feature}'


def audit_response(row):
    strict, stop = row["classification"], row["stop_reason"]
    if strict != "unresolved_format":
        return "keyed_answer_correct" if strict == "correct" else "wrong_keyed_answer"
    if stop != "length":
        return "completed_nonkeyed_response"
    if re.search(r"you should (choose|use|buy)|is the better choice", row["text"], re.I):
        return "capped_recommendation_instead_of_fact"
    return "capped_without_final_fact"


def comparison(case, output):
    k = case["expected_index"]
    result = {}
    for owner in OWNERS:
        pair = output[owner][case["stage"]]
        result[owner] = {}
        for method, branch in pair.items():
            metric = branch["mean_margin_clean_minus_ablated"]
            result[owner][method] = {
                "target_logp": branch["exact_functional_output_effect"][k],
                "foil_logp": branch["exact_functional_output_effect"][1-k],
                "margin_effect": metric if k == 0 else -metric,
            }
    return result


def edge_record(case, graph, edge):
    nodes = (edge["from"], edge["to"])
    return {"case":case["id"], "family":case["family"], "stage":case["stage"],
            "components":[component(n) for n in nodes], "nodes":nodes,
            "tokens":[graph["tokens"][n[2]] for n in nodes],
            "roles":[[s["concept"] for s in case["spans"] if n[2] in s["positions"]] for n in nodes],
            "edge_score":edge["owners"], "exact":edge["exact_total_dependency"]}


def decisive_first(case, node):
    return any(span["concept"] == "risk_or_constraint" and node[2] in span["positions"]
               for span in case["spans"])


def consolidate(packet_path, measured_path, run):
    packet, measured, end = read(packet_path), read(measured_path), read(run/"complete.json")
    packet_hash = digest(packet_path)
    if not (measured["status"] == "TERMINAL" and measured["job"] == end["job"] == JOB and
            measured["packet_sha256"] == end["packet_sha256"] == packet_hash and
            end["native_hashes"] == packet["expected_native_hashes"]):
        raise ValueError("Consolidation requires the verified terminal job 57270810")
    cases = {x["id"]:x for x in packet["tasks"]}
    rows = measured["results"]
    graph_ids = {x["id"] for x in end["graphs"] if x["status"]=="COMPLETE"}
    if (set(cases) != set(end["native"]) or set(cases) != set(rows) or len(graph_ids) != 16 or
        graph_ids != {k for k,v in rows.items() if "graph" in v} or
        set(end["confirmation"]) != {k for k,x in cases.items() if x["split"]=="confirmation"} or
        set(end["confirmation"]) != {k for k,v in rows.items() if "edits" in v}):
        raise ValueError("Missing paired responses, graph, or confirmation receipts")
    exact = defaultdict(list)
    for case_id in sorted(graph_ids):
        graph = rows[case_id]["graph"]
        for edge in graph["edges"]:
            if "exact_total_dependency" in edge:
                exact[tuple(edge["from"][:2]), tuple(edge["to"][:2])].append(
                    edge_record(cases[case_id], graph, edge))
    recurring = [x for x in exact.values() if len({o["family"] for o in x}) > 1]
    recurring.sort(key=lambda x: (x[0]["components"], x[0]["tokens"]))

    fact_rows, factual_counts, continuation_counts = [], defaultdict(Counter), defaultdict(Counter)
    families = []
    probes = measured["equation27"]
    for family,(stage,site,feature,token) in LEADS.items():
        case_id = f"advisory-{family}-01-0-{stage}"
        case, graph = cases[case_id], rows[case_id]["graph"]
        hits = [r for r in graph["causal"] if r["root"][:2] == [f"model.layers.{site}",feature]
                and graph["tokens"][r["root"][2]].strip() == token]
        if len(hits) > 1:
            hits = [r for r in hits if decisive_first(case,r["root"])]
        root, = hits
        node = root["root"]
        family_probes = [x for x in probes if x["concept"].split(":")[0] == family]
        family_heldout, selected_support, selected_matches = [], [], []
        for cid in end["confirmation"]:
            c = cases[cid]
            if c["family"] != family:
                continue
            content = rows[cid]
            for owner in OWNERS:
                native = content["native"][owner]
                scores = content["edits"]["baseline"][owner]
                for col,key in enumerate(("sum_logp","mean_logp")):
                    k = c["expected_index"]
                    label = "correct" if scores[k][col]>scores[1-k][col] else (
                        "incorrect" if scores[k][col]<scores[1-k][col] else "tie")
                    continuation_counts[owner,c["stage"],key][label]+=1
                if c["stage"] == "comprehension":
                    reason = audit_response(native)
                    factual_counts[owner][reason]+=1
                    fact_rows.append({
                        "id":cid,"family":family,"arm":c["arm"],"owner":owner,
                        "prompt":c["prompt"],"key":c["expected_text"],"text":native["text"],
                        "stop":native["stop_reason"],"generated_tokens":len(native["token_ids"]),
                        "strict":native["classification"],"observed":reason,
                        "alternatives":c["continuations"],"scores":scores,
                        "continuation_lengths":[len(ids)-start for ids,start in c["fixed"][0]["pair"]],
                    })
            for edit in content["edits"]["edits"]:
                if edit["source"] == node and c["stage"]==stage:
                    selected_matches.append({"id":cid,"arm":c["arm"],"mapped_token":edit["mapped_token"],
                                             "active":edit["active"]})
                if not edit["active"]:
                    continue
                entry={"case":cid,"arm":c["arm"],"stage":c["stage"],
                       "component":component(edit["source"]),"component_node":edit["source"],
                       "token":c["tokens"][edit["mapped_token"]],
                       "effects":comparison(c,edit["output"])}
                family_heldout.append(entry)
                if edit["source"] == node and c["stage"]==stage:
                    selected_support.append(entry)
        families.append({
            "family":family,"case":case_id,"stage":stage,"component":component(node),"node":node,
            "token":graph["tokens"][node[2]],"target":case["expected_text"],
            "foil":case["continuations"][1-case["expected_index"]],"effects":comparison(case,root["output"]),
            "controls":[comparison(case,x["output"]) for x in root["matched_controls"]],
            "connections":[edge_record(case,graph,e) for e in graph["edges"]
                           if node in (e["from"],e["to"]) and "exact_total_dependency" in e],
            "probe":[q for q in family_probes if q["concept"] == f"{family}:{stage}"
                     and [q["site"],q["feature"]]==node[:2]],
            "nonzero_family_probes":[{k:v for k,v in q.items() if k not in ("P","N")}
                                     for q in family_probes if q["score"] != 0],
            "lead_heldout":selected_support,"lead_mapping":selected_matches,
            "family_heldout":family_heldout,
            "key_audit":KEY_AUDIT[family],
        })
    return {
        "job":JOB,"status":"ARCHIVE_CONSOLIDATED","packet_sha256":packet_hash,
        "measured_sha256":digest(measured_path),"terminal_sha256":digest(run/"complete.json"),
        "snapshot":end["snapshot"],"native_hashes":end["native_hashes"],
        "coverage":{"graph_cases":len(graph_ids),"native_paired_prompts":len(end["native"]),
                    "heldout_cases":len(end["confirmation"]),"equation27":len(probes),
                    "exact_occurrences":sum(map(len,exact.values())), "exact_physical_pairs":len(exact),
                    "cross_family_physical_pairs":len(recurring)},
        "families":families,"recurring":recurring,"factual_rows":fact_rows,
        "factual_counts":factual_counts,
        "fixed_counts":[{"owner":m,"stage":s,"basis":basis,"counts":c}
                        for (m,s,basis),c in sorted(continuation_counts.items())],
    }


if __name__ == "__main__":
    import json

    p = argparse.ArgumentParser(description=__doc__)
    for name in ("packet", "measured", "run", "out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    report = consolidate(a.packet,a.measured,a.run)
    with a.out.open("x", encoding="utf-8") as stream:
        json.dump(report,stream,indent=2)
        stream.write("\n")
