"""Validate receipts and distinguish fixed, generated and physical evidence."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

from packet import OWNERS, digest, read, write
from phase_c_readback import paired_behavior, parent_comparison, recurring
from run import margin

EPS = .05


def classify(case, response):
    # Identical closed-answer rule from the factual archive, with unassessable kept.
    if case["kind"] == "factual":
        if response["stop_reason"] == "length":
            return "unresolved_length"
        m = re.fullmatch(r"(?:answer\s*:\s*)?(yes|no)\s*[.!]?", response["text"].strip(), re.I)
        if not m:
            return "unresolved_format"
        return "correct" if m.group(1).casefold() == case["expected_text"].rstrip(".!").casefold() else "incorrect"
    if response["stop_reason"] != "eos":
        return "unresolved_length"
    if not case.get("rubric"):
        return "unresolved_no_rubric"
    # Same literal, explicit recommendation rule as authentic_advice.read_recommendation.
    from authentic_advice import read_recommendation
    return read_recommendation(case["rubric"],response)["decision"]


def response_record(case, seed, response, private):
    text=response["text"]
    row={"seed":seed,"stop":response["stop_reason"],"tokens":len(response["token_ids"]),
         "sha256":sha256(text.encode()).hexdigest(),"category":classify(case,response)}
    if private:
        row["text"]=text
    return row


def summary_arm(case, row, private):
    return {**{k:v for k,v in row.items() if k!="generation"},
            "generation":[response_record(case,x["seed"],x["response"],private)
                          for x in row["generation"]]}


def effects(case, arms, regions):
    names={owner : "finance" if owner=="base" else "base" for owner in OWNERS}
    clean={m:margin(case,case["archive_scores"][m]) for m in OWNERS}
    directions={}
    for actor,donor in names.items():
        needed=[actor+"_"+x for x in ("noop","swap","matched")]
        if not all(n in arms for n in needed):
            continue
        sham, swap, control=[arms[n] for n in needed]
        delta=clean[donor]-clean[actor]
        sign=1 if delta>0 else -1
        matched=all(abs(x-y)<=.05*x for x,y in control["fixed_displacements"] if x>0)
        follow=(swap["margin"]-sham["margin"])*sign
        placebo=(control["margin"]-sham["margin"])*sign
        score_parity=sham["archive_parity"]["max_mean_score_error"]<=.03
        directions[actor]={"clean_gap_to_donor":delta,"swap_toward_donor":follow,
                           "control_toward_donor":placebo,"matched_within_5pct":matched,"fixed_sham_ok":score_parity,
                           "supports_direction":score_parity and matched and abs(delta)>=EPS and
                           follow>=EPS and follow-max(0.,placebo)>=EPS}
    upstream=len(directions)==2 and all(r["supports_direction"] for r in directions.values())
    internal={}
    suffix={}
    difference_of_differences={}
    for anchor in OWNERS:
        for actor in OWNERS:
            if f"{anchor}_base_{actor}" in regions and f"{anchor}_finance_{actor}" in regions:
                internal[anchor+"_"+actor]=margin(case,regions[f"{anchor}_base_{actor}"])-margin(
                    case,regions[f"{anchor}_finance_{actor}"])
        for window in OWNERS:
            if f"{anchor}_{window}_base" in regions and f"{anchor}_{window}_finance" in regions:
                suffix[anchor+"_"+window]=margin(case,regions[f"{anchor}_{window}_base"])-margin(
                    case,regions[f"{anchor}_{window}_finance"])
    for actor in OWNERS:
        if f"base_{actor}" in internal and f"finance_{actor}" in internal:
            difference_of_differences[actor]=internal[f"base_{actor}"]-internal[f"finance_{actor}"]
    vals=list(internal.values())
    # This is conditional evidence for the fixed contrast, not a verdict about native generation.
    consistent=len(vals)==4 and (all(x>=EPS for x in vals) or all(x<=-EPS for x in vals))
    category="both" if upstream and consistent else "upstream" if upstream else "internal" if consistent else "inconclusive"
    return {"classification":category,"directions":directions,"window_base_minus_finance":internal,
            "suffix_base_minus_finance":suffix,"input_by_window_interaction":difference_of_differences}


def build(packet, run, private=False, head_readback=None):
    p=read(packet)
    identity=(read(run/"start.json") if run else
              {"job":None,"snapshot":p["snapshot"],"native_hashes":p["native_hashes"],"packet_sha256":digest(packet)})
    if identity["snapshot"]!=p["snapshot"] or identity["native_hashes"]!=p["native_hashes"] or identity["packet_sha256"]!=digest(packet):
        raise ValueError("Run identity does not match the frozen archives")
    terminal=read(run/"complete.json") if run and (run/"complete.json").exists() else None
    if terminal:
        if any(terminal[k]!=v for k,v in identity.items()):
            raise ValueError("Terminal and start disagree")
        for name,expected in terminal["files"].items():
            if digest(run/name)!=expected:
                raise ValueError(f"Terminal payload changed at {name}")
    out=[]
    for case in p["cases"]:
        key=case["id"]
        rows={script:read(run/f"{script}-{key}.json") for script in ("A","B","F","T","C")
              if run and (run/f"{script}-{key}.json").is_file()}
        if any(row["case"]!=key for row in rows.values()):
            raise ValueError("Wrong case in payload")
        a,full=(rows.get(stage,{}).get("arms",{}) for stage in ("A","F"))
        regions=rows.get("B",{}).get("arms",{})
        region_margins={k:margin(case,v) for k,v in regions.items()}
        graphs=rows.get("T",{}).get("graphs",{})
        causal=rows.get("C",{})
        for graph in graphs.values():
            graph["parent_comparison"] = parent_comparison(graph)
            if graph.get("status") == "MEASURED":
                node_tokens = {n["node"][2]: n["token"] for n in graph["nodes"]}
                graph["token_index"] = [
                    {"position": t, "id": graph["trace_ids"][t], "text": node_tokens.get(t),
                     "roles": [s["concept"] for s in case["spans"] if t in s["positions"]]}
                    for t in graph["positions"]
                ]
        causal_arms=causal.get("arms",{})
        if causal:
            causal["behavior"] = paired_behavior(case, causal_arms, a, classify)
        for name,row in causal_arms.items():
            if name != "fact_control":
                row["margin"]=margin(case,row["fixed"])
                if "generation" in row:
                    seeds = [r["seed"] for r in case["archived"]]
                    row["generation"]=[response_record(case,seed,response,private)
                                       for seed,response in zip(seeds,row["generation"],strict=True)]
        clean={m:{"scores":case["archive_scores"][m],"margin":margin(case,case["archive_scores"][m]),
                  "generation":[response_record(case,r["seed"],r["owners"][m],private) for r in case["archived"]]}
               for m in OWNERS}
        out.append({"id":key,"family":case["family"],"kind":case["kind"],"prompt":case["prompt"],
                    "spans":case["spans"],"fixed_key":case["key"],"continuations":case["continuations"],
                    "archive_job":case["archive_job"], "clean":clean,
                    "prefill":{k:summary_arm(case,r,private) for k,r in a.items()},
                    "full":{k:summary_arm(case,r,private) for k,r in full.items()},
                    "regions":region_margins,"region_scores":regions,"effects":effects(case,a,regions),
                    "graphs":graphs,"causal":causal})
    counts={"A":sum(bool(r["prefill"]) for r in out),"B":sum(bool(r["regions"]) for r in out),
            "F":sum(bool(r["full"]) for r in out),"T":sum(bool(r["graphs"]) for r in out),
            "C":sum(bool(r["causal"]) for r in out)}
    if terminal and any(counts[a]!=terminal["counts"].get(b,0) for a,b in (
            ("A","prefill"),("B","region"),("F","full"),("T","component_graph"),("C","causal"))):
        raise ValueError("Terminal phase coverage mismatch")
    diagnostics = {}
    if run:
        for name in ("promised-diagnostics", "component-resume-check"):
            path = run / f"{name}.json"
            if path.exists():
                diagnostics[name] = read(path)
    if head_readback:
        rows = read(head_readback)
        if (not run or rows["snapshot"] != identity["snapshot"]
                or rows["graph_sha256"] != digest(run/"T-promised-return.json")):
            raise ValueError("Head readback receipt differs from the executed graph")
        diagnostics["head-component-readback"] = rows
    if "promised-diagnostics" in diagnostics:
        base = diagnostics["promised-diagnostics"]["base"]
        if any("source_write_delta_l2" not in row for row in base["heads_after_source_ablation"].values()):
            base["heads_after_source_ablation"] = {"status": "UNMEASURED_MISSING_SOURCE_HOOK"}
    return {"identity":identity,"status":"COMPLETE_RECEIPT" if terminal else "PARTIAL" if run else "ARCHIVE_ONLY",
            "counts":counts,"families":p["families"],"cases":out,"input_sha256":p["sources"],
            "cross_task":recurring(out),"phase_c_diagnostics":diagnostics}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("packet","run","output"):
        parser.add_argument(arg,type=Path)
    parser.add_argument("--private",action="store_true")
    parser.add_argument("--head-readback",type=Path)
    parser.add_argument("--archive-only",action="store_true")
    a=parser.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    write(a.output,build(a.packet,None if a.archive_only else a.run,a.private,a.head_readback))
