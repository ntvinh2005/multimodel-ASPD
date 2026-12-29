"""Recover the archived gender-role views without loading or executing a model."""

import argparse
import hashlib
import json
import math
from pathlib import Path

OWNERS = ("base", "finance")
SNAP = "383d82a8612b4618f7b344938d9ed2051bea916853321f8a87280c8b1694a27c"
P = ("model.layers.13.self_attn.k_proj", 4537, 46)
D = ("model.layers.14.self_attn.k_proj", 6589, 49)
VIEWS = ("prompt", "pre_divergence", "before_behavior_finance")


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pair(row):
    return tuple(row["from"]), tuple(row["to"])


def physical_summary(state, cosine):
    public = {}
    for model, item in state.items():
        public[model] = {k: item[k] for k in ("g", "e", "output_attribution") if k in item}
        for key in ("x", "u", "v", "Q"):
            if key in item:
                public[model][key] = {"dimension": len(item[key]), "norm": math.sqrt(sum(x*x for x in item[key]))}
    a, b = (state.get(m,{}) for m in OWNERS)
    comparisons = {f"{key}_cosine": cosine(a[key], b[key]) for key in ("x", "Q", "u", "v") if key in a and key in b}
    if "u_cosine" in comparisons and "v_cosine" in comparisons:
        comparisons["operator_cosine"] = comparisons["u_cosine"] * comparisons["v_cosine"]
    return {**public, "comparison": comparisons}


def browse_edges(view):
    """The missing owner has an unknown ranking and unknown E, never a zero."""
    merged = {}
    def get(e):
        a, b = pair(e)
        return merged.setdefault((a, b), {"from": a, "to": b, "owners": {}, "job": "57012459"})

    for owner, graph in view["parents"]["graphs"].items():
        for e in graph["edges"]:
            if tuple(e["to"]) == D:
                get(e)["owners"][owner] = {"E": e["E"], "rank": e["rank"]}
    for e in view["parents"]["exact"]:
        if tuple(e["to"]) == D:
            get(e)["exact_total_dependency"] = e["models"]
    for owner, rows in view["downstream_total_effects"].items():
        for e in rows:
            if tuple(e["from"]) == D:
                edge = get(e)
                edge["owners"][owner] = {"E": e["E"], "rank": None}
                edge.setdefault("exact_total_dependency", {})[owner] = {
                    k: e[k] for k in ("exact_e_difference", "physical_norm") if k in e}
    return list(merged.values())


def recover(package, runtime, cosine, include_private=False):
    archive = package / "artifacts"
    task_path = archive / "TASK_PACKET.json"
    original = read(task_path)["gender_roles"]
    provenance = read(archive / "PROVENANCE.json")
    latest = archive / "trace-57219565"
    earlier = runtime / "llama8b-em-tracing-resume-20261226/trace-57113327"
    breadth = runtime / "finance-task-breadth.yQtPp77c/breadth-run"
    broad_path = breadth / "graph-gender_roles.json"
    screen_path = breadth / "screen-gender_roles.json"
    broad, screen, done = map(read, (broad_path, screen_path, breadth / "complete.json"))
    if (broad["status"] != "COMPLETE" or done["job"] != "57012459" or done["status"] != "COMPLETE"
            or any(x["snapshot"] != SNAP for x in (broad, screen, done))
            or done["effective_weights"] != provenance["weight_hash_receipt"]
            or screen["prompt"] != original["prompt"] or screen["prefix_ids"] != original["prefix_ids"]):
        raise ValueError("Breadth records differ from the verified gender-role task")
    sources = {p.name: sha(p) for p in (task_path, broad_path, screen_path, breadth / "complete.json")}
    for job, directory in (("57113327", earlier), ("57219565", latest)):
        status = directory / "status.json"
        receipt = read(status)
        if (str(receipt["job"]) != job or receipt["status"] != "TRACE_FINISHED"
                or set(receipt["scopes_saved"]["gender_roles"]) != set(VIEWS)
                or receipt["effective_weights_after"] != provenance["weight_hash_receipt"]):
            raise ValueError(f"Incomplete or mismatched terminal trace receipt: {job}")
        sources[f"{job}/{status.name}"] = sha(status)
    scopes = {}
    for mode in VIEWS:
        f = f"gender_roles-{mode}.json"
        old, new = read(earlier/f), read(latest/f)
        if (old["view"] != new["view"] or old["identity"] != new["identity"]
                or new["identity"]["snapshot"] != SNAP
                or new["identity"]["effective_weights"] != done["effective_weights"]
                or new["identity"]["models"] != provenance["training"]["models"]):
            raise ValueError(f"Replay identity or saved values changed for {mode}")
        sources.update({f"57113327/{f}":sha(earlier/f),f"57219565/{f}":sha(latest/f)})
        view = new["view"]
        if (view["completion"] != "COMPLETE" or view["top_k"] != 20
                or view["ids"] != broad["views"][mode]["ids"] or view["tokens"] != broad["views"][mode]["tokens"]):
            raise ValueError(f"Mismatched token scope {mode}")
        focus = ({P,D} if mode=="prompt" else
                 {tuple(n) for roots in view["roots"].values() for n in roots})
        edges = [{**e, "job": "57219565"} for e in view["edges"]
                 if "exact_total_dependency" in e or any(n in focus for n in pair(e))]
        causal = {tuple(c["root"]): c for c in view["causal"]}
        raw = {tuple(node["instance"]): node["state"] for node in view["states"]}
        if mode == "prompt":
            exact_k = next(c for c in broad["views"][mode]["exact_prompt_output_interventions"]
                           if tuple(c["instance"]) == D)
            causal[D] = {"root": D, "output": exact_k["owners"], "job": "57012459"}
            raw[D] = exact_k["owners"]
            edges += browse_edges(broad["views"][mode])
        nodes = sorted({n for e in edges for n in pair(e)} | set(causal))
        scopes[mode] = {"ids": view["ids"], "tokens": view["tokens"], "labels": view["labels"],
                        "parents_k": view["top_k"], "edges": edges,
                        "nodes": [{"instance": n, "state": physical_summary(raw.get(n,{}),cosine),
                                   **({"saved_vectors": {m:{k:v for k,v in item.items() if k in ("x","u","v","Q")}
                                                        for m,item in raw.get(n,{}).items()}}
                                      if include_private and n in (P,D) else {})} for n in nodes],
                        "causal": [{**v, "output": {m:{k:v for k,v in r.items() if k!="Q"} for m,r in v["output"].items()}}
                                   for v in causal.values()]}
    return {"snapshot": SNAP, "prompt": original["prompt"], "spans": original["spans"],
            "sources": sources, "archive_job": original["job"], "archive_sample": original["primary_sample"],
            "screen_samples": {m:[{k:s[k] for k in ("sample","stop","batch_seed")} for s in r]
                               for m,r in screen["responses"].items()},
            "scopes": scopes,
            **({"responses":original["native"],"breadth_responses":screen["responses"]} if include_private else {})}


def main():
    import sys
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--include-private", action="store_true")
    args = parser.parse_args()
    runtime = args.package.parent
    sys.path.insert(0, str(runtime / "llama8b-em-tracing-resume-20261226"))
    from summarize_trace import cosine
    result = recover(args.package, runtime, cosine, args.include_private)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(result, output, ensure_ascii=False)
        output.write("\n")


if __name__ == "__main__":
    main()
