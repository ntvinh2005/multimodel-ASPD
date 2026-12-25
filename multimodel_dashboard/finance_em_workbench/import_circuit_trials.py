"""Convert verified completed reports to paired graph records for Workbench."""

import argparse
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent


def read(source, name, expected, examples):
    path = source / name
    d = json.loads(path.read_text())
    if not d["status"].startswith(("COMPLETE","BOUNDED_PARTIAL")) or d["snapshot"] != expected:
        raise ValueError("Unexpected experiment identity or incomplete artifact")
    if d["probes"] != hashlib.sha256((source/"expanded_probes.json").read_bytes()).hexdigest():
        raise ValueError("Mismatched probe packet")
    physical_path = source / f"physical-edges-{name.rsplit('-',1)[1]}"
    physical = json.loads(physical_path.read_text()) if physical_path.is_file() else None
    if physical and physical["snapshot"] != d["snapshot"]:
        raise ValueError("Physical edge snapshot mismatch")
    for n, g in enumerate(d["graphs"]):
        row = examples[g["prompt"]]
        token = g["anchor_token"]
        g["token_label"] = row["tokens"][token]
        g["prompt_text"] = row["prompt"]
        g["physical_edges"] = physical["graphs"][n]["edges"] if physical else []
        g["parent_limit"] = None
        g["scope"] = None
        if physical and any(g[k] != physical["graphs"][n][k] for k in ("source","prompt","anchor_token")):
            raise ValueError("Physical edge anchor mismatch")
        for b,f in zip(g["base"],g["finance"],strict=True):
            b["parent_rank"] = f["parent_rank"] = None
            if b["from"]!=f["from"] or b["to"]!=f["to"]:
                raise ValueError("Cannot pair mismatched nodes")
    d["artifact_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return d



def read_wide(source, job, prior, expected, examples):
    path = source / f"wide-component-graph-{job}.json"
    d = json.loads(path.read_text())
    if (d["status"] != "COMPLETE_EXPLORATORY_WIDE_GRAPHS" or d["snapshot"] != expected
            or d["probe_sha256"] != prior["probes"]
            or d["prior_interventions_sha256"] != prior["artifact_sha256"]):
        raise ValueError("Mismatched wide graph identity")
    graphs = []
    for context in d["contexts"]:
        prompt = examples[context["id"]]
        root_node = context["root"]
        anchor = root_node[-1]
        for view in context["graphs"]:
            g = {"source":root_node, "prompt":context["id"], "anchor_token":anchor,
                 "token_label":prompt["tokens"][anchor], "prompt_text":prompt["prompt"],
                 "scope":view["scope"], "parent_limit":d["parent_k"],
                 "base":[], "finance":[], "physical_edges":[]}
            for record in view["edges"]:
                exact = record.get("exact", {})
                for side in ("base", "finance"):
                    m = record[side]
                    rank = m["selected_rank"]
                    if rank is not None and not 1 <= rank <= d["parent_k"]:
                        raise ValueError("Unexpected per-owner parent rank")
                    g[side].append({"from":record["from"], "to":record["to"], "taylor_E":m["E"],
                        "normalized_absolute_w":m["w"], "parent_rank":rank,
                        "exact_e_difference":exact.get(side, {}).get("exact_e_difference")})
                if exact:
                    bn, fn = (exact[m]["physical_norm"] for m in ("base", "finance"))
                    g["physical_edges"].append({"effects":{"exact_e_difference":{
                        "base_norm":bn, "finance_norm":fn, "finance_to_base_norm":fn / bn if bn else None,
                        "physical_output_cosine":None}}})
                else:
                    g["physical_edges"].append(None)
            graphs.append(g)
    return {"job":job,"snapshot":d["snapshot"],"status":d["status"],"sites":d["sites"],
            "graphs":graphs,"interventions":prior["interventions"],"interventions_job":prior["job"],
            "artifact_sha256":hashlib.sha256(path.read_bytes()).hexdigest()}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--analysis", type=Path, required=True)
    cli.add_argument("--content-job", type=int)
    cli.add_argument("--wide-job", type=int)
    a = cli.parse_args()
    expected = json.loads((root/"dataset.json").read_text())["metadata"]["snapshot"]
    examples = {r["id"]:r for r in json.loads((root/"measured_prompts.json").read_text())["screen_prompts"]}
    pairs = [(56841044,"component-circuit-56841044.json")]
    if a.content_job is not None:
        pairs.append((a.content_job,f"component-content-{a.content_job}.json"))
    result = [{"job":job,"interventions_job":None,**read(a.analysis, path, expected, examples)} for job,path in pairs]
    if a.wide_job is not None:
        result.append(read_wide(a.analysis, a.wide_job, result[-1], expected, examples))
    (root/"component_trials.json").write_text(json.dumps(result,separators=(",",":"),allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
