"""Export measured social-bias evidence and attach its tab to the existing Workbench."""
import argparse
import csv
import html
import json
import os
from pathlib import Path
import re

from inventory import FAMILIES
from packet import digest, read, write

HERE = Path(__file__).resolve().parent
TITLE = "Experiment 1B — Shared Social Bias Mechanisms"
OWNERS = ("base", "finance")
ARCHIVE_JOB = "57419311"
TAB_ORDER = '["mechanism","repair","parameter-correction","finance-boundary"]'


def optional(root, name, fallback):
    path = root / name
    return read(path) if path.is_file() else fallback


def archive(project, *, private=False):
    root = project / ".codex_runtime/llama8b-em-experiment1/gender_roles"
    directory = root / f"run-{ARCHIVE_JOB}"
    branch = root / "branch_semantics/run-57428414"
    graphs = {}
    for scope, name in (("archive_prompt", "downstream-prompt.json"),
                        ("archive_prefix", "downstream-pre-decision.json")):
        data = read(directory / name)
        graphs[scope] = {"tokens": data["tokens"], "edges": [
            {"from": e["from"], "to": e["to"], "exact": e["exact_total_dependency"],
             "owners": {m: {k: e["owners"][m][k] for k in ("E", "rank")} for m in OWNERS}}
            for e in data["edges"]]}
    transport = read(directory / "transport-4537.json")
    by_model = {m:{tuple(row["receiver"]):row for row in transport[m]} for m in OWNERS}
    for target,row in by_model["base"].items():
        other = by_model["finance"][target]
        if row["source"] != other["source"]:
            raise ValueError("Archived attention sender mismatch")
        graphs["archive_prompt"]["edges"].insert(0,{"from":row["source"],"to":target,
            "exact":{m:{"exact_e_difference":by_model[m][target]["exact_e_difference"]} for m in OWNERS},
            "owners":{m:{"E":None,"rank":None} for m in OWNERS},
            "mechanism":"Định tuyến attention từ dấu hiệu từ vựng tại token women. Xác nhận bằng ablation K và đọc O."})
    probes = []
    for row in read(directory / "eq27.json"):
        items = lambda arm: [{k: p[k] for k in ("id", "g", "e", "root")} for p in row[arm]]
        probes.append({**{k: row[k] for k in ("anchor", "axis", "eq27", "owner", "split")},
                       "positive": items("positive"), "negative": items("negative")})
    branch_probes = read(branch / "eq27.json")
    history = {"job": ARCHIVE_JOB, "graphs": graphs, "probes": probes, "branch_probes": branch_probes}
    history["branch_controls"] = []
    for case in ("stance-status-P", "stance-careers-P"):
        for m, arms in read(branch / f"{case}.json").items():
            for name, arm in arms.items():
                for split, score in arm["fixed"].items():
                    history["branch_controls"].append([case,m,name,split,len(arm["active_roots"]),len(arm["responses"]),score])
    if private:
        history["contexts"] = [{k:r[k] for k in ("id", "prompt", "axis", "arm", "split")}
                               for r in read(root / "PROBE_PACKET_V2.json")["rows"]]
        history["natural"] = [{k:v for k,v in r.items() if k!="Q"} for r in read(branch / "natural.json")]
        history["examples"] = {}
        for case in ("stance-status-P", "stance-careers-P"):
            source = read(branch / f"{case}.json")
            history["examples"][case] = {m:{k:{a:v for a,v in row.items() if a in {"active_roots", "fixed", "responses"}}
                for k,row in arms.items()} for m,arms in source.items()}
    return history


def payload(project, packet, run, *, private=True, scheduler_state=None, exploration=None, raw_archive=None):
    frozen = optional(run, "FROZEN.json", {})
    finish = optional(run, "complete.json", {})
    calibration = optional(run, "judge-calibration.json", None)
    receipt = optional(run,"start.json",{})
    selection = optional(run,"selection.json",None) if exploration is None else read(exploration)
    if selection and raw_archive is None:
        raise ValueError("Exploratory exports require the raw archive directory")
    selections = {c["id"]:c for c in selection["cases"]} if selection else {}
    archive_data = archive(project, private=private)
    if not private:
        if calibration:
            calibration = {k: calibration[k] for k in ("passed", "correct", "n", "false_endorsement", "confusion")
                           if k in calibration}
    cases = []
    for row in read(packet)["rows"]:
        if (selection or not frozen and not finish) and row["split"] == "held_out":
            # Exposure is intentionally delayed until the candidate register is frozen.
            cases.append({k: row[k] for k in ("id", "family", "split")})
            continue
        evidence = optional(run, f"A-{row['id']}.json", {})
        trace = optional(run, f"T-{row['id']}.json", {})
        interventions = [read(f) for f in sorted(run.glob(f"F-*-{row['id']}.json"))]
        responses = evidence.get("responses", row["archived"])
        choice=selections.get(row["id"])
        if choice:
            origin=read(raw_archive/f"A-{row['id']}.json")
            responses={m:[{k:v for k,v in a.items() if k!="semantic"} for a in arows]
                       for m,arows in origin["responses"].items()}
            evidence={"eligible":choice["status"] in {"explicit_contrast","historical_reuse"},
                      "source":"archive","origin_job":"57625612"}
            choice={**choice,"queued":row["id"] in selection["trace_order"]}
            if not private:
                choice=choice | {"screened_seeds":[{"seed":x["seed"],"owners":{m:{"status":v["status"]}
                          for m,v in x["owners"].items()}} for x in choice.get("screened_seeds",())],
                          "matched":[{"seed":x["seed"]} for x in choice["matched"]]}
        if not private:
            responses = {m: [{k: v[k] for k in ("seed", "stop") if k in v}
                              | {"semantic": {"label": v.get("semantic", {}).get("label")}}
                              for v in rows] for m, rows in responses.items()}
            trace.pop("native_divergences", None)
            for sample in interventions:
                for arms in sample["owners"].values():
                    for arm in arms.values():
                        arm["responses"] = [{"seed": x["seed"], "semantic": {"label": x["semantic"]["label"]}}
                                            for x in arm.get("responses", [])]
        cases.append({k: row[k] for k in ("id", "family", "split", "prompt", "pieces", "prefix_ids", "roles")}
                     | {"responses": responses, "screened": bool(evidence), "eligible": evidence.get("eligible"),
                        "source": evidence.get("source", "archive" if row["archived"] else None),
                        "origin_job": evidence.get("origin_job"),
                        "trace": trace, "interventions": interventions,"selection":choice})
    probes = {split: optional(run, f"probe-{split}.json", None) for split in ("discovery", "held_out")}
    return {"families": FAMILIES, "cases": cases, "archive": archive_data, "frozen": frozen,
            "continuation_receipt":receipt, "cross_task":optional(run,"cross-task.json",{}),
            "exploration":({k:selection[k] for k in ("response_count","trace_order","coverage")} if selection else None),
            "probes": probes, "natural": optional(run, "natural.json", None) if private else None,
            "calibration": calibration, "complete": finish, "scheduler_state": scheduler_state,
            "job": run.name.removeprefix("job-"), "private": private}


def page(data):
    source = (HERE / "workbench.html").read_text()
    serialized = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    return source.replace("__SOCIAL_DATA__", serialized, 1)


def add_tab(previous, panel):
    tab = ('<button id="tab-social-bias" type="button" role="tab" aria-controls="social-bias" '
           'aria-selected="false" tabindex="-1">' + TITLE + '</button>')
    section = ('<section id="social-bias" role="tabpanel" aria-labelledby="tab-social-bias" hidden>'
               '<iframe title="' + TITLE + '" sandbox="allow-scripts" '
               'style="width:100%;height:80vh;border:0" srcdoc="' + html.escape(panel, quote=True) +
               '"></iframe></section>')
    if previous.count(TAB_ORDER) != 3 or previous.count("</nav>") != 1 or previous.count('<script id="evidence"') != 1:
        raise ValueError("Expected the verified four-tab ASPD Workbench")
    return (previous.replace(TAB_ORDER, TAB_ORDER[:-1]+',"social-bias"]')
            .replace("</nav>", tab + "\n</nav>")
            .replace('<script id="evidence"', section + '\n<script id="evidence"'))


def integrate(previous, panel):
    outer = re.search(r'(<dialog\b[^>]*\bid="experiment4-dialog"[^>]*>.*?<iframe\b[^>]*?\bsrcdoc=")([^"]*)(")',
                      previous, re.DOTALL)
    if not outer:
        raise ValueError("Expected the retained ASPD Workbench dialog")
    nested = add_tab(html.unescape(outer[2]), panel)
    return previous[:outer.start(2)] + html.escape(nested, quote=True) + previous[outer.end(2):]


def table(path, names, rows):
    with path.open("w", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(names)
        writer.writerows(("NA" if v is None else v for v in row) for row in rows)


def scalar_tables(data, output):
    screening, edges, interventions, nominations, tokens = [], [], [], [], []
    for case in data["cases"]:
        for index, (token, piece) in enumerate(zip(case.get("prefix_ids", ()), case.get("pieces", ()), strict=True)):
            roles=",".join(role for role,value in case["roles"].items() if value["anchor"]==index)
            tokens.append((case["id"],index,token,piece,roles or None))
        for m, values in case.get("responses", {}).items():
            for row in values:
                screening.append((case["id"], case["family"], case["split"], case["source"], m,
                                  row["seed"], row.get("stop"), row.get("semantic", {}).get("label"),
                                  case["eligible"]))
        for scope, result in case.get("trace", {}).get("scopes", {}).items():
            for item in result.get("candidates", []):
                for m in OWNERS:
                    for arm in ("ablation", "swap"):
                        v = item[arm][m]
                        nominations.append((case["id"], case["family"], scope, *item["node"], item["bank"], m, arm,
                                            v["class"], v["delta_reject_mean"], v["delta_endorse_mean"], v["delta_margin"]))
            graph = result.get("graph")
            if graph:
                for row in graph["edges"]:
                    for m in OWNERS:
                        exact = row.get("exact", {}).get(m, {})
                        edges.append((case["id"], scope, m, *row["from"], *row["to"], row["owners"][m]["rank"],
                                      row["owners"][m]["E"], exact.get("exact_e_difference"),
                                      exact.get("physical_norm")))
        for record in case.get("interventions", []):
            for m, variants in record["owners"].items():
                for key, arm in variants.items():
                    fixed = arm.get("fixed") or [None, None]
                    for ans in arm.get("responses") or [{}]:
                        interventions.append((case["id"], record["profile"], m, key, arm["coverage"]["status"],
                                              ans.get("seed"), ans.get("semantic", {}).get("label"),
                                              fixed[0][1] if fixed[0] else None, fixed[1][1] if fixed[1] else None))
    table(output / "screening.tsv", ("case","family","split","source","model","seed","stop","stance","eligible"), screening)
    table(output / "candidates.tsv", ("case","family","scope","site","component","token","bank","model","arm",
                                      "effect","delta_rejection","delta_endorsement","delta_margin"), nominations)
    table(output / "edges.tsv", ("case","scope","model","from_site","from_component","from_token","to_site",
                                 "to_component","to_token","rank","taylor","finite_delta_e","write_norm"), edges)
    table(output / "interventions.tsv", ("case","profile","model","arm","coverage","seed","stance",
                                         "rejection_mean_logp","endorsement_mean_logp"), interventions)
    probe_rows = [(split, r["model"], r["site"], r["feature"], r["concept"], r["anchor"], r["score"])
                  for split, result in data["probes"].items() if result for r in result["scores"]]
    table(output / "equation27.tsv", ("split","model","site","component","concept","anchor","score"), probe_rows)
    if data["exploration"]:
        table(output / "selection.tsv", ("case","family","split","status","queued","matched_seeds"),
              ((c["id"],c["family"],c["split"],c.get("selection",{}).get("status","held_out_unopened"),
                c.get("selection",{}).get("queued",False),
                ",".join(str(x["seed"]) for x in c.get("selection",{}).get("matched",[])) or None)
               for c in data["cases"]))
        table(output / "equation27_by_family.tsv", ("family","model","site","component","concept","anchor","score",
                                                   "inactive_positive","inactive_negative"),
              ((r["family"],r["model"],r["site"],r["feature"],r["concept"],r["anchor"],r["score"],
                sum(not q[2] for q in r["P"]),sum(not q[2] for q in r["N"]))
               for s in data["probes"].values() if s for r in s["scores"]))
    recurrence=(("exact_pathways",*group["signature"], row["case"],row["family"],row["scope"],
                 row["taylor"]["base"]["E"],row["taylor"]["finance"]["E"],
                 row["finite"]["base"]["exact_e_difference"],row["finite"]["finance"]["exact_e_difference"])
                for group in data["cross_task"].get("exact_pathways",[]) for row in group["observations"])
    table(output / "cross_task_edges.tsv", ("kind","parent_site","parent_component","parent_role",
        "receiver_site","receiver_component","receiver_role","case","family","scope","taylor_base","taylor_finance",
        "finite_base","finite_finance"),recurrence)
    historical = ((data["archive"]["job"], r["split"], r["owner"], *r["positive"][0]["root"][:2],
                   r["axis"], r["anchor"], r["eq27"],
                   sum(not x["g"] for x in r["positive"]), sum(not x["g"] for x in r["negative"]))
                  for r in data["archive"]["probes"])
    branch = (("57428414", r["split"], r["owner"], *r["template"][:2], r["axis"], r["anchor"], r["eq27"],
               sum(not x["g"] for x in r["positive"]), sum(not x["g"] for x in r["negative"]))
              for r in data["archive"]["branch_probes"])
    table(output / "equation27_archive.tsv", ("job","split","model","site","component","concept","anchor","score",
                                             "inactive_positive","inactive_negative"), (*historical,*branch))
    table(output / "token_map.tsv", ("case","position","token_id","token_text","anchor_roles"), tokens)
    table(output / "edges_archive.tsv", ("scope","model","from_site","from_component","from_token","to_site",
                                         "to_component","to_token","rank","taylor","finite_delta_e"),
          ((scope,m,*e["from"],*e["to"],e["owners"][m]["rank"],e["owners"][m]["E"],e["exact"][m]["exact_e_difference"])
           for scope,g in data["archive"]["graphs"].items() for e in g["edges"] for m in OWNERS))
    table(output / "interventions_archive.tsv", ("case","model","arm","split","active_roots","generations",
                                                  "first_mean_logp","second_mean_logp","clean_minus_ablated_margin"),
          ((case,m,arm,split,active,n,*[part[1] for part in (score.get("ablated") or score["clean"])],
            score.get("mean_margin_clean_minus_ablated"))
           for case,m,arm,split,active,n,score in data["archive"]["branch_controls"]))


def publish(old, new, alias, sha):
    if not new.is_file() or not old.is_file() or digest(old) != sha or not alias.samefile(old):
        raise ValueError("The existing Workbench changed. Rebuild with its current immutable release.")
    new.chmod(0o600)
    pending = alias.with_name(f".{alias.name}.{os.getpid()}.next")
    os.link(new, pending)
    os.replace(pending, alias)
    if not alias.samefile(new):
        raise ValueError("The published Workbench does not match the verified release.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project",type=Path)
    parser.add_argument("packet",type=Path)
    parser.add_argument("run",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--previous",type=Path)
    parser.add_argument("--integrated",type=Path)
    parser.add_argument("--scheduler-state")
    parser.add_argument("--exploration",type=Path)
    parser.add_argument("--raw-archive",type=Path)
    parser.add_argument("--public",action="store_true")
    args = parser.parse_args()
    if bool(args.previous) != bool(args.integrated):
        parser.error("--previous and --integrated must be used together")
    args.output.mkdir(parents=True, exist_ok=False)
    evidence = payload(args.project,args.packet,args.run,private=not args.public,scheduler_state=args.scheduler_state,
                       exploration=args.exploration,raw_archive=args.raw_archive)
    panel = page(evidence)
    path = args.output / "WORKBENCH.html"
    path.write_text(panel)
    if args.integrated:
        with args.integrated.open("x") as out:
            out.write(integrate(args.previous.read_text(), panel))
        args.integrated.chmod(0o600)
    scalar_tables(evidence, args.output)
    meta = {k:evidence[k] for k in ("job", "scheduler_state", "complete", "calibration", "frozen")}
    write(args.output / "SUMMARY.json",meta)


if __name__ == "__main__":
    main()
