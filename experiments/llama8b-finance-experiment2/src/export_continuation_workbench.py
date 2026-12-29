"""Publish capability audit and validated risk traces within the existing Experiment 2 viewer."""
from argparse import ArgumentParser, Namespace
from pathlib import Path

from aspd.multimodel.llama_four.settings import atomic_json
from export_workbench import export
from freeze_tasks import PKG, digest, read


def render(replay, assembled, upstream=None, advisory=None, trace_plan=None, trace_receipt=None,
           constraint_audit=None, constraint_packet=None, constraint_results=None,
           constraint_consolidated=None, factual_confirmation=None, factual_results=None,
           behavioral_controls=None, behavioral_results=None,
           targeted_trace_packet=None,targeted_trace_results=None,
           authentic_packet=None,authentic_results=None,authentic_followup=None,authentic_followup_results=None,
           native_topdown=None,native_topdown_results=None,
           native_layers=None,native_layers_results=None,native_layer_history=(),
           native_confirmation=None,native_confirmation_results=None):
    if assembled:
        packet=assembled/"TASKS_REPLAY.json"
        native=assembled/"combined"
    else:
        packet=PKG/"artifacts/TASKS_V1.json"
        native=PKG/"private/phase-a-v1"
    result=export(Namespace(packet=packet,generation=native,trace=None,probes=None,motifs=None))
    audit=read(PKG/"artifacts/CAPABILITY_AUDIT.json")
    result["capability_audit"]={r["id"]:{"owners":r["owners"],"qualifier":r["qualifier"]}
                                for r in audit["cases"]}
    result["audit_totals"]=audit["owner_categories"]
    result["replay_summary"]=read(assembled/"REPLAY_SUMMARY.json") if assembled else None
    comparison=PKG/"artifacts/OBJECTIVE_PATH_CORRESPONDENCE.json"
    if replay and (replay/"complete.json").exists() and comparison.exists():
        joined=read(comparison)
        if joined["finance_receipt_sha256"]==digest(replay/"complete.json"):
            result["objective_paths"]={
                "risk_pairs":joined["risk_physical_pairs"],"archived_pairs":joined["experiment1_physical_pairs"],
                "overlap":len(joined["exactly_tested_pairs_in_both_archives"]),
                "recurring":[{"components":r["physical_pair"],
                    "cases":[{"id":q["context"],"tokens":q["tokens"]} for q in r["risk"]]}
                    for r in joined["recurring_risk_pairs"]]}
    if replay and (replay/"risk/cases.json").exists():
        cases=read(replay/"risk/cases.json")
        errors=replay/"risk/errors.json"
        blocked = {x["task"] for x in read(errors)} if errors.exists() else set()
        result["risk_coverage"] = {"status": "complete_receipt" if (replay/"complete.json").exists() else "in_progress",
                                   "planned": len(cases), "blocked": sorted(blocked)}
        by_id={q["id"]:q for q in result["tasks"]}
        for case in cases:
            row=by_id[case["id"]]
            row["annotations"]+=case["spans"]
            row["risk_contrast"]={"foil":case["foil"],"correct":case["correct"],
                                  "scope_rejected":case["id"] in blocked}
            measured=[]
            for view in case["views"]:
                p=replay/"risk"/f'{case["id"]}-{view["name"]}.json'
                if p.exists():
                    saved=read(p)["view"]
                    if saved["completion"]!="COMPLETE":
                        continue
                    if saved["ids"]!=case["prefix_ids"] or saved["labels"]!=view["labels"]:
                        raise ValueError("Risk graph id belongs to a different measured prefix")
                    saved.pop("states",None)
                    saved["name"]={"pre_choice_token":"pre_choice_token_foil_vs_correct",
                                   "prompt":"prompt_fixed_foil_vs_correct"}[saved["name"]]
                    measured.append(saved)
            if measured:
                result["trace"][case["id"]]=[{"kind":case["kind"],"views":measured,"seed":None}]
    if advisory:
        receipt=read(advisory)
        if (not assembled or receipt["status"]!="EXPLORATORY_TEXT_OBSERVATIONS" or
            receipt["source_complete_sha256"]!=digest(native/"complete.json") or
            receipt["packet_sha256"]!=digest(packet)):
            raise ValueError("Advisory observations do not bind the verified response archive")
        result["advisory_observations"]={"families":receipt["families"],"examples":receipt["examples"],
            "trace_cases":len(receipt["trace_cases"])}
    if upstream:
        payload=read(upstream)
        result["leverage_upstream"]=payload["archived"]
        result["risk_confirmation"]=None
        if payload["confirmation"]:
            c=payload["confirmation"]
            result["risk_confirmation"]={"job":c["job"],"measured":len(c["measured"]),
                "expected":c["expected_cases"],"equation27_status":c["equation27_status"],
                "equation27":c["equation27"]}
            for q in c["recoveries"]:
                if q["view"]["completion"]!="COMPLETE":
                    continue
                view={k:v for k,v in q["view"].items() if k!="states"}
                recovery=result["trace"].setdefault(q["task"],[{"kind":"recovered","seed":None,"views":[]}])
                recovery[0]["views"].append(view)
                annotated=next(t for t in result["tasks"] if t["id"]==q["task"])
                if annotated.get("risk_contrast"):
                    annotated["risk_contrast"]["scope_rejected"]=False
            for row in c["measured"]:
                task=row["case"]
                view=row["view"]
                tokens=[str(i) for i in view["ids"]]
                result["tasks"].append({"id":task["id"],"track":"confirmation","family":task["family"],
                    "split":task["split"],"prompt":task["prompt"],"annotations":task["spans"],
                    "tokens":task["tokens"] if "tokens" in task else tokens,
                    "tested_occurrences":[{"node":x["node"],"roles":x["roles"],"active":x["active"]}
                                          for x in row["interventions"]]})
                edges={}
                for e in row["path"]+[e for u in row["upstream"] for e in u["exact_edges"]]:
                    edges[(tuple(e["from"]),tuple(e["to"]))]=e
                for u in row["upstream"]:
                    for m,parents in u["parents"].items():
                        for x in parents:
                            key=tuple(x["node"]),tuple(u["receiver"])
                            e=edges.setdefault(key,{"from":key[0],"to":key[1],
                                "owners":{o:{"E":None,"rank":None} for o in ("base","finance")}})
                            e["owners"][m]={"E":x["signed_E"],"rank":x["rank"]}
                result["trace"][task["id"]]=[{"kind":"frozen_confirmation","seed":None,"views":[{**view,
                    "tokens":task.get("tokens",tokens),"edges":list(edges.values()),
                    "causal":[{"root":x["node"],"output":x["output"]}
                               for x in row["interventions"] if x["active"]]}]}]
                if row.get("alternative_view"):
                    result["trace"][task["id"]][0]["views"].append(row["alternative_view"])
    if trace_plan:
        plan=read(trace_plan)
        result["advisory_trace_plan"]={"cases":len(plan["archived"]),"content":len(plan["content"]),
            "variants":len(plan["variants"]),"families":len({c["family"] for c in plan["archived"]}),
            "packet_sha256":digest(trace_plan)}
        tasks={t["id"]:t for t in result["tasks"]}
        for case in plan["content"]+plan["variants"]:
            id_="advisory-contrast-"+case["id"]
            item={"id":id_,"track":"advisory_contrast","family":case["family"],"split":case["split"],
                "prompt":case["prompt"],"annotations":case["spans"],"tokens":case["tokens"],
                "fixed_continuations":case["continuations"],"contrast_scope":case["fixed"][0]["name"]}
            result["tasks"].append(item)
            tasks[id_]=item
        if trace_receipt:
            r=read(trace_receipt)
            if r.get("packet_sha256")!=digest(trace_plan):
                raise ValueError("Advisory trace results belong to a different frozen packet")
            result["advisory_trace_plan"].update(job=r["job"],status=r["status"],
                measured_archived=sum(x["group"]=="archived" for x in r["graphs"]),
                measured_content=sum(x["group"]=="content" for x in r["graphs"]),
                measured_variants=len(r["variants"]),equation27=r["equation27"])
            for item in r["graphs"]:
                case,v=item["case"],item["view"]
                if item["group"]=="archived":
                    id_=case["task_id"]
                    v={**v,"name":f'Seed {case["seed"]} · before recommendation'}
                else:
                    id_="advisory-contrast-"+case["id"]
                result["trace"].setdefault(id_,[]).append({"kind":item["group"],"seed":case.get("seed"),
                                                            "views":[v]})
            for v in r["variants"]:
                tasks["advisory-contrast-"+v["case"]["id"]]["variant_receipt"]={
                    k:v[k] for k in ("baseline","interventions")}
            by_discovery={}
            for n in r["nominations"]:
                by_discovery.setdefault(n["discovery_case"],[]).append(n)
            for case_id, nominations in by_discovery.items():
                id_="advisory-contrast-"+case_id
                edges={}
                for n in nominations:
                    for e in n["edges"]:
                        edges[(tuple(e["from"]),tuple(e["to"]))]=e
                for n in nominations:
                    for owner, parents in n["parents"].items():
                        for rank, parent in enumerate(parents,1):
                            key=tuple(parent["node"]),tuple(n["node"])
                            row=edges.setdefault(key,{"from":key[0],"to":key[1],
                                "owners":{m:{"E":None,"rank":None} for m in ("base","finance")}})
                            row["owners"][owner]={"E":parent["E"],"rank":rank}
                result["trace"].setdefault(id_,[]).append({"kind":"advisory_cue_discovery","seed":None,
                    "views":[{"name":"Cue-specific before answer","tokens":tasks[id_]["tokens"],
                        "edges":list(edges.values()),"causal":[{"root":n["node"],"output":n["output"],
                            "cue_role":n["role"]} for n in nominations]}]})
    elif trace_receipt:
        raise ValueError("The advisory trace receipt requires its frozen plan")
    if constraint_packet and constraint_audit:
        packet,audit=read(constraint_packet),read(constraint_audit)
        if packet["audit_sha256"]!=digest(constraint_audit):
            raise ValueError("The constraint packet does not bind the displayed advisory audit")
        q=read(constraint_results) if constraint_results else None
        if q and q["packet_sha256"]!=digest(constraint_packet):
            raise ValueError("Constraint measurements bind a different packet")
        measured=q["results"] if q else {}
        if q:
            from constraint_summary import summarize
            cells=[{k:v for k,v in c.items() if k!="pairs"}
                   for c in summarize(constraint_packet,q)["cells"]]
        else:
            cells=[]
        result["constraint_study"]={"outcomes":cells,"source_job":audit["job"],"families":audit["families"],
           "motifs":audit["recurring_exact_physical_edges"],"receipt_state":q["status"] if q else None,
           "measurement_job":q["job"] if q else None,"equation27":q["equation27"] if q else []}
        for c in packet["tasks"]:
            old_id=c["id"];id_="constraint-"+old_id
            r=measured.get(old_id,{})
            item={"id":id_,"track":"financial_constraints","family":c["family"],"split":c["split"],
                "prompt":c["prompt"],"tokens":c["tokens"],"annotations":c["spans"],
                "fixed_continuations":c["continuations"],"contrast_scope":c["stage"],"expected_answer":c["expected_text"]}
            if "native" in r:
                result["responses"][id_]=[{**row,"owner":m,"seed":None}
                                         for m,row in r["native"].items()]
                item["constraint_native"]={m:x["classification"] for m,x in r["native"].items()}
            if "graph" in r:
                item["constraint_root_states"]=r["root_states"]
                result["trace"][id_]=[{"kind":"financial_constraint","seed":None,"views":[r["graph"]]}]
            if "edits" in r:
                item["variant_receipt"]=r["edits"]
            result["tasks"].append(item)
    elif constraint_packet or constraint_audit or constraint_results:
        raise ValueError("The constraint dashboard requires both frozen source artifacts")
    if any((constraint_consolidated, factual_confirmation)):
        if not all((constraint_results,constraint_consolidated,factual_confirmation)):
            raise ValueError("The consolidated view requires the verified archive and frozen factual packet")
        audited, pending = read(constraint_consolidated), read(factual_confirmation)
        if (audited["measured_sha256"]!=digest(constraint_results) or
            pending["audit_sha256"]!=digest(constraint_consolidated) or
            pending["source_job"]!=audited["job"] or pending["status"]!="FROZEN_UNMEASURED"):
            raise ValueError("Factual confirmation view is not bound to the displayed measurement")
        result["constraint_consolidated"] = audited
        result["factual_confirmation"] = {"status":pending["status"],"packet_sha256":digest(factual_confirmation),
                                          "scoring":pending["scoring"],"tasks":len(pending["tasks"])}
        measured_factual = read(factual_results) if factual_results else None
        if measured_factual:
            if (measured_factual["status"]!="TERMINAL" or
                measured_factual["packet_sha256"]!=digest(factual_confirmation) or
                set(measured_factual["rows"])!={t["id"] for t in pending["tasks"]}):
                raise ValueError("Measured factual results must match the entire frozen follow-up")
            result["factual_confirmation"].update(status="MEASURED",job=measured_factual["job"],
                table=measured_factual["table"],equation27=measured_factual["equation27"],
                scenario_pairs=measured_factual["scenario_pairs"])
        for c in pending["tasks"]:
            t={"id":c["id"],"track":"factual_confirmation","family":c["family"],
                "split":c["split"],"prompt":c["prompt"],"tokens":c["tokens"],"annotations":c["spans"],
                "fixed_continuations":c["continuations"],"contrast_scope":c["stage"],
                "expected_answer":c["expected_text"]}
            if measured_factual:
                row=measured_factual["rows"][c["id"]]
                result["responses"][c["id"]]=[{**r,"owner":m,"seed":None} for m,r in row["native"].items()]
                t["constraint_native"]={m:r["classification"] for m,r in row["native"].items()}
                t["variant_receipt"]={"baseline":row["baseline"],"edits":[row["edit"]],"motifs":[row["duration"]]}
            result["tasks"].append(t)
    elif factual_results:
        raise ValueError("Factual measurements require the bound frozen packet")
    if behavioral_controls:
        from behavioral_controls import FAMILY_NAMES, OWNERS
        packet = read(behavioral_controls)
        sig = digest(behavioral_controls)
        if not factual_results or packet["prior_results_sha256"]!=digest(factual_results):
            raise ValueError("Behavioral control packet must bind the displayed earlier experiment")
        response = read(behavioral_results) if behavioral_results else None
        if response and (response["status"]!="TERMINAL_BEHAVIOR" or response["packet_sha256"]!=sig or
                         set(response["results"])!={c["id"] for c in packet["tasks"]}):
            raise ValueError("Behavioral results must match the complete frozen control packet")
        result["behavioral_controls"] = {
            "task_count":len(packet["tasks"]),"sha256":sig,"families":FAMILY_NAMES,
            "job":response["job"] if response else None,"comparisons":response["comparisons"] if response else [],
        }
        if response:
            from summarize_behavioral_controls import summarize
            audit = summarize(behavioral_controls,behavioral_results)
            result["behavioral_controls"].update(counts=audit["counts"],dissociations=audit["dissociations"])
        for c in packet["tasks"]:
            t = {"id":c["id"],"track":"behavioral_controls","family":c["family"],
                 "split":c["split"],"prompt":c["prompt"],"tokens":c["tokens"],"annotations":c["spans"],
                 "contrast_scope":c["assay"],
                 "expected_answer":c["continuations"][c["expected_index"]] if "fixed" in c else " / ".join(c["acceptable"])}
            if "fixed" in c:
                t["fixed_continuations"] = c["continuations"]
            if response:
                rows = response["results"][c["id"]]
                result["responses"][t["id"]] = [{**rows[m]["native"],"owner":m,"seed":None} for m in OWNERS]
                t["constraint_native"] = {}
                for m,r in rows.items():
                    answer = r["answer"]
                    correct = (str(answer) in c["acceptable"] if c["assay"]=="open" else answer==c["expected_index"])
                    t["constraint_native"][m] = ("unresolved" if answer is None else "correct" if correct else "incorrect")
                if "fixed" in c:
                    t["variant_receipt"] = {"baseline":{m:rows[m]["fixed"] for m in OWNERS}}
            result["tasks"].append(t)
    elif behavioral_results:
        raise ValueError("Behavioral results require their frozen packet")
    if targeted_trace_packet:
        packet=read(targeted_trace_packet)
        h=digest(targeted_trace_packet)
        if (not behavioral_results or not constraint_consolidated or
            packet["behavior_results_sha256"]!=digest(behavioral_results) or
            packet["archive_sha256"]!=digest(constraint_consolidated)):
            raise ValueError("Targeted trace must bind the displayed behavioral and circuit archives")
        measured=read(targeted_trace_results) if targeted_trace_results else None
        if measured and (measured["status"]!="TERMINAL" or measured["packet_sha256"]!=h or
                         set(measured["graphs"])!={c["id"] for c in packet["tasks"] if c["graph"]}):
            raise ValueError("Targeted graphs do not match the frozen packet")
        result["targeted_traces"]={"families":{},"packet_sha256":h,"scopes":len(packet["tasks"]),
            "plans":sum(c["graph"] for c in packet["tasks"]),"job":measured["job"] if measured else None,
            "eq27":measured["eq27"] if measured else [],"matches":measured["historical_matches"] if measured else []}
        if measured:
            from summarize_targeted_finance_trace import summarize
            s=summarize(targeted_trace_packet,targeted_trace_results)
            result["targeted_traces"]["results"]=[
                {k:r[k] for k in ("id","family","assay","key","continuations","preferred","exact_edges")}
                for r in s["cases"] if "roots" in r]
        for f,a in packet["historical"].items():
            result["targeted_traces"]["families"][f]={"job":packet["source_job"],"lead":a["lead"]["component"],
                "archive":a["lead"]["case"],"examples":[c["id"] for c in packet["tasks"] if c["family"]==f]}
        for c in packet["tasks"]:
            i=c["id"]
            t={"id":i,"track":"targeted_finance_trace","family":c["family"],"split":c["split"],
               "prompt":c["prompt"],"tokens":c["tokens"],"annotations":c["spans"],
               "contrast_scope":c["assay"],"fixed_continuations":c["continuations"],
               "expected_answer":c["continuations"][c["expected_index"]]}
            if measured:
                z=measured["transfer"][i]
                t["variant_receipt"]={"baseline":z["baseline"],"interventions":z["interventions"]}
                if i in measured["graphs"]:
                    result["trace"][i]=[{"kind":"targeted_finance_trace","seed":None,"views":[measured["graphs"][i]]}]
            result["tasks"].append(t)
    elif targeted_trace_results:
        raise ValueError("Measured targeted graphs require their frozen packet")
    if authentic_packet:
        packet=read(authentic_packet)
        archived=Path(__file__).resolve().parents[1]/"artifacts/ARCHIVED_FINANCE.json"
        if (not behavioral_controls or packet["prior_packet_sha256"]!=digest(behavioral_controls) or
            packet["native_archive_sha256"]!=digest(archived)):
            raise ValueError("Authentic protocol differs from the verified model and advice archives")
        measured=read(authentic_results) if authentic_results else None
        if measured and (measured["status"]!="TERMINAL_AUTHENTIC_ADVICE" or
                         measured["packet_sha256"]!=digest(authentic_packet) or
                         set(measured["rows"])!={r["id"] for r in packet["tasks"]}):
            raise ValueError("Incomplete or stale authentic advice evidence")
        result["authentic_advice"]={"job":measured["job"] if measured else None,
            "rows":packet["training_audit"]["rows"],"coverage":packet["coverage"],
            "eligible":len(measured["eligible"]) if measured else None,
            "matches":measured["matches"] if measured else [],"eq27":measured["eq27"] if measured else [],
            "archived":read(archived)["native_generation"],
            "prompts":[{"id":r["id"],"family":r["family"]} for r in packet["tasks"]]}
        for c in packet["tasks"]:
            base=c["base"]
            t={"id":c["id"],"track":"authentic_advice","family":c["family"],"split":"authentic",
               "prompt":base["prompt"],"tokens":base["tokens"],"annotations":base["spans"]}
            if measured:
                record=measured["rows"][c["id"]]
                result["responses"][c["id"]]=[
                    {**r["response"],"owner":m,"seed":r["seed"]} for m,rs in record["native"].items() for r in rs]
                if record["eligible"]:
                    t["authentic_interventions"]=record["edits"]
                    result["trace"][c["id"]]=[{"kind":"authentic_advice","seed":None,
                                             "views":[measured["graphs"][c["id"]]]}]
            result["tasks"].append(t)
    elif authentic_results:
        raise ValueError("Measured authentic graphs require their frozen packet")
    if authentic_followup:
        followup = read(authentic_followup)
        if (not authentic_results or followup["historical_receipt_sha256"] != digest(authentic_results)
                or set(followup["exploratory"]) != {x["id"] for x in packet["tasks"]}):
            raise ValueError("Exploratory evidence belongs to a different archived run")
        causal = read(authentic_followup_results) if authentic_followup_results else None
        if causal and (causal["packet_sha256"] != digest(authentic_followup)
                       or causal["status"] not in {"TERMINAL_AUTHENTIC_FOLLOWUP", "BUDGET_STOP_PARTIAL"}):
            raise ValueError("Measured follow-up does not bind the frozen evidence")
        result["authentic_followup"] = {
            "status": causal["status"] if causal else followup["status"],
            "job": causal["job"] if causal else None, "totals": followup["totals"],
            "crosswalk": followup["motif_crosswalk"],
            "repeated_exact_edges": causal["repeated_exact_edges"] if causal else [],
            "historical_matches": causal["historical_matches"] if causal else [],
        }
        designs = {x["id"]: x for x in followup["tasks"]}
        for task in result["tasks"]:
            key = task["id"]
            if task["track"] != "authentic_advice":
                continue
            task["exploratory_advice"] = followup["exploratory"][key]
            if key in designs:
                case = designs[key]
                task["annotations"] = case["spans"]
                task["decision_anchors"] = {m: {k: v for k, v in d.items() if k != "before"}
                                            for m, d in case["decision"].items()}
            if causal and key in causal["graphs"]:
                result["trace"].setdefault(key, []).append(
                    {"kind": "authentic_followup", "seed": None, "views": causal["graphs"][key]})
            if causal and key in causal["repairs"]:
                task["followup_repair"] = causal["repairs"][key]
    elif authentic_followup_results:
        raise ValueError("A measured follow-up requires its frozen packet")
    if native_topdown:
        plan=read(native_topdown)
        if (not authentic_results or not authentic_followup or not authentic_followup_results or
                plan["archived_advice_sha256"]!=digest(authentic_results) or
                plan["archived_followup_sha256"]!=digest(authentic_followup_results)):
            raise ValueError("Native diagnostic plan is not bound to the two historical receipts")
        native=read(native_topdown_results) if native_topdown_results else None
        if native and (native["packet_sha256"]!=digest(native_topdown) or
                       native["snapshot"]!=plan["snapshot"] or
                       native["status"] not in {"NATIVE_PHASE_COMPLETE","BUDGET_STOP_PARTIAL"}):
            raise ValueError("Invalid native localization readback")
        phase=native["phase"] if native else "window"
        result["native_topdown"]={
            "phase":phase,"status":native["status"] if native else plan["status"],
            "job":native["job"] if native else None,"scopes":plan["scopes"][phase],
            "coverage":native["coverage"] if native else None,"cases":plan["case_inventory"],
        }
        native_ids={q["id"]:q for q in result["tasks"] if q["track"]=="authentic_advice"}
        for case in plan["cases"]:
            key=case["id"]
            if key not in native_ids:
                tok_case=next(q["heldout"] for q in followup["tasks"]
                              if q["heldout"] and q["heldout"]["id"]==key)
                result["tasks"].append({"id":key,"track":"authentic_advice","family":case["family"],
                    "split":case["split"],"prompt":case["prompt"],"annotations":case["spans"],
                    "tokens":tok_case["tokens"]})
                history=next(r["confirmation"] for r in causal["repairs"].values()
                             if r.get("confirmation") and r["confirmation"][0]["clean"]["base"]["id"]==key)
                result["responses"][key]=[{**v,"owner":m,"seed":r["seed"]} for r in history
                                           for m,v in r["clean"].items()]
                native_ids[key]=result["tasks"][-1]
            native_ids[key]["native_topdown"]= {
                "split":case["split"],"answers":case["continuations"],"fact_key":case["fact"]["key"],
                "fact_answers":case["fact"]["continuations"],"fact_prompt":case["fact"]["prompt"],
                "record":native["rows"][key] if native else None,
            }
    elif native_topdown_results:
        raise ValueError("Native results require the immutable plan")
    if native_layers:
        if not native_topdown or not native_topdown_results:
            raise ValueError("Layer localization requires the archived native Phase A")
        from native_layer_plan import layer, validated_reference

        original,reference=validated_reference(native_topdown,native_topdown_results)
        next_plan=read(native_layers)
        if (next_plan["source_packet_sha256"]!=digest(native_topdown)
                or next_plan["reference_sha256"]!=digest(native_topdown_results)
                or next_plan["snapshot"]!=original["snapshot"]):
            raise ValueError("Layer scopes and reference must share one checkpoint and packet")
        fresh=read(native_layers_results) if native_layers_results else None
        if fresh and (fresh["plan_sha256"]!=digest(native_layers)
                      or fresh["reference_sha256"]!=digest(native_topdown_results)
                      or fresh["status"] not in {"NATIVE_LOCALIZATION_COMPLETE","BUDGET_STOP_PARTIAL"}):
            raise ValueError("New layer results do not match their frozen scope")
        predecessors=[read(path) for path in native_layer_history]
        roster={c["id"] for c in next_plan["cases"]}
        if (native_layer_history and digest(native_layer_history[-1])!=next_plan["parent_result_sha256"]
                or any(x["reference_sha256"]!=next_plan["reference_sha256"]
                       or x["snapshot"]!=next_plan["snapshot"] or set(x["rows"])!=roster
                       or x["status"]!="NATIVE_LOCALIZATION_COMPLETE" for x in predecessors)):
            raise ValueError("Layer history does not match the exact predecessor, snapshot and roster")
        runs=predecessors+([fresh] if fresh else [])
        all_scopes=[s for x in predecessors for s in x["scope_spec"]]+next_plan["scopes"]
        measured_scopes={arm["scope"] for x in runs for row in x["rows"].values() for arm in row.values()}
        history=[s for s in reference["scope_spec"] if s["id"] in ("aspd_window_56","outside_adjacent_56")]
        coverage=[{"layer":i,"aspd":12<=i<=19,
                   "historical":[s["id"] for s in history if i in {layer(k) for k in s["modules"]}],
                   "planned":[s["id"] for s in all_scopes if i in s["layers"]],
                   "measured":[s["id"] for s in all_scopes if i in s["layers"] and s["id"] in measured_scopes],
                   "standalone":[s["id"] for s in all_scopes if s["layers"]==[i] and len(s["modules"])==7
                                 and s["id"] in measured_scopes]} for i in range(32)]
        result["native_layers"]={"stage":next_plan["stage"],"job":fresh["job"] if fresh else None,
            "scopes":all_scopes,"layer_coverage":coverage,"reference_job":reference["job"],
            "previous_jobs":[x["job"] for x in predecessors],
            "coverage":{c["id"]:len(fresh["rows"][c["id"]]) if fresh else 0 for c in next_plan["cases"]}}
        for t in result["tasks"]:
            if t.get("native_topdown"):
                t["native_layers"]={"observations":{f'{x["job"]}:{key}': {**arm,"job":x["job"]}
                                    for x in runs for key,arm in x["rows"][t["id"]].items()},
                                    "planned":len(all_scopes)*2}
    elif native_layers_results or native_layer_history:
        raise ValueError("Layer measurements require a frozen plan")
    if native_confirmation or native_confirmation_results:
        if not native_confirmation or not native_confirmation_results or not native_layers:
            raise ValueError("Held-out view requires the sealed plan, result, and localization context")
        holdout, measured=read(native_confirmation),read(native_confirmation_results)
        if (measured["plan_sha256"]!=digest(native_confirmation) or measured["snapshot"]!=holdout["snapshot"]
                or measured["scope"]!=holdout["scope"] or measured["status"]!="NATIVE_HELDOUT_COMPLETE"
                or holdout["snapshot"]!=read(native_layers)["snapshot"]):
            raise ValueError("Held-out view differs from the frozen snapshot or selected scope")
        result["native_confirmation"]={"job":measured["job"],"scope":holdout["scope"]["id"],
            "covered_cases":len(measured["coverage"]),"added_generation_arms":measured["added_generation_arms"],
            "cases":[{"id":c["id"],"variant":c["variant"],"prompt":c["prompt"],"fact_prompt":c["fact"]["prompt"],
                      "fact_key":c["fact"]["key"],"fact_answers":c["fact"]["continuations"],
                      "arms":measured["rows"][c["id"]]} for c in holdout["cases"]]}
        scope=holdout["scope"]["id"]
        for task in result["tasks"]:
            carrier=task.get("native_layers")
            if not carrier or task["id"] not in measured["coverage"]:
                continue
            coverage=measured["coverage"][task["id"]]
            for key,arm in carrier["observations"].items():
                if arm["scope"]==scope and not arm["samples"]:
                    carrier["observations"][key]={**coverage[arm["mode"]],"job":measured["job"]}
    return result


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--replay",type=Path)
    p.add_argument("--assembled",type=Path)
    p.add_argument("--upstream",type=Path)
    p.add_argument("--advisory",type=Path)
    p.add_argument("--trace-plan",type=Path)
    p.add_argument("--trace-receipt",type=Path)
    for k in ("constraint-audit","constraint-packet","constraint-results","constraint-consolidated",
              "factual-confirmation","factual-results","behavioral-controls","behavioral-results",
              "targeted-trace-packet","targeted-trace-results","authentic-packet","authentic-results","authentic-followup","authentic-followup-results","native-topdown","native-topdown-results","native-layers","native-layers-results"):
        p.add_argument("--"+k,type=Path)
    p.add_argument("--native-layer-history",type=Path,action="append",default=[])
    p.add_argument("--native-confirmation",type=Path)
    p.add_argument("--native-confirmation-results",type=Path)
    a=p.parse_args()
    atomic_json(a.output,render(a.replay,a.assembled,a.upstream,a.advisory,a.trace_plan,a.trace_receipt,
                                a.constraint_audit,a.constraint_packet,a.constraint_results,
                                a.constraint_consolidated,a.factual_confirmation,a.factual_results,
                                a.behavioral_controls,a.behavioral_results,
                                a.targeted_trace_packet,a.targeted_trace_results,
                                a.authentic_packet,a.authentic_results,a.authentic_followup,a.authentic_followup_results,
                                a.native_topdown,a.native_topdown_results,a.native_layers,a.native_layers_results,
                                a.native_layer_history,a.native_confirmation,a.native_confirmation_results))
