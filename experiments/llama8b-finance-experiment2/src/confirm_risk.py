"""Confirm frozen risk contrasts using original ASPD tracing, edits and Equation 27."""
import argparse
from pathlib import Path
from types import SimpleNamespace
import os
import time

import torch
from aspd.multimodel.llama_four.settings import atomic_json
from audit_task import RUN, SNAPSHOT
from component_circuit import user_content_positions
from confirm_risk_packet import KEY, OWNERS, PATH
from discovery_core import probe_scores, top
from freeze_tasks import digest, read
from gpu_task import Experiment
from operator_scan import counts
from phase1 import native_parity
from semantic_eval import unchanged
from trace_experiment1 import output_probe, ranked_parents, trace
from wide_component_graph import exact_edge

ALL = (KEY,*PATH)
SITES = {site for site,_ in ALL}


def check_approval(packet_path, archive, approval_path):
    packet,approval = read(packet_path),read(approval_path)
    if (packet["status"]!="FROZEN_BEFORE_GPU" or
        packet["source_receipt_sha256"]!=digest(archive/"complete.json") or
        packet["weight_hashes"]!=read(archive/"complete.json")["native_hashes_after"] or
        approval.get("decision")!="APPROVED" or approval.get("protocol")!=packet["protocol"] or
        not approval.get("authorized_by") or approval.get("walltime_minutes")!=30 or
        approval.get("packet_sha256")!=digest(packet_path)):
        raise ValueError("Missing authorization or invalid archive identity for these exact confirmation cases")
    return packet


def sign_positions(case):
    return next(s["positions"] for s in case["spans"] if s["concept"]=="loss_or_gain")


def probe_specs(cases):
    rows = []
    for c in cases:
        if not c["order"]:
            if c["variant"]!="open_unlevered":
                rows.append({"id":c["id"],"concept":c["family"]+":negative_vs_positive_change",
                    "condition":"P" if c["result_sign"]=="-" else "N",
                    "anchors":{"occurrence":sign_positions(c)[:1]}})
            if c["family"]=="leverage" and c["variant"] in ("open","open_unlevered"):
                rows.append({"id":c["id"],"concept":"open_levered_vs_unlevered_same_asset_move",
                    "condition":"P" if c["variant"]=="open" else "N",
                    "anchors":{"occurrence":sign_positions(c)[:1]}})
            continue
        p = c["path_targets"]
        def add(concept, positive, negative):
            for arm,t in (("P",positive),("N",negative)):
                rows.append({"id":c["id"],"concept":concept,"condition":arm,"anchors":{"occurrence":t}})
        if c["variant"] in ("off_B","off_B_reordered"):
            add(c["family"]+":label_B_vs_C",p["label_B"],p["label_C"])
            add(c["family"]+":second_vs_third_slot",p["slot_2_label"],p["slot_3_label"])
        if c["variant"] in ("off_B","foil_B","correct_B"):
            add(c["family"]+":foil_vs_correct_end",p["foil_last"],p["correct_last"])
    return rows


def targeted_reads(exp, case, g, v, positions):
    result = {m:{s:{t:{} for t in positions} for s in sorted(SITES)} for m in OWNERS}
    for m in OWNERS:
        for s,i in ALL:
            for t in positions:
                if g[exp.sites[s]["bank"]][t,i]:
                    result[m][s][t][i] = (exp.state(m,(s,i,t),g,v)["e"],None)
    return result


def collect_probes(spec, receipts, sites):
    only = {(m,s,r["concept"],a):{i}
            for r in spec for a in r["anchors"] for m in OWNERS for s,i in ALL}
    sources = {c["id"]:c for c in receipts}
    if any(r["id"] not in sources for r in spec):
        raise ValueError("Do not compute confirmation scores on an incomplete frozen inventory")
    restored = {c["id"]:{m:{s:{int(t):{int(i):v for i,v in x.items()} for t,x in by.items()}
                   for s,by in z.items()} for m,z in c["probe_reads"].items()} for c in receipts}
    return list(probe_scores(spec,restored,{s:sites[s] for s in sorted(SITES)},only))


def edge(exp, src, dst, ids, g, v, raw, ranked):
    out = {"from":src,"to":dst,"owners":{m:{"E":raw[m].get(src,0.),
           "rank":ranked[m].index(src)+1 if src in ranked[m] else None} for m in OWNERS}}
    out["exact_total_dependency"] = exact_edge(out,exp.models,ids,v,g,exp.sites,exp.factors,exp.device)
    return out


def upstream(exp, case, dst, ids, positions, g, v, coeff):
    raw, ranked = ranked_parents(exp,dst,ids,positions,g,coeff)
    edges = []
    parents = {
        m:[{"node":n,"signed_E":raw[m][n],"rank":i+1} for i,n in enumerate(ranked[m])]
        for m in OWNERS}
    cues = set(case["cue_tokens"])
    cue_parents = {m:top({n:e for n,e in raw[m].items() if n[2] in cues},2) for m in OWNERS}
    best = dict.fromkeys(n for m in OWNERS for n in [*ranked[m][:1],*cue_parents[m]])
    for src in best:
        edges.append(edge(exp,src,dst,ids,g,v,raw,ranked))
    return {"receiver":dst,"parents":parents,"cue_parents":cue_parents,"exact_edges":edges}


def run_case(exp, case, rows):
    view = case["views"][0]
    ids = view["ids"]
    positions = user_content_positions(exp.tokens,ids)
    g,v = exp.context(ids,positions)
    requested = sorted({t for r in rows for ts in r["anchors"].values() for t in ts})
    receipts = {"id":case["id"],"view":view,"probe_reads":targeted_reads(exp,case,g,v,requested),
                "interventions":[],"upstream":[],"path":[]}
    # Exact edits are limited to frozen reference locations, where active.
    # The open format probes all mapped risk cues. For each MC variant, test
    # correctness-linked and foil-linked option endings and printed B and C.
    plan = {}
    if case["family"] in ("leverage","nonfinancial"):
        for role, anchors in case["key_targets"].items():
            for t in anchors:
                plan.setdefault((*KEY,t),[]).append(role)
        if "loss_or_gain" in case["key_targets"]:
            plan.setdefault((*KEY,sign_positions(case)[0]),[]).append("result_sign_cue")
    for site,i in PATH:
        for role,anchors in case["path_targets"].items():
            for t in anchors:
                plan.setdefault((site,i,t),[]).append(role)
    for n,roles in plan.items():
        active = bool(g[exp.sites[n[0]]["bank"]][n[2],n[1]])
        record = {"node":n,"roles":roles,"active":active,"output":None}
        if active:
            record["output"] = output_probe(exp,view,[n],g,case)
            record["coefficients"] = {m:exp.state(m,n,g,v)["e"] for m in OWNERS}
        receipts["interventions"].append(record)
    trace_positions = set()
    if case["family"]=="leverage" and case["variant"] in ("off_B","open","open_flipped","open_unlevered"):
        trace_positions.update(case["key_targets"].get("foil_last",[]))
        trace_positions.update(case["key_targets"].get("loss_or_gain",[]))
        if "loss_or_gain" in case["key_targets"]:
            trace_positions.add(sign_positions(case)[0])
    pairs_at = set()
    if case["variant"] in ("off_B","off_B_reordered","foil_B","open","open_flipped","open_unlevered"):
        for role in ("label_B","label_C","slot_2_label","slot_3_label","correct_last","foil_last","loss_or_gain"):
            for t in case["path_targets"].get(role,[]):
                if g[exp.sites[PATH[1][0]]["bank"]][t,PATH[1][1]]:
                    pairs_at.add(t)
    by = None
    if trace_positions or pairs_at:
        by = exp.coefficient_rows(g,v)
    for t in sorted(trace_positions):
        if g[exp.sites[KEY[0]]["bank"]][t,KEY[1]]:
            parent=upstream(exp,case,(*KEY,t),ids,positions,g,v,by)
            receipts["upstream"].append(parent)
            if case["variant"]=="open":
                outer = dict.fromkeys(tuple(parent["parents"][m][0]["node"]) for m in OWNERS if parent["parents"][m])
                for n in outer:
                    receipts["upstream"].append(upstream(exp,case,n,ids,positions,g,v,by))
    for t in sorted(pairs_at):
        for a,b in zip(PATH,PATH[1:]):
            src,dst = (*a,t),(*b,t)
            if g[exp.sites[a[0]]["bank"]][t,a[1]] and g[exp.sites[b[0]]["bank"]][t,b[1]]:
                raw, ranked = ranked_parents(exp,dst,ids,positions,g,by)
                receipts["path"].append(edge(exp,src,dst,ids,g,v,raw,ranked))
    return receipts


def run(a):
    started = time.monotonic()
    packet = check_approval(a.packet,a.archive,a.approval)
    if not os.environ.get("SLURM_JOB_ID") or torch.cuda.device_count()!=1 or "B200" not in torch.cuda.get_device_name(0):
        raise ValueError("Expected one authorized B200 allocation")
    a.out.mkdir(mode=0o700)
    (a.out/"recovered").mkdir()
    (a.out/"confirm").mkdir()
    exp = Experiment(SimpleNamespace())
    if unchanged(exp.models,RUN)!=packet["weight_hashes"]:
        raise ValueError("Frozen native owners differ from the original evaluation")
    parity = native_parity(exp)
    if parity["status"]!="PASS":
        raise ValueError("Pinned native parity failed")
    atomic_json(a.out/"parity.json",parity)
    end = started+25*60
    firing = {b:counts(read(RUN/"run/milestones/sparse-12208.json"),b).tolist() for b in ("pre","mid")}
    recovery = []
    for case in packet["blocked"]:
        for view in case["views"][:1]:
            if time.monotonic()>=end:
                break
            path=a.out/"recovered"/f'{case["id"]}-{view["name"]}.json'
            def save(v):
                atomic_json(path,{"task":case["id"],"contrast":case["kind"],"view":v})
            v=trace(exp,case,view,firing,end,save)
            save(v)
            recovery.append({"id":case["id"],"view":view["name"],"completion":v["completion"]})
            print(f'Recovered {case["id"]}: {v["completion"]}',flush=True)
    frozen_specs = probe_specs(packet["tasks"])
    all_rows = []
    priority = {"open":0,"open_unlevered":1,"open_flipped":2,"off_B":3,"foil_B":4,
                "off_B_reordered":5,"correct_B":6}
    for case in sorted(packet["tasks"],key=lambda c:priority[c["variant"]]):
        if time.monotonic()>=end:
            break
        data = run_case(exp,case,[r for r in frozen_specs if r["id"]==case["id"]])
        atomic_json(a.out/"confirm"/f'{case["id"]}.json',data)
        all_rows.append(data)
        print(f'Confirmation {len(all_rows)}/{len(packet["tasks"])}: {case["id"]}',flush=True)
    eq27 = "PENDING_INCOMPLETE_INVENTORY"
    if len(all_rows)==len(packet["tasks"]):
        atomic_json(a.out/"eq27.json",{"packet_sha256":digest(a.packet),
            "eq27":collect_probes(frozen_specs,all_rows,exp.sites)})
        eq27 = "MEASURED"
    # The prompt view of the archived recovery uses the same user prefix with
    # the existing fixed-continuation implementation. Save it separately.
    for case in packet["blocked"]:
        for view in case["views"][1:]:
            if time.monotonic()>=end:
                break
            path=a.out/"recovered"/f'{case["id"]}-{view["name"]}.json'
            def save_prompt(v):
                atomic_json(path,{"task":case["id"],"contrast":case["kind"],"view":v})
            v=trace(exp,case,view,firing,end,save_prompt)
            save_prompt(v)
            recovery.append({"id":case["id"],"view":view["name"],"completion":v["completion"]})
    # Budget-permitting alternative discovery uses the unchanged open scorer
    # and root nomination without conditioning selection on the candidate IDs.
    alternatives=[]
    for id_ in ("lev-a-open","plain-a-open"):
        if time.monotonic()>=end or not any(q["id"]==id_ for q in all_rows):
            break
        q = next(t for t in packet["tasks"] if t["id"]==id_)
        case = {**q,"spans":[s for s in q["spans"] if set(s["positions"])<=set(q["cue_tokens"])]}
        view=case["views"][0]
        path=a.out/"confirm"/f"{id_}-alternative.json"
        def save_alternative(v):
            atomic_json(path,{"task":id_,"view":v})
        result=trace(exp,case,view,firing,end,save_alternative)
        save_alternative(result)
        alternatives.append({"id":id_,"completion":result["completion"]})
    hashes = unchanged(exp.models,RUN)
    if hashes!=packet["weight_hashes"]:
        raise ValueError("Native weights changed during the confirmation")
    atomic_json(a.out/"complete.json",{"job":os.environ["SLURM_JOB_ID"],"packet_sha256":digest(a.packet),
        "snapshot":SNAPSHOT,"native_hashes":hashes,"recovered":recovery,"alternatives":alternatives,
        "completed_cases":[q["id"] for q in all_rows],"expected_cases":len(packet["tasks"]),"eq27":eq27})


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("packet","archive","approval","out"):
        parser.add_argument(k,type=Path)
    run(parser.parse_args())
