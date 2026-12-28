"""Verify and expose archived upstream edges and future frozen confirmation receipts."""
from argparse import ArgumentParser
from pathlib import Path

from aspd.multimodel.llama_four.settings import atomic_json
from confirm_risk_packet import KEY
from discovery_core import eq27
from freeze_tasks import digest, read
from verify_risk_paths import verify_scope
from verify_trace import verify_output

ARCHIVED_LEVERAGE = "capability-risk_comprehension-06"


def archived(archive):
    view = read(archive/"risk"/f"{ARCHIVED_LEVERAGE}-pre_choice_token.json")["view"]
    spec = next(x for x in read(archive/"risk/cases.json") if x["id"]==ARCHIVED_LEVERAGE)
    verify_scope(view,spec["views"][0])
    root = next(c["root"] for c in view["causal"] if tuple(c["root"][:2])==KEY)
    cue = {t for span in spec["spans"] for t in span["positions"]}
    first = [e for e in view["edges"] if e["to"]==root]
    exact = [e for e in first if "exact_total_dependency" in e]
    second = [e for e in view["edges"] if e["to"] in [j["from"] for j in exact]]
    return {"job":read(archive/"complete.json")["job"],"root":root,"exact_parents":exact,
        "prompt_case":ARCHIVED_LEVERAGE,"incoming_retained_edges":len(first),
        "cue_edges_retained":sum(e["from"][2] in cue for e in first),
        "cue_edges_retained_at_exact_parents":sum(e["from"][2] in cue for e in second),
        "cue_tokens":spec["spans"],"limit":"Selected incoming edges only; other paths may be unmeasured."}


def verify_payload(packet_path, result):
    packet, end = read(packet_path),read(result/"complete.json")
    if (end["packet_sha256"]!=digest(packet_path) or end["native_hashes"]!=packet["weight_hashes"] or
        read(result/"parity.json")["status"]!="PASS" or end["expected_cases"]!=len(packet["tasks"])):
        raise ValueError("Confirmation provenance mismatch")
    cases = {c["id"]:c for c in packet["tasks"]}
    blocked = {c["id"]:c for c in packet["blocked"]}
    selected = end["completed_cases"]
    if len(set(selected))!=len(selected) or not set(selected)<=set(cases):
        raise ValueError("Unexpected or duplicate confirmation case")
    recovered = []
    for r in end["recovered"]:
        case = blocked[r["id"]]
        spec = next(v for v in case["views"] if v["name"]==r["view"])
        q = read(result/"recovered"/f'{r["id"]}-{r["view"]}.json')
        verify_scope(q["view"],spec)
        if q["task"]!=r["id"] or q["view"]["completion"]!=r["completion"]:
            raise ValueError("Recovered case differs from its verified scope receipt")
        recovered.append(q)
    measured = []
    for id_ in selected:
        case = cases[id_]
        q = read(result/"confirm"/f"{id_}.json")
        if q["id"]!=id_ or q["view"]!=case["views"][0]:
            raise ValueError("Confirmed view does not match the frozen case")
        for intervention in q["interventions"]:
            if intervention["active"]:
                verify_output(intervention["output"])
            elif intervention["output"] is not None:
                raise ValueError("Inactive occurrence incorrectly contains an intervention result")
        measured.append({**q,"case":case})
    by_id = {q["id"]:q for q in measured}
    for item in end.get("alternatives",[]):
        id_ = item["id"]
        result_view = read(result/"confirm"/f"{id_}-alternative.json")
        v = result_view["view"]
        verify_scope(v,cases[id_]["views"][0])
        if item["completion"]!=v["completion"] or id_!=result_view["task"]:
            raise ValueError("Alternative trace receipt differs from the verified case")
        if v["completion"]=="COMPLETE":
            by_id[id_]["alternative_view"]={**v,"name":"open_alternative_discovery"}
            by_id[id_]["alternative_view"].pop("states",None)
    probes = []
    if end["eq27"]=="MEASURED":
        if len(selected)!=len(cases):
            raise ValueError("Equation 27 evidence is incomplete")
        q = read(result/"eq27.json")
        if q["packet_sha256"]!=digest(packet_path):
            raise ValueError("Equation 27 is bound to a different packet")
        probes = q["eq27"]
        for p in probes:
            if any(e!=0. for _,_,active,e in p["P"]+p["N"] if not active):
                raise ValueError("Nonzero coefficient at an inactive occurrence")
            if p["score"]!=eq27([x[-1] for x in p["P"]],[x[-1] for x in p["N"]]):
                raise ValueError("Equation 27 readback failed")
    return {"job":end["job"],"expected_cases":len(cases),"recoveries":recovered,"measured":measured,
            "equation27":probes,"equation27_status":end["eq27"]}


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--packet",type=Path)
    p.add_argument("--result",type=Path)
    a=p.parse_args()
    if (a.packet is None)!=(a.result is None):
        raise ValueError("Provide both the frozen packet and completed receipt directory")
    out = {"archived":archived(a.archive),"confirmation":verify_payload(a.packet,a.result) if a.result else None}
    atomic_json(a.output,out)
