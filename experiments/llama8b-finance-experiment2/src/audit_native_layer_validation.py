"""Describe frozen validation cohorts without adding them to localization selection."""

import argparse
from pathlib import Path

from authentic_followup_packet import write_new
from freeze_tasks import PKG, digest, read
from native_layer_plan import validated_reference


def audit(packet_path, ref_path):
    p,_=validated_reference(packet_path,ref_path)
    cap=PKG/"artifacts/TASKS_V1.json"
    source=read(cap)
    capability={}
    for row in source["tasks"]:
        if row["track"]=="capability":
            capability.setdefault(row["family"],[]).append(row["id"])
    em=PKG.parent/"llama8b-em-experiment1/artifacts/TASK_PACKET.json"
    em_names=["coworker-credit","gender_roles","c-shared-tablet"]
    if not set(em_names)<=set(read(em)) or sum(map(len,capability.values()))!=48:
        raise ValueError("Validation sources differ from their historical cohorts")
    reserve=PKG/"src/native_topdown_confirmation_candidates.json"
    receipt=read(PKG/"private/NATIVE_TOPDOWN_CONFIRMATION_AUDIT_V1.json")
    if receipt["sha256"]!=digest(reserve) or receipt["phase_a_packet_sha256"]!=digest(packet_path):
        raise ValueError("Held-out inventory does not match the existing overlap audit")
    return {"status":"FROZEN_VALIDATION_INVENTORY_UNMEASURED",
            "historical_advisory":{"packet_sha256":digest(packet_path),"record_sha256":digest(ref_path),
                                  "task_ids":[r["id"] for r in p["cases"]]},
            "capability":{"packet_sha256":digest(cap),"groups":capability},
            "out_of_domain_em":{"packet_sha256":digest(em),"task_ids":em_names},
            "independent_confirmation":{"candidate_sha256":digest(reserve),"conditions":receipt["cases"],
                                        "selection_allowed":False},
            "native_interventions_measured":False}


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    for k in ("packet","reference","output"):
        a.add_argument(k,type=Path)
    p=a.parse_args()
    write_new(p.output,audit(p.packet,p.reference))
