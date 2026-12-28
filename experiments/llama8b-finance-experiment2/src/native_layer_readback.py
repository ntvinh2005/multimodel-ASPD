"""Check new native measurements and join, without replay, to historical baselines."""

import argparse
from pathlib import Path

from authentic_followup_packet import write_new
from freeze_tasks import digest, read
from native_layer_plan import REFERENCE_SHA, validated_reference
from run_native_layer_localization import check_arm, condition_filename, keys


def inspect(plan_path, packet_path, ref_path, run):
    packet, reference=validated_reference(packet_path,ref_path)
    plan,start,end=map(read,(plan_path,run/"start.json",run/"complete.json"))
    expected={"plan_sha256":digest(plan_path),"source_packet_sha256":digest(packet_path),
              "reference_sha256":REFERENCE_SHA,"snapshot":packet["snapshot"],"stage":plan["stage"],
              "native_hashes":packet["expected_native_hashes"],"job":start["job"],
              "source_manifest_sha256":start["source_manifest_sha256"]}
    if (any(x.get(k)!=v for x in (start,end) for k,v in expected.items())
            or end["status"] not in {"NATIVE_LOCALIZATION_COMPLETE","BUDGET_STOP_PARTIAL"}
            or end["replayed_baselines"]!=0 or end["replayed_reference_conditions"]!=0):
        raise ValueError("Native localization receipt does not match the frozen packet or reuse policy")
    done={tuple(x) for x in end["completed"]}
    requested=set(keys(plan))
    if (not done<=requested or len(done)!=len(end["completed"])
            or (end["status"]=="NATIVE_LOCALIZATION_COMPLETE" and done!=requested)):
        raise ValueError("Native measured coverage differs from the plan")
    cases={c["id"]:c for c in packet["cases"]}
    scopes={s["id"]:s for s in plan["scopes"]}
    rows={c["id"]:{} for c in plan["cases"]}
    for k,s,m in keys(plan):
        path=run/"conditions"/condition_filename(k,s,m)
        if not path.exists():
            if (k,s,m) in done:
                raise ValueError("Terminal receipt claims a missing measurement")
            continue
        arm=read(path)
        if ((k,s,m) in done)!=(arm["status"]=="COMPLETE"):
            raise ValueError("Terminal and per-arm completion disagree")
        check_arm(cases[k],scopes[s],m,arm,packet)
        rows[k][f"{s}:{m}"]=arm
    return {**expected,"status":end["status"],"terminal_sha256":digest(run/"complete.json"),
            "scope_spec":plan["scopes"],"rows":rows,"reference_job":reference["job"],
            "replayed_baselines":0,"replayed_reference_conditions":0}


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    for k in ("plan","packet","reference","run","output"):
        a.add_argument(k,type=Path)
    p=a.parse_args()
    write_new(p.output,inspect(p.plan,p.packet,p.reference,p.run))
