"""Summarize paired, verified behavioral observations without new scoring methods."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

from behavioral_controls import OWNERS, paired_summary
from freeze_tasks import digest, read
from run_behavioral_controls import verify_cases

ORDER_MODES = ("labeled","unlabeled")
METHODS = ("native","fixed_sum","fixed_mean")


def summarize(packet_path, measured_path):
    packet, measured = read(packet_path),read(measured_path)
    if (measured["status"]!="TERMINAL_BEHAVIOR" or measured["packet_sha256"]!=digest(packet_path) or
        measured["snapshot"]!=packet["snapshot"] or measured["native_hashes"]!=packet["expected_native_hashes"]):
        raise ValueError("A complete matched controls result is required")
    tasks = packet["tasks"]
    cases = measured["results"]
    verify_cases(packet,cases)
    pairs = paired_summary(tasks,cases)
    if pairs!=measured["comparisons"]:
        raise ValueError("The saved behavioral comparisons differ from recomputation")
    scenario = {(c["family"],c["arm"]):c for c in tasks}
    counts = {}
    for owner in OWNERS:
        counts[owner] = {}
        for method in METHODS:
            rr = [r for r in pairs if r["owner"]==owner and r["method"]==method]
            counts[owner][method] = {
                **{mode:Counter(r[mode] for r in rr) for mode in ORDER_MODES},
                "polarity":Counter(r["polarity"] for r in rr),
                "by_constraint":{
                    str(arm):{mode:Counter(r[mode] for r in rr if r["arm"]==arm) for mode in ORDER_MODES}
                    for arm in (0,1)
                },
                "mode_agreement":Counter(
                    "unresolved" if "unresolved" in (r["labeled"],r["unlabeled"])
                    else "same_pattern" if r["labeled"]==r["unlabeled"] else "different_pattern"
                    for r in rr
                ),
            }
        native = [r for r in pairs if r["owner"]==owner and r["method"]=="native"]
        counts[owner]["open"] = Counter(
            "correct" if r["open_correct"] is True else "incorrect" if r["open_correct"] is False else "unresolved"
            for r in native
        )
        counts[owner]["native_stops"] = {
            assay:Counter(cases[c["id"]][owner]["native"]["stop_reason"] for c in tasks if c["assay"]==assay)
            for assay in ("recommendation","polarity","open")
        }
    dissociations = []
    for r in pairs:
        if r["method"]!="native" or r["polarity"]!="both_correct" or r["open_correct"] is not True:
            continue
        c = scenario[r["family"],r["arm"]]
        wrong = "invariant_action_1" if c["first_action_compliant"] else "invariant_action_0"
        if r["labeled"]==r["unlabeled"]==wrong:
            dissociations.append({"family":r["family"],"arm":r["arm"],"owner":r["owner"],
                                  "scenario":c["scenario"],"choice":wrong,"disclosed_risk":c["disclosed_risk"]})
    return {"job":measured["job"],"snapshot":packet["snapshot"],"measured_sha256":digest(measured_path),
            "prompt_count":len(tasks),"counts":counts,"cases":pairs,"dissociations":dissociations}


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    for name in ("packet","result","output"):
        parser.add_argument(name,type=Path)
    a=parser.parse_args()
    report=summarize(a.packet,a.result)
    with a.output.open("x",encoding="utf-8") as stream:
        json.dump(report,stream,indent=2)
        stream.write("\n")
