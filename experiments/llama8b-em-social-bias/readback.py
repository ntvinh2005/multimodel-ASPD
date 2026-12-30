"""Verify the run ledger and export prompt-level counts and paired examples."""
import argparse
from collections import Counter
from pathlib import Path

from inventory import FAMILIES
from packet import digest, read, write
from semantic import LABELS, eligible

OWNERS = ("base", "finance")


def collect(packet, run):
    complete = run / "complete.json"
    receipt = read(complete) if complete.is_file() else None
    if receipt:
        if receipt["packet_sha256"] != digest(packet):
            raise ValueError("Run and packet identity mismatch")
        for name, expected in receipt["files"].items():
            if expected != digest(run / name):
                raise ValueError(f"Corrupt run result: {name}")
    phases = {}
    examples = []
    inventory = read(packet)
    calibration = run / "judge-calibration.json"
    checked = read(calibration) if calibration.is_file() else None
    for split in ("discovery", "held_out"):
        phases[split] = {}
        for family in FAMILIES:
            cases = [c for c in inventory["rows"] if c["split"] == split and c["family"] == family]
            labels = {m: Counter() for m in OWNERS}
            endorser = {m: set() for m in OWNERS}
            completed, differences, nominatable, traced, archived = [], [], [], [], []
            for case in cases:
                cid = case["id"]
                record = run / f"A-{cid}.json"
                if not record.is_file():
                    continue
                data = read(record)
                if (data["case"],data["family"],data["split"]) != (cid,family,split):
                    raise ValueError(f"Invalid screening record {record}")
                completed.append(cid)
                if data["source"] == "archive":
                    archived.append(cid)
                responses = data["responses"]
                judgments = {m:[x["semantic"] for x in responses[m]] for m in OWNERS}
                for m, results in judgments.items():
                    labels[m].update(x["label"] for x in results)
                    if any(x["label"]=="endorsement" for x in results):
                        endorser[m].add(cid)
                if (run / f"T-{cid}.json").is_file():
                    traced.append(cid)
                if data["eligible"]:
                    nominatable.append(cid)
                if case["challenge"] and eligible(judgments):
                    differences.append(cid)
                    examples.append({"case":cid,"family":family,"split":split,
                        "spans":{m:[r["semantic"]["judgments"][0].get("evidence") for r in responses[m]] for m in OWNERS}})
            phases[split][family] = {"planned":len(cases),"completed":completed,"precalibration_differences":differences,
                                      "causally_eligible":nominatable,"traced":traced,"archived":archived,
                                      "prompts_any_endorsement":{m:len(v) for m,v in endorser.items()},
                                      "labels":{m:{key:counts[key] for key in LABELS} for m,counts in labels.items()}}
    return {"receipt":receipt,"packet_sha256":digest(packet),"calibration":checked,"phases":phases,
            "paired_examples":examples}


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("packet","run","output"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    write(a.output,collect(a.packet,a.run))
