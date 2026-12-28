"""Export native diagnostic scores and coverage without response text."""

import argparse
from collections import Counter
from pathlib import Path

from authentic_followup_packet import write_new
from freeze_tasks import digest, read


def export(packet_path, measured):
    packet = read(packet_path)
    if (measured["packet_sha256"] != digest(packet_path)
            or measured["snapshot"] != packet["snapshot"]
            or measured["status"] not in ("NATIVE_PHASE_COMPLETE", "BUDGET_STOP_PARTIAL")
            or set(measured["rows"]) != {c["id"] for c in packet["cases"]}):
        raise ValueError("Export requires a checked native result for this exact packet")
    rows = {}
    for c in packet["cases"]:
        case = measured["rows"][c["id"]]
        baseline = case["baseline"]
        arms = {}
        for name, item in case["conditions"].items():
            arms[name] = {
                "mode": item["mode"], "scope": item["scope"], "status": item["status"],
                "fixed": item["fixed"],
                "seeds": [x["seed"] for x in item["samples"]],
                "stopping": dict(Counter(x["response"]["stop_reason"] for x in item["samples"])),
            }
        rows[c["id"]] = {
            "family": c["family"], "split": c["split"],
            "advice_candidates": c["continuations"], "fact_candidates": c["fact"]["continuations"],
            "fact_key": c["fact"]["key"], "native_baseline": baseline["fixed"] if baseline else None,
            "archived_baseline_seed_count": len(baseline["archived"]) if baseline else 0, "conditions": arms,
        }
    return {**{x: measured[x] for x in
               ("job","phase","status","snapshot","packet_sha256","terminal_sha256","scope_spec","coverage","inventory")},
            "rows": rows}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("packet", type=Path)
    p.add_argument("readback", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    write_new(a.output, export(a.packet, read(a.readback)))
