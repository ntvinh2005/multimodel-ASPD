"""Export checked circuit measurements and stopping counts without response text."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path


def export(measured):
    if measured["status"] != "TERMINAL_AUTHENTIC_FOLLOWUP":
        raise ValueError("Expected an independently checked full follow-up result")
    graphs = {task: [{
        "name": g["name"], "scope": g["scope"], "prefix_length": len(g["ids"]),
        "labels": g["labels"], "top_k": g["top_k"], "edges": g["edges"], "causal": g["causal"],
    } for g in views] for task, views in measured["graphs"].items()}
    interventions = {}
    for task, row in measured["repairs"].items():
        result = {k: row[k] for k in ("status", "nomination", "eq27", "fixed", "heldout") if k in row}
        scopes = {}
        for scope in ("discovery", "confirmation"):
            stats = {}
            for a in row.get(scope, []):
                clean = a["clean"]["finance"]
                for arm, edited in a["finance"].items():
                    counter = stats.setdefault(arm, Counter())
                    counter["paired"] += 1
                    counter[f"stop_{edited['stop_reason']}"] += 1
                    counter["identical_text"] += int(edited["text"] == clean["text"])
            if stats:
                scopes[scope] = {arm: dict(c) for arm, c in stats.items()}
        result["generation_accounting"] = scopes
        interventions[task] = result
    return {
        "job": measured["job"], "status": measured["status"], "packet_sha256": measured["packet_sha256"],
        "terminal_sha256": measured["terminal_sha256"], "graphs": graphs, "interventions": interventions,
        "repeated_exact_edges": measured["repeated_exact_edges"], "historical_matches": measured["historical_matches"],
    }


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("measured", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    payload = export(json.loads(a.measured.read_text()))
    with a.output.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, separators=(",", ":"))
        stream.write("\n")
