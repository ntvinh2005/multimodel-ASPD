"""Join measured objective risk paths and archived Experiment 1 by physical endpoints."""
import argparse
from collections import defaultdict
from pathlib import Path

from aspd.multimodel.llama_four.settings import atomic_json
from compare_motifs import pairs
from freeze_tasks import ROOT, digest, read

HISTORY = ROOT/"llama8b-em-experiment1/artifacts/trace-57219565"


def join(finance, history):
    a = read(finance/"complete.json")
    b = read(history/"status.json")
    if a["weights"] != a["native_hashes_after"] or a["weights"] != b["effective_weights_after"]:
        raise ValueError("Cannot match physical operator identities between these runs")
    risk, archived = defaultdict(list), defaultdict(list)
    for key, edge in pairs(finance/"risk", {}, "prompt"):
        risk[key].append(edge)
    for key, edge in pairs(history, {}, "prompt"):
        archived[key].append(edge)
    repeated = [{"physical_pair":key,"risk":rows}
                for key,rows in sorted(risk.items()) if len({r["context"] for r in rows})>1]
    overlap = [{"physical_pair":key,"risk":risk[key],"experiment1":archived[key]}
               for key in sorted(set(risk)&set(archived))]
    return {"status":"MEASURED_ENDPOINT_CORRESPONDENCE","risk_cases":len({r["context"] for rows in risk.values() for r in rows}),
            "risk_physical_pairs":len(risk),"experiment1_physical_pairs":len(archived),
            "finance_receipt_sha256":digest(finance/"complete.json"),
            "experiment1_receipt_sha256":digest(history/"status.json"),
            "recurring_risk_pairs":repeated,"exactly_tested_pairs_in_both_archives":overlap,
            "scope":"Prompt only. Duplicate pre-choice scopes were not counted.",
            "limit":"An endpoint match does not establish a shared functional role. A missing match may reflect untested edges."}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("finance",type=Path);p.add_argument("out",type=Path)
    a = p.parse_args()
    atomic_json(a.out,join(a.finance,HISTORY))
