"""Keep native reference evidence separate from blinded candidate discovery."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from .audit import sha256, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        raise SystemExit(f"refusing to overwrite {a.out}")
    a.out.mkdir(parents=True)
    pop = a.archive_root / "runs/nat_v1"
    source = pop / "nat_joint_K32_s0/head_message.json"
    native = json.loads(source.read_text())
    stage0 = json.loads((pop / "stage0_report.json").read_text())
    rows = []
    for mechanism, arm in (("one_step_carry", "carry"), ("carry_propagation", "cascade")):
        for n, evidence in native["arms"][arm]["confirmation"].items():
            prior = "positive" if mechanism == "one_step_carry" or int(n) not in {7, 8} else "negative"
            # Keep the supplied 8/2 reference table, but do not turn weak/partial
            # native computation into proof of complete mechanistic absence.
            qualified = prior if prior == "positive" else "unresolved_partial_native_effect"
            rows.append(dict(model=int(n), mechanism=mechanism, prior_reference_label=prior,
                             evidence_qualified_label=qualified, native_head=evidence["head"],
                             native_contrast=evidence["contrast"][0],
                             native_contrast_ci_low=evidence["contrast"][1],
                             native_contrast_ci_high=evidence["contrast"][2],
                             native_transfer=evidence["transfer"],
                             native_answer_changes=evidence["answer_changes"],
                             native_flips_to_donor=evidence["flips_to_donor"],
                             native_lookahead_sensitivity=stage0[n]["sensitivity_by_lookahead"][0 if arm == "carry" else 1],
                             ASPD_component_membership="NOT_ESTABLISHED"))
    write_json(a.out / "reference_membership.json", dict(source=str(source), source_sha256=sha256(source),
               status="NATIVE_REFERENCE_ONLY_NOT_COMPONENT_ATTRIBUTION", rows=rows,
               caveat="M7/M8 fail reliable full propagation but have small nonzero native effects; retain prior labels for historical comparisons and mark strict mechanistic absence unresolved."))
    with (a.out / "reference_membership.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Reference table preserved; unresolved partial native effects are explicit.")


if __name__ == "__main__":
    main()
