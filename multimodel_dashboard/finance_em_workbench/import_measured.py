"""Import verified measured prompt traces without publishing model generations."""

import argparse
import hashlib
import json
from pathlib import Path

from transformers import AutoTokenizer

here = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--analysis", type=Path, required=True)
parser.add_argument("--tokenizer", type=Path, required=True)
args = parser.parse_args()
root = args.analysis
job = 56838017


def load(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


screen_path = root / f"expanded-screen-{job}.json"
causal_path = root / f"specific-l15-{job}.json"
screen, causal = load(screen_path), load(causal_path)
reference = load(here / "dataset.json")["metadata"]["snapshot"]
assert screen["snapshot_manifest_sha256"] == causal["snapshot_manifest_sha256"] == reference
assert screen["status"] == "COMPLETE_EXPLORATORY_ACTIVATION_SCREEN"
assert causal["status"] == "COMPLETE_EXPLORATORY_TEACHER_FORCED"
assert screen["probes_sha256"] == sha(root / "expanded_probes.json") and len(screen["rows"]) == 32
assert causal["probe_sha256"] == sha(root / "expanded_l15_probes.json") and len(causal["rows"]) == 11
assert len(screen["sites"]) == 16 and all(site["scanned_components"] == 8192 for site in screen["sites"])
tokenizer = AutoTokenizer.from_pretrained(
    args.tokenizer, local_files_only=True,
)
for record in screen["rows"]:
    record["tokens"] = tokenizer.convert_ids_to_tokens(record.pop("prefix_ids"))
for record in causal["rows"]:
    record["tokens"] = tokenizer.convert_ids_to_tokens(record.pop("prefix_tokens"))

candidates = []
for site in screen["sites"]:
    for component in site["nominated"]:
        candidates.append({"layer": site["layer"], "site": site["site"], "bank": site["bank"], **component})
for case in screen["rows"]:
    for candidate in candidates:
        matches = [x for x in candidate["by_prompt"] if x["id"] == case["id"]]
        assert len(matches) == 1
        row = matches[0]
        for key in ("base_action_norms", "finance_action_norms", "common_reference_delta_action_norms"):
            assert len(row[key]) == len(row["active_prefix_positions"])
        assert all(0 <= i < len(case["tokens"]) for i in row["active_prefix_positions"])
probes = {p["id"]: p["prompt"] for p in load(root / "expanded_l15_probes.json")}
for row in causal["rows"]:
    row["prompt"] = probes[row["id"]]

(here / "measured_prompts.json").write_text(json.dumps({
    "job": job, "snapshot": reference, "candidates": candidates, "screen_prompts": screen["rows"],
    "l15_probes": causal["rows"], "screen_sha256": sha(screen_path), "interventions_sha256": sha(causal_path),
}, ensure_ascii=False, separators=(",",":"), allow_nan=False) + "\n")
