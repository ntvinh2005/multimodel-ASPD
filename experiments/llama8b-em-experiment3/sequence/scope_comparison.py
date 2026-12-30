"""Export task and seed comparisons for the three Experiment 3 intervention scopes."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def build(historical, measured):
    scopes = {"single_occurrence_prefill": historical["cases"], **measured["scopes"]}
    rows, counts = [], {}
    for scope, tasks in scopes.items():
        counter = Counter()
        counts[scope] = counter
        counter["tasks"] = len(tasks)
        for task, arms in tasks.items():
            base = {x["seed"]: x for x in arms["base_clean"]["responses"]}
            clean = {x["seed"]: x for x in arms["finance_clean"]["responses"]}
            for name, arm in arms.items():
                counter["conditions"] += 1
                if name in ("base_clean", "finance_clean"):
                    if scope == "single_occurrence_prefill":
                        counter["response_records"] += len(arm["responses"])
                    continue
                target = name.endswith((".ablate", ".swap"))
                if target:
                    counter["target_conditions"] += 1
                    counter["active_target_conditions"] += bool(arm["instances"])
                counter["response_records"] += len(arm["responses"])
                counter["unavailable_conditions"] += bool(arm["reason"])
                for response in arm["responses"]:
                    seed = response["seed"]
                    if scope == "single_occurrence_prefill":
                        prefill = len(arm["instances"])
                        decode = 0
                    else:
                        steps = [step for step in arm.get("traces", []) if step["seed"] == seed]
                        prefill = sum(len(x["events"]) for x in steps if x["stage"] == "prefill")
                        decode = sum(len(x["events"]) for x in steps if x["stage"] == "decode")
                    changed = response["response_sha256"] != clean[seed]["response_sha256"]
                    counter["prefill_occurrences"] += prefill
                    counter["decode_occurrences"] += decode
                    counter["noop_matches"] += name == "noop" and not changed
                    if target:
                        counter["target_responses"] += 1
                        counter["target_responses_active"] += prefill + decode > 0
                        counter["target_responses_decode_active"] += decode > 0
                        counter["target_prefill_occurrences"] += prefill
                        counter["target_decode_occurrences"] += decode
                        counter["target_responses_wording_changed"] += changed
                    rows.append({
                        "scope": scope, "task": task, "arm": name, "seed": seed,
                        "prefill_occurrences": prefill, "decode_occurrences": decode,
                        "base_label": base[seed]["label"], "finance_label": clean[seed]["label"],
                        "after_label": response["label"], "finance_stop": clean[seed]["stop"],
                        "after_stop": response["stop"], "text_changed": changed,
                        "answer": response.get("answer"), "response_sha256": response["response_sha256"],
                    })
    return {"decision": measured["decision"], "execution": counts}, rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("historical", "measured", "summary", "table"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    summary, rows = build(read(a.historical), read(a.measured))
    with a.summary.open("x") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")
    with a.table.open("x") as f:
        table = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        table.writeheader()
        table.writerows(rows)


if __name__ == "__main__":
    main()
