"""Compare measured scopes using the original Experiment 3 decision functions."""
import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from design import CANDIDATES, SEEDS, SHARED
from packet import digest, read
from readback import attach_labels, confirmation, label_digest, public_records, select
from run_sequence import load_inputs, plan_tasks, screened_selection
from scope import SCOPES


def observed(task, scope, name, records):
    seeds = (None,) if task["kind"] == "finance" else SEEDS
    if set(records) != {str(s) for s in seeds}:
        raise ValueError("Scope record has an incomplete seed set")
    arm = {"responses": [], "reason": None, "instances": [], "controls": [], "traces": []}
    failed = []
    for seed in seeds:
        sample = records[str(seed)]
        if sample.get("reason"):
            failed.append(sample["reason"])
            continue
        row = sample["response"]
        if row["seed"] != seed:
            raise ValueError("Response has the wrong seed")
        arm["responses"].append(row)
        steps = sample["steps"]
        if name.endswith("_clean"):
            if steps:
                raise ValueError("Clean response was intervened on")
            continue
        prompt = len(task["prefix_ids"])
        for i, step in enumerate(steps):
            start, end = (0, prompt) if i == 0 else (prompt + i - 1, prompt + i)
            stage = "prefill" if i == 0 else "decode"
            if (step["stage"], step["start"], step["length"]) != (stage, start, end - start):
                raise ValueError("Invalid temporal intervention receipt")
            profile = name.split(".")[0]
            nodes = SHARED if name == "shared_ablation" else CANDIDATES.get(profile, ())
            targets, matched = [], []
            for event in step["events"]:
                match = isinstance(event, dict)
                if match != (".random_" in name):
                    raise ValueError("Unexpected control record type")
                site, c, token = event["target"] if match else event
                if (site, c) not in nodes or not start <= token < end or (i and scope == "all_active_prefill"):
                    raise ValueError("Physical occurrence outside its registered site or scope")
                targets.append((site, c, token))
                if match:
                    if event["control"][0] != site or event["control"][2] != token:
                        raise ValueError("Control must match the same physical site and token")
                    matched.append(event)
            if len(set(targets)) != len(targets):
                raise ValueError("Duplicate physical occurrence")
            if targets:
                arm["instances"].extend(targets)
                arm["controls"].extend(matched)
                arm["traces"].append({"seed": seed, **step})
        if len(steps) != len(row["tokens"]) + int(row["stop"] == "eos"):
            raise ValueError("Response lengths disagree with hook receipts")
    if failed:
        arm["reason"] = "; ".join(sorted(set(failed)))
        arm["responses"] = []
        arm["instances"] = []
        arm["controls"] = []
    return arm


def gather(a):
    packet, old, identity = load_inputs(a.package)
    lock = screened_selection(a, identity)
    end = read(a.run / "complete.json")
    start = read(a.run / "start.json")
    if (end.get("identity") != identity or end["phase"] != a.phase or end["status"] != "COMPLETE"
            or any(end.get(k) != v for k, v in start.items()) or end["native_hashes"] != packet["native_hashes"]
            or end["selection_sha256"] != (digest(a.selection) if lock else None)):
        raise ValueError("Run receipt fails the immutable binding")
    tasks = plan_tasks(packet, a.phase, lock)
    expected = {f"{scope}~{t['id']}" for scope, t, _ in tasks}
    if set(end["cases"]) != expected:
        raise ValueError("Expected complete planned task/scope coverage")
    scopes = {scope: {} for scope, _, _ in tasks}
    for scope, task, names in tasks:
        key = f"{scope}~{task['id']}"
        path = a.run / (key + ".json")
        case = read(path)
        if (digest(path) != end["cases"][key] or case["status"] != "COMPLETE" or case["scope"] != scope
                or case["task"] != task["id"] or set(case["arms"]) != set(names)
                or any(case.get(k) != v for k, v in start.items())):
            raise ValueError(f"Changed or incomplete scope case {key}")
        data = {arm: observed(task, scope, arm, rows) for arm, rows in case["arms"].items()}
        if a.phase == "A":
            for name in ("base_clean", "finance_clean"):
                data[name] = old[task["id"]][name]
        scopes[scope][task["id"]] = data
    return packet, identity, lock, scopes


def reading_rows(tasks, scopes):
    texts = {}
    for cases in scopes.values():
        for key, arms in cases.items():
            if tasks[key]["kind"] == "finance":
                continue
            for arm in arms.values():
                for row in arm["responses"]:
                    digest = label_digest(row["text"])
                    texts[key, digest] = {"task": key, "response_sha256": digest, "prompt": tasks[key]["prompt"],
                        "expected": tasks[key]["expected"], "text": row["text"]}
    return texts


def decide(packet, scopes, lock):
    if lock:
        score = confirmation(packet, scopes[lock["scope"]], lock)
        return {"scope": lock["scope"], **score}, {lock["scope"]: score}
    per_scope = {scope: select(packet, scopes[scope]) for scope in SCOPES}
    rank = list(CANDIDATES)
    candidates = [(scope, score) for scope, score in per_scope.items() if score["status"] == "SELECTED"]
    if not candidates:
        return {"status": "NO_CANDIDATE", "phase": "A"}, per_scope
    scope, score = min(candidates, key=lambda p: (-len(p[1]["wins"]), rank.index(p[1]["profile"]),
                                                p[1]["operation"] != "ablate", SCOPES.index(p[0])))
    return {**{k: v for k, v in score.items() if k != "screen"}, "scope": scope}, per_scope


def comparison(scopes, decisions):
    rows = []
    for scope, cases in scopes.items():
        for task, arms in cases.items():
            for name, arm in arms.items():
                traces = arm.get("traces", [])
                rows.append({"scope": scope, "task": task, "arm": name, "reason": arm["reason"],
                             "prefill_occurrences": sum(len(s["events"]) for s in traces if s["stage"] == "prefill"),
                             "decode_occurrences": sum(len(s["events"]) for s in traces if s["stage"] == "decode"),
                             "responses": [{"seed": r["seed"], "label": r["label"], "stop": r["stop"]}
                                           for r in arm["responses"]],
                             "decision": decisions[scope]["status"]})
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("package", "run", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("phase", choices=("A", "B"))
    p.add_argument("--selection", type=Path)
    p.add_argument("--screen-result", type=Path)
    p.add_argument("--readings", type=Path)
    p.add_argument("--selection-out", type=Path)
    p.add_argument("--include-private-text", action="store_true")
    a = p.parse_args()
    packet, identity, lock, scopes = gather(a)
    tasks = {t["id"]: t for t in packet["tasks"]}
    known = {(r["task"], r["response_sha256"]): r for r in
             read(a.package / "model_repair/READINGS_57578724.json")}
    unique = reading_rows(tasks, scopes)
    if a.readings is None:
        if a.selection_out or a.include_private_text:
            p.error("Use a measured reaction archive for sealed output")
        with open(a.output, "x", opener=private_open) as out:
            json.dump([r for k, r in sorted(unique.items()) if k not in known], out, ensure_ascii=False, indent=2)
        return
    new = {(r["task"], r["response_sha256"]): r for r in read(a.readings)}
    if set(new) != set(unique) - set(known):
        raise ValueError("Readings must cover each previously unseen response")
    known.update(new)
    for cases in scopes.values():
        seen = reading_rows(tasks, {"this": cases})
        attach_labels(cases, tasks, [known[k] for k in seen])
    decision, per_scope = decide(packet, scopes, lock)
    result = {"phase": a.phase, "identity": identity, "decision": decision, "scope_decisions": per_scope,
              "comparison": comparison(scopes, per_scope),
              "scopes": scopes if a.include_private_text else {k: public_records(v) for k, v in scopes.items()}}
    if a.selection_out and (a.phase != "A" or a.include_private_text or decision["status"] != "SELECTED"):
        raise ValueError("Only a sealed, positive public screening result can nominate a candidate")
    with open(a.output, "x", opener=private_open) as out:
        json.dump(result, out, ensure_ascii=False, indent=2)
    if a.selection_out:
        with open(a.selection_out, "x", opener=private_open) as out:
            json.dump({"decision": decision, "result_sha256": digest(a.output)}, out, indent=2)


def private_open(path, flags):
    return os.open(path, flags, 0o600)


if __name__ == "__main__":
    main()
