"""Compare new dictionaries on locked functions, never by feature ID."""
from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

from experiments.toy_completion_v1.audit import sha256

from .run import FUNCTIONS, load_json


def completed_payloads(submission):
    payloads = {}
    for job in submission["jobs"]:
        root = Path(job["artifact_dir"])
        for function in FUNCTIONS:
            path = root / "functional_replication" / function / "replication.json"
            try:
                data = load_json(path)
            except (FileNotFoundError, json.JSONDecodeError):
                return None
            assert not data["smoke"] and data["seed"] == job["seed"] and data["function"] == function
            assert data["code_commit"] == submission["commit"]
            assert data["discovery_inputs_sha256"] == submission["discovery_sha256"]
            assert data["confirmation_inputs_sha256"] == submission["confirmation_sha256"]
            payloads[job["seed"], function] = (path, data)
    return payloads


def synthesize(prior, payloads):
    rows, sources = [], []
    for row in prior["rows"]:
        for c in row["confirmation"]:
            function, model = row["function"], row["model"]
            digit, chain = c["digit"], c["chain"]
            locked = [dict(seed=0, retained_all=True, **c)]
            for seed in (1, 2):
                _, run = payloads[seed, function]
                match = next(r for r in run["rows"] if (r["model"], r["digit"], r["chain"]) == (model, digit, chain))
                locked.append(dict(seed=seed, retained_all=run["retained_all"], **match))
            effects = ("compact_read", "compact_minus_single_read", "read_interaction",
                       "restoration_vs_random", "pathway_blocking")
            entries = []
            for result in locked:
                entries.append(dict(seed=result["seed"], faithful=result["retained_all"],
                    group_evidence=result.get("group_evidence"),
                    distributed_advantage=result.get("distributed_advantage"),
                    partial_path_evidence=result.get("partial_path_evidence"),
                    effects={name: result["effects"][name]["specific"] for name in effects if name in result.get("effects", {})}))
            rows.append(dict(function=function, model=model, digit=digit, chain=chain, seeds=entries))
    agreement = []
    for function in FUNCTIONS:
        anchor = [r for r in rows if r["function"] == function and r["digit"] == 4]
        for left, right in itertools.combinations(range(3), 2):
            for outcome in ("group_evidence", "distributed_advantage", "partial_path_evidence"):
                usable = [r for r in anchor if all(r["seeds"][i]["faithful"] and
                                                   r["seeds"][i][outcome] is not None for i in (left, right))]
                concordant = sum(r["seeds"][left][outcome] == r["seeds"][right][outcome] for r in usable)
                agreement.append(dict(function=function, seeds=[left, right], outcome=outcome,
                                      same=concordant, eligible_models=len(usable),
                                      fraction=concordant / len(usable) if usable else None))
    for (seed, function), (path, payload) in payloads.items():
        sources.append(dict(seed=seed, function=function, path=str(path), sha256=sha256(path),
                            checkpoint_sha256=payload["checkpoint_sha"], minimum_retention=payload["minimum_retention"]))
    return dict(status="FUNCTION_LEVEL_COMPARISON_READY", original_Q1d="NOT_REDEFINED_BY_THIS_COMPARISON",
                sources=sources, primary_context_agreement=agreement, model_contexts=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", required=True, type=Path)
    p.add_argument("--submission", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--wait-hours", type=float, default=0)
    a = p.parse_args()
    submission = load_json(a.submission)
    baseline = load_json(a.baseline)
    assert baseline["confirmation_inputs_sha256"] == submission["confirmation_sha256"]
    limit = time.monotonic() + 3600 * a.wait_hours
    while True:
        results = completed_payloads(submission)
        if results is not None:
            with a.out.open("x") as handle:
                json.dump(synthesize(baseline, results), handle, indent=2)
                handle.write("\n")
            print(f"Saved {a.out}", flush=True)
            return
        remaining = limit - time.monotonic()
        if remaining <= 0:
            raise SystemExit("Final replication readouts have not arrived")
        time.sleep(min(60, remaining))


if __name__ == "__main__":
    main()
