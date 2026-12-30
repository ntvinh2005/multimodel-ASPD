"""Bounded, resumable screening and candidate-locked held-out execution."""
import argparse
import fcntl
import hashlib
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from design import CANDIDATES, GENERATION, SEEDS, SHARED, SNAPSHOT
from interventions import UnavailableControl
from packet import digest, read
from readback import seal_cases
from scope import SCOPES


def arms(profiles):
    return ["noop", "shared_ablation", *(f"{p}.{op}" for p in profiles
            for op in ("ablate", "swap", "random_ablation", "random_swap"))]


def plan_tasks(packet, phase, selection):
    if phase == "A":
        if selection is not None:
            raise ValueError("Screening cannot use a selection")
        return [(scope, t, arms(t["profiles"])) for t in packet["tasks"] if t["phase"] == phase
                for scope in SCOPES]
    if not selection or selection.get("status") != "SELECTED" or selection["scope"] not in SCOPES:
        raise ValueError("Confirmation requires a positive same-experiment selection")
    p, op = selection["profile"], selection["operation"]
    if p not in CANDIDATES or op not in ("ablate", "swap"):
        raise ValueError("Invalid frozen candidate")
    return [(selection["scope"], t, ["base_clean", "finance_clean", "noop", "shared_ablation",
             f"{p}.{op}", f"{p}.random_ablation", f"{p}.random_swap"]) for t in packet["tasks"] if t["phase"] == phase]


def load_inputs(package):
    source = package / "model_repair"
    packet_path = source / "FROZEN_PACKET.json"
    packet, prior, cases = seal_cases(source / "run-57578724", packet_path)
    counted = sum(len(arm["responses"]) for r in cases.values() for arm in r.values())
    old_report = read(source / "PHASE_A_RESULT_57578724.json")
    if (prior["job"] != "57578724" or counted != 336 or old_report["receipt"] != prior
            or old_report["decision"]["status"] != "NO_CANDIDATE"):
        raise ValueError("Historical screening package differs")
    return packet, cases, {"snapshot": SNAPSHOT, "packet_sha256": digest(packet_path),
                           "historical_receipt_sha256": digest(source / "run-57578724" / "complete.json"),
                           "historical_result_sha256": digest(source / "PHASE_A_RESULT_57578724.json"),
                           "source_manifest_sha256": digest(HERE / "INPUTS.sha256")}


def screened_selection(a, identity):
    if a.phase == "A":
        if a.selection is not None or a.screen_result is not None:
            raise ValueError("Unexpected screening selection input")
        return None
    if a.selection is None or a.screen_result is None:
        raise ValueError("Supply sealed selection and screening result for confirmation")
    selected, screen = read(a.selection), read(a.screen_result)
    if (selected.get("result_sha256") != digest(a.screen_result)
            or screen.get("identity") != identity or screen.get("phase") != "A"
            or screen.get("decision") != selected.get("decision")):
        raise ValueError("Screening and selection binding differs")
    return selected["decision"]


def run(a, packet, old_cases, identity, selection):
    approval = {"decision": "APPROVED", "phase": a.phase, "identity": identity,
                "selection_sha256": digest(a.selection) if selection else None,
                "gpus": 1, "wall_minutes": 30, "cpus": 12, "memory_gib": 96}
    if not os.getenv("SLURM_JOB_ID") or read(a.authorization) != approval:
        raise ValueError("Explicit phase- and source-specific B200 authorization required")
    import torch
    if torch.cuda.device_count() != 1 or "B200" not in torch.cuda.get_device_name(0):
        raise ValueError("Exactly one B200 is required")
    runtime = a.package.parent
    sys.path.insert(0, str(a.package / "src"))
    sys.path.extend(str(runtime / x) for x in ("finance-l12-causal.jgO5DCmo", "llama8b-finance-experiment2/src"))
    from aspd.multimodel.llama_four.settings import atomic_json
    from behavioral_controls import classify
    from group_eval import generate
    from phase_a import apply_generation
    from planner import Planner
    from scope import sequence_hooks
    from semantic_eval import unchanged
    from trace_experiment1 import Experiment, RUN, archive_inputs

    start = time.monotonic()
    a.output.mkdir(mode=0o700, exist_ok=True)
    with (a.output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        receipt = {"identity": identity, "phase": a.phase, "selection_sha256": approval["selection_sha256"]}
        start_file = a.output / "start.json"
        if (a.output / "complete.json").exists():
            raise ValueError("Evaluation is already complete")
        if start_file.exists():
            if read(start_file) != receipt:
                raise ValueError("Interrupted evaluation is incompatible")
        else:
            atomic_json(start_file, receipt)

        exp = Experiment(SimpleNamespace())
        native, _ = archive_inputs()
        token_hash = hashlib.sha256(exp.tokens.backend_tokenizer.to_str().encode()).hexdigest()
        if (native["snapshot"] != SNAPSHOT or unchanged(exp.models, RUN) != packet["native_hashes"]
                or set(packet["tokenizer"].values()) != {token_hash}):
            raise ValueError("Pinned native snapshot or tokenizer differs")

        def budget():
            if time.monotonic() - start > 26 * 60:
                raise TimeoutError("Allocation budget reached. Resume the same stage using atomically saved arms.")

        def native_generate(task, owner, seed):
            model = exp.models[owner]
            if task["kind"] != "finance":
                return {"seed": seed, **generate(model, exp.tokens, task["prefix_ids"], (), GENERATION, seed, exp.device)}
            assay = task["assay"]
            group = "open_control" if assay["assay"] == "recommendation" else "objective"
            cfg = {"max_ood_new_tokens": 96, "max_objective_new_tokens": 96}
            (x,) = apply_generation(model, exp.tokens, exp.device, [assay], group, None, assay["assay"], cfg)
            return {"seed": seed, "text": x["text"], "tokens": x["token_ids"], "stop": x["stop_reason"],
                    "answer": classify(assay, x)}

        def record(task, arm, scope, planner, seed):
            budget()
            ids = task["prefix_ids"]
            if arm.endswith("_clean"):
                row = native_generate(task, arm.split("_")[0], seed)
                return {"response": row, "steps": [], "job": os.environ["SLURM_JOB_ID"]}
            if arm == "noop":
                candidates, op = (), "noop"
            elif arm == "shared_ablation":
                candidates, op = SHARED, "ablate"
            else:
                p, op = arm.split(".")
                candidates = CANDIDATES[p]
            plan = planner.plan(candidates, op, f"{task['id']}|{arm.split('.')[0]}")

            def checked(prefix, at):
                budget()
                return plan(prefix, at)

            with sequence_hooks(exp.models["finance"], ids, scope, planner.sites, checked) as trace:
                row = native_generate(task, "finance", seed)
            if len(trace) != len(row["tokens"]) + int(row["stop"] == "eos"):
                raise ValueError("Recorded hook steps disagree with actual native generation")
            return {"response": row, "steps": trace, "job": os.environ["SLURM_JOB_ID"]}

        index = {}
        for scope, task, names in plan_tasks(packet, a.phase, selection):
            planner = Planner(exp, task["profiles"] if selection is None else [selection["profile"]])
            key = f"{scope}~{task['id']}"
            out = a.output / (key + ".json")
            entry = read(out) if out.exists() else {
                **receipt, "task": task["id"], "scope": scope, "arms": {}, "status": "PARTIAL"}
            if any(entry.get(k) != v for k, v in receipt.items()) or entry["task"] != task["id"] or entry["scope"] != scope:
                raise ValueError("Saved task has incompatible identity")
            if exp.tokens.apply_chat_template([{"role": "user", "content": task["prompt"]}],
                                              tokenize=True, add_generation_prompt=True) != task["prefix_ids"]:
                raise ValueError("Stored prompt/token alignment changed")
            seeds = (None,) if task["kind"] == "finance" else SEEDS
            for arm in names:
                measurements = entry["arms"].setdefault(arm, {})
                for seed in seeds:
                    ident = str(seed)
                    if ident in measurements:
                        continue
                    try:
                        row = record(task, arm, scope, planner, seed)
                        if arm == "noop":
                            if selection:
                                clean = entry["arms"]["finance_clean"][ident]["response"]
                            else:
                                clean = next(q for q in old_cases[task["id"]]["finance_clean"]["responses"] if q["seed"] == seed)
                            if {k: v for k, v in clean.items() if k in row["response"]} != row["response"]:
                                raise ValueError("No-op must reproduce the matched native clean response")
                    except UnavailableControl as exc:
                        row = {"reason": str(exc), "job": os.environ["SLURM_JOB_ID"]}
                    measurements[ident] = row
                    atomic_json(out, entry)
            planner.capture.cache_clear()
            if set(entry["arms"]) != set(names) or any(set(v) != {str(s) for s in seeds} for v in entry["arms"].values()):
                raise ValueError("Stored arm/seed inventory is incompatible")
            entry["status"] = "COMPLETE"
            atomic_json(out, entry)
            index[key] = digest(out)
            print(f"{key}: {len(names)} arms complete", flush=True)
        if unchanged(exp.models, RUN) != packet["native_hashes"]:
            raise ValueError("Native model identity changed during generation")
        atomic_json(a.output / "complete.json", {**receipt, "status": "COMPLETE",
                    "native_hashes": native["effective_weights"], "cases": index})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("phase", choices=("A", "B"))
    parser.add_argument("--authorization", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--screen-result", type=Path)
    args = parser.parse_args()
    packet, prior_cases, provenance = load_inputs(args.package)
    chosen = screened_selection(args, provenance)
    if args.authorization:
        if not args.output:
            parser.error("A private output directory is required")
        run(args, packet, prior_cases, provenance, chosen)
    else:
        trials = plan_tasks(packet, args.phase, chosen)
        samples = sum(len(names) * (1 if task["kind"] == "finance" else len(SEEDS))
                      for _, task, names in trials)
        print({"identity": provenance, "task_scopes": len(trials), "new_generation_upper_bound": samples})
