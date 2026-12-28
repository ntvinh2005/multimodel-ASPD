"""Re-discover functionally comparable carry paths in an independent dictionary."""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import torch

from experiments.toy_completion_v1.audit import git_sha, sha256, write_json
from experiments.toy_completion_v1.core import legacy_modules
from experiments.toy_completion_v1.discover import select_candidates

from .intervene import Arm
from .run import confirmation, discovery, freeze_inputs, load_json
from .summarize import report_row


def load_context(record, data, limit):
    valid, blocked = [{k: torch.tensor(v[:limit]) for k, v in record[arm].items()} for arm in ("valid", "blocked")]
    digit = record["digit"]
    clean = data.labels(valid["D"], valid["ER"], "sum")[:, digit]
    changed = data.labels(valid["D"], valid["EC"], "sum")[:, digit]
    bc = data.labels(blocked["D"], blocked["ER"], "sum")[:, digit]
    assert torch.equal(bc, data.labels(blocked["D"], blocked["EC"], "sum")[:, digit])
    assert torch.equal(clean, data.labels(valid["D"], valid["ES"], "sum")[:, digit])
    assert (clean != changed).all()
    return (valid, clean, changed), (blocked, bc, (bc + changed - clean) % 10)


def evaluate_seed(args):
    code = args.archive / "code"
    pop = args.archive / "runs/nat_v1"
    cfg_path = Path(__file__).with_name("REPLICATION_CONFIG.json")
    cfg = load_json(cfg_path)
    code_audit = load_json(Path(__file__).parents[1] / "toy_completion_v1/results/phase0/audit.json")
    assert sha256(code / "data.py") == code_audit["inputs"]["code/data.py"]["sha256"]
    assert sha256(code / "pipeline.py") == code_audit["inputs"]["code/pipeline.py"]["sha256"]
    assert {name: sha256(pop / name) for name in cfg["source_models"]} == cfg["source_models"]
    assert sha256(args.checkpoint) == args.checkpoint_sha
    if args.device == "cuda" and torch.cuda.device_count() != 1:
        raise SystemExit("Exactly one GPU must be visible")
    _, ev = legacy_modules(code)
    import data
    st, world, enc, _, comps = ev.load_state(str(pop), str(args.checkpoint), torch.device(args.device))
    if not args.smoke:
        assert st["args"]["seed"] in cfg["dictionary_seeds"]
        flags = dict(zip(cfg["train_argv"][::2], cfg["train_argv"][1::2], strict=True))
        assert all(str(st["args"][k.removeprefix("--").replace("-", "_")]) == v for k, v in flags.items())
        assert args.retention is not None
        retention = load_json(args.retention)
        retention_min = min(row["scores"]["all"]["retention"] for row in retention.values())
        assert len(retention) == 10
    else:
        retention_min = None
    discovery_inputs = args.discovery_inputs
    confirmation_inputs = args.confirmation_inputs
    assert sha256(discovery_inputs) == args.discovery_sha
    assert sha256(confirmation_inputs) == args.confirmation_sha
    args.out.mkdir(parents=True, exist_ok=False)
    # The archived selector is run anew because feature IDs have no alignment across seeds.
    scores = {}
    nominal = 16 if args.smoke else 128
    candidates, discovery_samples = select_candidates(world, enc, st["S0"], code, data,
                                                        per_digit=nominal, seed=2026122803, score_sink=scores)
    selection = dict(candidates=candidates, gate_function_associations=scores)
    write_json(args.out / "candidate_discovery.json", dict(selection=selection, input_cases=discovery_samples))
    draft = {}
    dev_samples = load_json(discovery_inputs)
    models = [5, 9] if args.smoke else list(world.models)
    function = args.function
    dev = next(row for row in dev_samples if row["function"] == function and row["digit"] == 4)
    limit = 6 if args.smoke else len(dev["valid"]["ER"])
    dev_g = freeze_inputs(world, enc, st, load_context(dev, data, limit), 4, data)
    for model in models:
        tap = world.taps[model]
        physical = []
        for matrix in tap.mats:
            physical.extend((*matrix, row["feature"]) for row in candidates[function]
                            if row["site"] == world.site_of[matrix[1]])
        if len(physical) >= 2:
            arms = [Arm(tap, comps, *values) for values in dev_g]
            draft[str(model)] = discovery(arms, physical, [], selection, function)
    plan = args.out / "plan.json"
    write_json(plan, draft)
    plan.chmod(0o444)
    digest = sha256(plan)
    sealed = load_json(plan)
    assert sha256(plan) == digest
    rows = []
    for record in load_json(confirmation_inputs):
        if record["function"] != function:
            continue
        digit = record["digit"]
        limit = 6 if args.smoke else len(record["valid"]["ER"])
        encoded = freeze_inputs(world, enc, st, load_context(record, data, limit), digit, data)
        for model in models:
            if str(model) not in sealed:
                rows.append(dict(model=model, digit=digit, chain=record["chain"], status="NO_DISCOVERY_GROUP"))
                continue
            tap = world.taps[model]
            arms = [Arm(tap, comps, *values) for values in encoded]
            raw = confirmation(arms, sealed[str(model)], check_edges=digit == 4)
            path = args.out / f"{function}_M{model}_d{digit}_r{record['chain']}.json"
            write_json(path, raw)
            rows.append(dict(model=model, digit=digit, chain=record["chain"], raw_sha256=sha256(path), **report_row(raw)))
            print(f"Replicated readout M{model}, digit {digit}", flush=True)
    write_json(args.out / "replication.json", dict(seed=st["args"]["seed"], function=function, smoke=args.smoke,
        code_commit=git_sha(), retained_all=retention_min is not None and retention_min >= .95,
        minimum_retention=retention_min, checkpoint_sha=args.checkpoint_sha,
        retained_plan_sha256=digest, discovery_inputs_sha256=args.discovery_sha,
        confirmation_inputs_sha256=args.confirmation_sha, rows=rows))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", required=True, type=Path)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--checkpoint-sha", required=True)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--discovery-inputs", required=True, type=Path)
    p.add_argument("--discovery-sha", required=True)
    p.add_argument("--confirmation-inputs", required=True, type=Path)
    p.add_argument("--confirmation-sha", required=True)
    p.add_argument("--retention", type=Path)
    p.add_argument("--function", default="one_step_carry", choices=("one_step_carry", "carry_propagation"))
    p.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if not re.fullmatch(r"[0-9a-f]{64}", args.checkpoint_sha):
        raise SystemExit("Provide the complete checkpoint digest")
    torch.set_num_threads(2)
    evaluate_seed(args)


if __name__ == "__main__":
    main()
