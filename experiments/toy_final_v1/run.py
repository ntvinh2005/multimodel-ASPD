"""Evaluate one frozen hybrid and check overflow, provenance and magnitudes."""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import numpy as np
import torch

from experiments.toy_amplify_v1.run import save_arrays
from experiments.toy_completion_v1.audit import sha256
from experiments.toy_distributed_v1.run import load_json
from experiments.toy_donor_guided_v1.fit import remember
from experiments.toy_m4_circuit_v1.common import write
from experiments.toy_recipient_adaptation_v1.run import general_case
from experiments.toy_recipient_adaptation_v1.verify import arrays
from experiments.toy_split_carry_v1.cases import joined_cubes
from experiments.toy_transplant_ceiling_v1.eval import factorial, stratified
from experiments.toy_transplant_ceiling_v1.study import read_case
from experiments.toy_transplant_robust_v1.measure import flatten, measure
from experiments.toy_transplant_robust_v1.policy import INCUMBENT, Policy, RobustRuntime
from experiments.toy_transplant_robust_v1.study import initialize as initialize_robust
from experiments.toy_transplant_v1.run import reverse_heldout, weights_signature
from experiments.toy_transplant_verification_v1.run import CELLS, pack, save_inputs

BASE = "198a61c68f0a406e6066d62926f76ea99c4b2a37"
HERE = Path(__file__).parent
ROBUST = Path("experiments/toy_transplant_robust_v1/results/raw")
ARMS = ("native", "incumbent", "latest", "hybrid", "random")
HYBRID = Policy("final_hybrid")


def retained_overflow(accepted, newer):
    """Retain all accepted scales at query 12, including per-role overrides."""
    def query(key):
        return key[0] if isinstance(key, tuple) else key

    return {k: v for k, v in newer.items() if query(k) != 12} | {
        k: v for k, v in accepted.items() if query(k) == 12}


class FinalRuntime(RobustRuntime):
    def scales(self, estimated, rule):
        if rule != HYBRID:
            return super().scales(estimated, rule)
        return retained_overflow(super().scales(estimated, INCUMBENT), super().scales(estimated, self.newer))


def initialize(archive, weak):
    data, actor, bank, fixed, accepted, seen, recorded = initialize_robust(archive, weak, 3003)
    frozen, result = (load_json(ROBUST / f"{f}.json") for f in ("freeze", "result"))
    assert sha256(ROBUST / "freeze.json") == result["freeze_sha256"] and not frozen["smoke"]
    assert recorded == frozen["lineage"] and result["weight_identity_rechecked"]
    fitted = ROBUST / "policy_model.pt"
    assert sha256(fitted) == frozen["model_sha256"]
    context = torch.load(fitted, weights_only=True, map_location="cpu")
    newer = Policy(**frozen["policy"])
    assert newer.name == "chain_with_positions"
    runtime = FinalRuntime(actor, bank, fixed, accepted, model=context["model"], dose=context["dose"])
    runtime.newer = newer
    assert set(p for _, _, p in runtime.template(accepted, "circuit")) == {12, 13, 14, 15, 16}
    for path in sorted(ROBUST.glob("*_inputs.npz")):
        recorded["older_inputs"][str(path)] = sha256(path)
        remember(seen, arrays(path)["operands"], reverse=True)
    return data, runtime, seen, {"base": BASE, "source": recorded, "new_policy_sha256": sha256(fitted),
                                 "new_freeze_sha256": sha256(ROBUST / "freeze.json"), "latest": frozen["policy"]}


def seal(data, seen, out, smoke):
    ns, nm = (12, 8) if smoke else (1024, 512)
    general = general_case(reverse_heldout(data), ns, "confirmation", 5107907, seen)
    joined = joined_cubes(data, nm, 5, 5107921, seen, shams=False, max_batches=20000, max_source_delta=9)
    ops = torch.stack([torch.stack(joined["cells"][c], dim=-1) for c in CELLS], 1)
    matched = pack(data, ops)
    matched["orientation"] = joined["source_changed_d"].numpy()
    return {key: save_inputs(out / f"{key}_inputs.npz", case)
            for key, case in (("general", general), ("matched", matched))}


def overflow_identity(measured):
    a, b = (measured[k]["overflow"] for k in ("incumbent", "hybrid"))
    same = np.equal(a.view(np.uint32), b.view(np.uint32)).all(-1)
    equal_pred = measured["incumbent"]["digits"][..., 0] == measured["hybrid"]["digits"][..., 0]
    return {"inputs": int(same.size), "identical_logits": int(same.sum()),
            "identical_predictions": int(equal_pred.sum()), "all_bit_exact": bool(same.all())}


def decision(general, conditional, equality):
    carry = general["hybrid_vs_incumbent"]["carry"]
    local = conditional["contrasts"]["incumbent"]
    checks = {
        "overflow_bit_exact": all(recount["all_bit_exact"] for recount in equality.values()),
        "gain_at_least_two_points": carry["difference"]["exact"] >= .02,
        "paired_gain_positive": carry["ci95"]["exact"][0] > 0.,
        "no_additional_false_carry": local["false_carry_sum9"]["mean"] <= 0.,
        "true_carry_within_five_points": local["true_propagation"]["ci95"][0] >= -.05,
        "no_carry_within_one_point": general["hybrid_vs_native"]["no_carry"]["ci95"]["exact"][0] >= -.01,
        "one_step_gain_retained": general["hybrid_vs_incumbent"]["one_step"]["ci95"]["exact"][0] > 0.,
        "mixed_gain_retained": general["hybrid_vs_incumbent"]["mixed"]["ci95"]["exact"][0] > 0.,
    }
    return {"accept": all(checks.values()), "checks": checks}


def run(args):
    torch.set_num_threads(4)
    out = args.out
    out.mkdir()
    data, rt, seen, history = initialize(args.archive, args.weak_run)
    frozen = {"seed": 3003, "smoke": args.smoke, "history": history, "fixed_policy": {"12": "incumbent",
                  "13–16": "chain_with_positions"},
              "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
              "protocol_sha256": sha256(HERE / "PROTOCOL.md"), "inputs": seal(data, seen, out, args.smoke)}
    write(out / "freeze.json", frozen)
    (out / "freeze.json").chmod(0o444)
    print("Sealed before any scoring", frozen["inputs"], flush=True)
    arms = {"native": None, "incumbent": (INCUMBENT, "circuit"), "latest": (rt.newer, "circuit"),
            "hybrid": (HYBRID, "circuit"), "random": (HYBRID, "random")}
    cases, predictions, budgets, equality, files = {}, {}, {}, {}, {}
    for part, expected in frozen["inputs"].items():
        path = out / f"{part}_inputs.npz"
        assert sha256(path) == expected
        cases[part] = read_case(path)
        values, budgets[part], _ = measure(rt, cases[part], arms, capture_budget=True)
        predictions[part] = values
        equality[part] = overflow_identity(values)
        name = f"{part}_predictions.npz"
        files[name] = save_arrays(out / name, flatten(values))
    if not all(item["all_bit_exact"] for item in equality.values()):
        write(out / "overflow_discrepancy.json", equality)
        raise ValueError("Frozen hybrid changed accepted overflow logits")
    comparisons = [("hybrid", arm) for arm in ARMS if arm != "hybrid"] + [
        (arm, "native") for arm in ARMS if arm not in ("native", "hybrid")]
    gen = stratified(cases["general"], predictions["general"], comparisons)
    cond = factorial(cases["matched"], predictions["matched"], "hybrid")
    assert weights_signature(rt.actor) == history["source"]["weights_sha256"]
    report = {"general": gen, "matched": cond, "norms": budgets, "identity": equality,
              "verdict": decision(gen, cond, equality), "hashes": files,
              "freeze_sha256": sha256(out / "freeze.json"), "weights_rechecked": True}
    write(out / "result.json", report)
    print("Confirmed", report["verdict"], "identity", equality, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "weak-run", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args())
