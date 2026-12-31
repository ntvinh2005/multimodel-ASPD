"""Iterative CPU development followed by one sealed arithmetic confirmation."""
import argparse
import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from experiments.toy_amplify_v1.run import save_arrays
from experiments.toy_completion_v1.audit import sha256
from experiments.toy_distributed_v1.run import load_json
from experiments.toy_m4_circuit_v1.common import write
from experiments.toy_transplant_v1.run import weights_signature

from .engine import BASELINE, NATIVE, Plan, Runtime
from .eval import brief, budget_audit, causal, diagnosed, factorial, stratified
from .fit import fit
from .study import BASE, HERE, holdouts, initialize, labels, read_case

DIRECT = Plan("direct_m4")


def diagnostic(runtime, data, dev, cube, out):
    specs = [
        NATIVE, DIRECT, BASELINE, Plan("oracle_conditional", gate="oracle"),
        Plan("oracle_receiver", scope="receiver", gate="oracle"),
        Plan("sender_only", scope="sender"), Plan("transit_only", scope="transit"),
        Plan("receiver_only", scope="receiver"), Plan("relay_only", scope="relay"),
        Plan("receiver_relay", scope="receiver_relay"),
    ]
    arms = {spec.name: (spec, "circuit") for spec in specs}
    g = runtime.batch(dev, arms, oracle=labels(data, dev)["carry"])
    m = runtime.batch(cube, arms, oracle=labels(data, cube)["carry"])
    value = diagnosed(dev, g)
    value["match"] = factorial(cube, m, "oracle_conditional")
    value["plans"] = [x.json() for x in specs]
    write(out / "diagnostics.json", value)
    raw = {f"{mode}_{key}_{name}": v for mode, rows in (("general", g), ("matched", m))
           for key, summary in rows.items() for name,v in summary.items()}
    save_arrays(out / "diagnostic_predictions.npz", raw)
    return value


def candidates(number, incumbent, best_alignment, need_multi):
    if number == 1:
        return [Plan(f"gate_{gate}_{threshold}", gate=gate, threshold=threshold)
                for gate in ("archived", "donor", "recipient", "joint") for threshold in (.45, .65)]
    if number == 2:
        use = incumbent.gate if incumbent.gate != "always" else "joint"
        plans = [Plan(f"alignment_{kind}", scope="receiver_relay", mapping=kind)
                 for kind in ("orthogonal", "ridge", "contrast")]
        return plans + [Plan(f"confidence_{kind}_{scale}", scope="receiver_relay", mapping=kind,
                             gate=use, scaling="probability", strength=scale)
                        for kind in ("old", "contrast", "ridge") for scale in (1.25, 2.)]
    if number == 3 and need_multi:
        pool = [Plan(f"multi_{kind}_{gate}_{size}", scope="multi", mapping=kind, gate=gate,
                     strength=size, relay=.75)
                for kind in dict.fromkeys((best_alignment.mapping, "contrast", "ridge"))
                if kind != "old" for gate in ("joint", "recipient", "always") for size in (.85, 1.35)]
        return pool + [
            Plan("multi_front_contrast", scope="multi", mapping="contrast", gate="recipient",
                 strength=1.25, positions=(12, 13, 14)),
            Plan("routed_reference_paths", gate="routed", relay=.75),
        ]
    if number in (3, 4):
        return [Plan(f"path_{mapping}_{scope}_{relay}", scope=scope, mapping=mapping, gate="routed",
                     strength=1.25, relay=relay)
                for mapping in dict.fromkeys((best_alignment.mapping, "contrast"))
                for scope in ("full", "receiver_relay", "receiver") for relay in (.5, 1.) if scope != "receiver" or relay == 1.]
    if incumbent.scope.startswith("multi"):
        focused = [replace(incumbent, name=f"focus_{positions}", positions=positions)
                   for positions in ((12, 13), (12, 13, 14), (12, 13, 14, 15), (13, 14, 15, 16))]
    else:
        focused = []
    return focused + [replace(incumbent, name=f"refine_{level}_{relay}", strength=incumbent.strength*level, relay=relay)
            for level in (.75, 1., 1.25) for relay in (.35, .75, 1.25)]


def choose(rows, incumbent, minimum):
    safe = [row for row in rows if row["scores"]["circuit"]["no_carry"] >= minimum]
    if not safe:
        return None
    winner = max(safe, key=lambda row: (row["scores"]["circuit"]["carry"],
                                       row["scores"]["circuit"]["no_carry"], -row["plan"]["strength"]))
    return winner if winner["scores"]["circuit"]["carry"] >= incumbent+.005 else None


def weak_only(plan):
    return replace(plan, gate="recipient") if plan.gate != "always" else plan


def development(runtime, dev, cue, out, smoke):
    before = cue["arms"]["native"]["exact"]
    baseline = cue["arms"]["previous_static"]["exact"]
    incumbent = BASELINE if baseline["no_carry"] >= before["no_carry"]-.01 else NATIVE
    best = baseline if incumbent is BASELINE else before
    leading = Plan("orthogonal", scope="receiver_relay", mapping="orthogonal")
    rounds, attempts = [], []
    failures = 0
    # Advance to other queries when non-overflow errors are common and at least one
    # modeled overflow-only edit still leaves substantial headroom in other digits.
    multi = cue["native_has_nonoverflow_error"] > .20*cue["carry_cases"]
    for round_no in range(1, 6):
        specs = candidates(round_no, incumbent, leading, multi)
        if smoke:
            specs = specs[:2]
        arms = {f"{spec.name}:{bank}": (weak_only(spec) if bank == "recipient" else spec, bank)
                for spec in specs for bank in ("circuit","random","recipient")}
        scores = runtime.batch(dev, arms)
        records = [{"plan": spec.json(), "scores": {bank: brief(scores[f"{spec.name}:{bank}"], dev)
                    for bank in ("circuit", "random", "recipient")}} for spec in specs]
        if round_no == 2:
            eligible = [r for r in records if r["plan"]["mapping"] != "old"]
            leading = Plan(**max(eligible, key=lambda r: r["scores"]["circuit"]["carry"])["plan"])
        chosen = choose(records, best["carry"], before["no_carry"]-.01)
        if chosen:
            incumbent = Plan(**chosen["plan"])
            best = chosen["scores"]["circuit"]
            failures = 0
        else:
            failures += 1
        attempts.extend(records)
        rounds.append({"round": round_no, "accepted": chosen is not None,
                       "consecutive_failures": failures, "incumbent": incumbent.json(),
                       "incumbent_dev": best, "attempts": records})
        print("Development", round_no, len(records), "incumbent", incumbent.name, best, "stalls", failures, flush=True)
        write(out / "development.json", {"rounds": rounds, "multi_from_diagnostic": multi})
        save_arrays(out / f"development_round_{round_no}.npz", {k: v["digits"] for k,v in scores.items()})
        if failures >= 3:
            break
    # Report the strongest development-selected random and recipient controls as well as matched counterparts.
    def pick_control(arm):
        safe = [r for r in attempts if r["scores"][arm]["no_carry"] >= before["no_carry"]-.01]
        best_control = max(safe or attempts, key=lambda r: r["scores"][arm]["carry"])
        return best_control["plan"]
    reason = "three_consecutive_stalls" if failures >= 3 else "five_round_cpu_budget"
    return {"best": incumbent.json(), "best_dev": best, "rounds": len(rounds), "stop": reason,
            "best_random": pick_control("random"), "best_recipient": pick_control("recipient")}


def flat_arrays(arms):
    return {f"{a}_{k}": v for a, fields in arms.items() for k,v in fields.items()}


def confirmation(runtime, out, lock, seed=3003):
    frozen = lock["plans"]
    settings = {"native": (NATIVE, "circuit"), "direct_m4": (DIRECT, "direct"),
                "previous_static": (BASELINE, "circuit"), "best": (Plan(**frozen["best"]), "circuit"),
                "matched_random": (Plan(**frozen["best"]), "random"),
                "matched_recipient": (Plan(**frozen["best"]), "recipient"),
                "selected_random": (Plan(**frozen["best_random"]), "random"),
                "selected_recipient": (weak_only(Plan(**frozen["best_recipient"])), "recipient")}
    if settings["best"][0].scope.startswith("multi"):
        settings["matched_direct"] = (settings["best"][0], "direct")
    sealed = load_json(out / "sealed_inputs.json")
    for k,h in sealed.items():
        if sha256(out / f"test_{k}.npz") != h:
            raise ValueError("Sealed input digest changed")
    test, cube = (read_case(out / f"test_{k}.npz") for k in ("general", "matched"))
    if any(plan.gate == "oracle" for plan, _ in settings.values()):
        raise ValueError("Oracle in frozen confirmation arms")
    scored, match = runtime.batch(test, settings), runtime.batch(cube, settings)
    files = {"general_predictions.npz": save_arrays(out / "general_predictions.npz", flat_arrays(scored)),
             "matched_predictions.npz": save_arrays(out / "matched_predictions.npz", flat_arrays(match))}
    contrast = [("best", a) for a in settings if a != "best"]
    contrast += [(a,"native") for a in settings if a not in ("best", "native")]
    scores = stratified(test, scored, contrast)
    cond = factorial(cube, match, "best")
    checks = causal(runtime, cube, settings["best"][0], match["best"])
    budget = budget_audit(runtime, test, settings["best"][0],
                         ("circuit", "random", "recipient", "direct"))
    files["causal_arrays.npz"] = save_arrays(out / "causal_arrays.npz", checks[1])
    gain = scores["best_vs_native"]["carry"]
    require = ("native", "direct_m4", "matched_random", "matched_recipient", "selected_random",
               "selected_recipient", *(("matched_direct",) if "matched_direct" in settings else ()))
    preserved = scores["best_vs_native"]["no_carry"]["ci95"]["exact"][0] >= -.01
    superior = all(scores[f"best_vs_{name}"]["carry"]["ci95"]["exact"][0] > 0. for name in require)
    tiers = {name: preserved and superior and gain["difference"]["exact"] >= floor
             for name,floor in (("moderate", .05), ("substantial", .10), ("major", .20))}
    print("Primary confirmed", seed, gain["difference"]["exact"], gain["ci95"]["exact"],
          "tiers", tiers, flush=True)
    prefix = {}
    n_subset = 256
    picks = np.concatenate([np.flatnonzero(test["category"] == i)[:n_subset] for i in range(7)])
    small = {k: v[picks] for k,v in test.items()}
    for mode in ("teacher", "autoregressive"):
        subset = ("native", "direct_m4", "previous_static", "best", "matched_random", "matched_recipient")
        output = {k: {"digits": runtime.prefix(small, *settings[k], mode)} for k in subset}
        prefix[mode] = stratified(small, output, [("best",a) for a in subset if a != "best"])
        files[f"{mode}_predictions.npz"] = save_arrays(out / f"{mode}_predictions.npz",
                                                      {"rows": picks, **flat_arrays(output)})
        print("Prefix assay", mode, brief(output["best"],small), flush=True)
    return {"seed": seed, "general": scores, "matched": cond, "causal": checks[0],
            "prefix": prefix, "budget": budget, "tiers": tiers, "preserved_no_carry": preserved,
            "superior_to_controls": superior, "hashes": files, "confirm_n": len(test["tokens"]),
            "matched_tuples": len(cube["orientation"])}


def run(args):
    torch.set_num_threads(4)
    out = args.out
    out.mkdir()
    data, actor, banks, source, seen, history = initialize(args.archive, args.weak_run)
    native_hash = weights_signature(actor)
    dev, cube = holdouts(data, seen, out, args.smoke)
    store = fit(args.archive, data, actor, banks, source, out, args.smoke)
    runtime = Runtime(actor, banks, store)
    cue = diagnostic(runtime, data, dev, cube, out)
    print("Diagnostics", {"capability_reference": cue["reference"],
                          "overflow_oracle_ceiling": cue["arms"]["previous_static"]["overflow_only_ceiling"],
                          "oracle_choice": cue["oracle_choice_among_tested_arms"]}, flush=True)
    plan = development(runtime, dev, cue, out, args.smoke)
    lock = {"seed": 3003, "base": BASE, "source_commit": subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True).strip(), "plans": plan,
        "protocol_sha256": sha256(HERE / "PROTOCOL.md"), "older_inputs": history,
        "weights_sha256": native_hash, "weak": source["weak"]["checkpoint"],
        "prior_donor_checkpoint": source["lineage"]["checkpoint_sha256"],
        "adapters_sha256": sha256(out / "adapters.pt"),
        "development_sha256": sha256(out / "development.json"),
        "sealed_inputs_sha256": sha256(out / "sealed_inputs.json"), "smoke": args.smoke}
    write(out / "freeze.json", lock)
    (out / "freeze.json").chmod(0o444)
    print("Frozen", plan, flush=True)
    result = confirmation(runtime, out, lock)
    assert native_hash == weights_signature(actor)
    write(out / "result.json", result | {"frozen_sha256": sha256(out / "freeze.json")})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "weak-run", "out"):
        p.add_argument(f"--{key}", required=True, type=Path)
    p.add_argument("--smoke", action="store_true")
    run(p.parse_args())
