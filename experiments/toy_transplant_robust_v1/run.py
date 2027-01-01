"""Fit only context policies, develop a bounded set, and confirm one frozen choice."""
from __future__ import annotations

import argparse
import csv
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.toy_amplify_v1.cases import STRATA
from experiments.toy_amplify_v1.run import save_arrays
from experiments.toy_completion_v1.audit import sha256
from experiments.toy_distributed_v1.run import load_json
from experiments.toy_donor_guided_v1.fit import remember
from experiments.toy_m4_circuit_v1.common import write
from experiments.toy_recipient_adaptation_v1.verify import arrays
from experiments.toy_transplant_ceiling_v1.eval import causal, factorial, stratified
from experiments.toy_transplant_ceiling_v1.fit import QUERIES
from experiments.toy_transplant_ceiling_v1.study import read_case
from experiments.toy_transplant_v1.run import weights_signature

from .measure import (
    action_calibration,
    digit_effects,
    flatten,
    matched_diagnostics,
    measure,
    sequential_oracle,
)
from .policy import (
    INCUMBENT,
    Policy,
    RobustRuntime,
    annotated,
    calibration_state_metrics,
    design,
    fit_probes,
    save_policy,
)
from .study import BASE, HERE, PREVIOUS, initialize, splits

FAMILIES = ("confidence", "state", "scaling")


def old_review(out):
    p = PREVIOUS/"validation_attempts.csv"
    with p.open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["arm"] == "circuit"]
    assert len(rows) == 60 and len({r["candidate"] for r in rows}) == 60
    batches = defaultdict(list)
    for row in rows:
        batches[row["round"]].append(row)
    values = {"source":str(p),"sha256":sha256(p),"n":len(rows), "rounds":{k:{
        "n":len(v),"scopes":sorted({r["scope"] for r in v}),"gates":sorted({r["gate"] for r in v}),
        "highest_carry": max(v,key=lambda r:float(r["exact_carry"]))}
        for k,v in batches.items()}}
    write(out/"previous_review.json",values)


def dev_point(general, match, name, case):
    p = general[name]["digits"]
    exact = (p==case["truth"]).all(1)
    cat = case["category"]
    b = match[name]["digits"][:, :, 0]
    return {strat:float(exact[cat==i].mean()) for i,strat in enumerate(STRATA)} | {
        "carry":float(exact[cat>0].mean()),"false_s9":float((b[:,1]==1).mean()),
        "true_s9":float((b[:,4]==1).mean())}


def limits(metrics, incumbent, native):
    return {"no_carry":metrics["no_carry"]>=native["no_carry"]-.01,
            "one_step":metrics["one_step"]>=incumbent["one_step"],
            "mixed":metrics["mixed"]>=incumbent["mixed"],
            "false_s9":metrics["false_s9"]<incumbent["false_s9"],
            "true_s9":metrics["true_s9"]>=incumbent["true_s9"]-.05}


def choose(trials, incumbent, native):
    eligible = [r for r in trials if all(r["constraints"].values())]
    protective = [r for r in trials if all(r["constraints"][k] for k in ("no_carry","one_step","mixed"))]
    no_carry = [r for r in trials if r["constraints"]["no_carry"]]
    constrained = eligible or protective or no_carry or trials
    choice = max(constrained,key=lambda r:(r["metrics"]["carry"],-r["metrics"]["false_s9"],
                              r["metrics"]["true_s9"],-r["policy"]["cap"]))
    if set(choice["constraints"]) != set(limits(choice["metrics"],incumbent,native)):
        raise ValueError("Selection record has incompatible cohort constraints")
    return choice


def candidate_runs(rt, cases, original, out, smoke):
    records, leaders = [], {}
    incumbent, native = (original[k] for k in ("incumbent","native"))
    best = incumbent
    rounds = []
    stalls = 0
    for family in FAMILIES:
        candidates = design(family)
        if smoke:
            candidates = candidates[:2]
        plans = {x.name:(x,"circuit") for x in candidates}
        g, _, _ = measure(rt,cases["development"],plans)
        f, _, _ = measure(rt,cases["development_matched"],plans)
        trials = []
        for x in candidates:
            score = dev_point(g,f,x.name,cases["development"])
            trials.append({"policy":save_policy(x),"family":family,"metrics":score,
                           "constraints":limits(score,incumbent,native)})
        leader = choose(trials,incumbent,native)
        leaders[family] = leader
        ok = all(leader["constraints"].values()) and leader["metrics"]["carry"]>=best["carry"]+.005
        if ok:
            stalls = 0
            best = leader["metrics"]
        else:
            stalls += 1
        records.extend(trials)
        rounds.append({"family":family,"configurations":len(trials),"best":leader,
                       "advanced":ok,"consecutive_stalls":stalls})
        print("Development",family,"best",leader,"advance",ok,flush=True)
        save_arrays(out/f"dev_{family}_predictions.npz",
                    {f"{part}_{k}":v for part,arm in (("general",g),("matched",f)) for k,v in flatten(arm).items()})
        # All three families are required. A two-round stall terminates further tuning after the separate scaling test.
        if family == "scaling" and stalls>=2:
            break
    chosen = choose(records,incumbent,native)
    package = {"rounds":rounds,"best":chosen,"leaders":leaders,"attempts":records,"reference":original,
               "stop":"two_round_stall" if stalls>=2 else "bounded_three_families"}
    write(out/"development.json",package)
    return package


def contrast_tests(gen, fact):
    head = gen["best_vs_incumbent"]["carry"]
    group = gen["best_vs_native"]["no_carry"]
    match = fact["contrasts"]["incumbent"]
    stat = {"two_point_gain":head["difference"]["exact"]>=.02,
            "positive_paired_gain":head["ci95"]["exact"][0]>0.,
            "no_carry_within_one_point":group["ci95"]["exact"][0]>=-.01,
            "no_one_step_loss":gen["best_vs_incumbent"]["one_step"]["difference"]["exact"]>=0.,
            "no_mixed_loss":gen["best_vs_incumbent"]["mixed"]["difference"]["exact"]>=0.,
            "false_carry_lower":match["false_carry_sum9"]["ci95"][1]<0.,
            "true_propagation_within_five_points":match["true_propagation"]["ci95"][0]>=-.05,
            "beats_random":gen["best_vs_random"]["carry"]["ci95"]["exact"][0]>0.,
            "beats_recipient":gen["best_vs_recipient"]["carry"]["ci95"]["exact"][0]>0.}
    return {"checks":stat,"success":all(stat.values()),"target_60":head["edited"]["exact"]>=.60,
            "omission_trigger":stat["two_point_gain"] and stat["positive_paired_gain"]}


def diagnose(rt, data, cases, out):
    trace, storage = matched_diagnostics(rt,cases["development_matched"],data)
    saved = {"matched_diagnostic_predictions.npz":save_arrays(out/"matched_diagnostic_predictions.npz",storage)}
    oracle, choices = sequential_oracle(rt,cases["development"])
    saved["sequential_oracle.npz"] = save_arrays(out/"sequential_oracle.npz",{"digits":oracle,"choices":choices})
    vg, _, estimates = measure(rt,cases["development"],{"native":None,"incumbent":(INCUMBENT,"circuit")})
    vf, _, _ = measure(rt,cases["development_matched"],{"native":None,"incumbent":(INCUMBENT,"circuit")})
    saved["dev_reference_predictions.npz"] = save_arrays(out/"dev_reference_predictions.npz",
        {f"{part}_{k}":v for part,arm in (("general",vg),("matched",vf)) for k,v in flatten(arm).items()})
    truth = cases["development"]["truth"]
    includes = cases["development"]["category"]>0
    state = {q:{"joint":torch.from_numpy(estimates[:,i,0:1]),"confidence":torch.from_numpy(estimates[:,i,1:2]),
                "states":torch.from_numpy(estimates[:,i,2:])} for i,q in enumerate(QUERIES)}
    results = {"by_digit":digit_effects(cases["development"],vg),"matched":trace,
        "sequential_oracle_carry":float((oracle[includes]==truth[includes]).all(1).mean()),
        "sequential_oracle_no_carry":float((oracle[~includes]==truth[~includes]).all(1).mean()),
        "calibration_metrics":calibration_state_metrics(state,annotated(data,cases["development"]))}
    write(out/"diagnosis.json",results)
    print("Diagnostic",{"oracle_carry":results["sequential_oracle_carry"],"matched":trace},flush=True)
    return {k:dev_point(vg,vf,k,cases["development"]) for k in vg}, saved


def holdout(out, rt, lock):
    assert sha256(out/"test_seal.json") == lock["seal_sha256"]
    for name, h in load_json(out/"test_seal.json").items():
        if sha256(out/name)!=h:
            raise ValueError(f"Locked {name} changed")
    g, f = (read_case(out/f"test_{k}_inputs.npz") for k in ("general","matched"))
    winner = Policy(**lock["policy"])
    arms = {"native":None,"incumbent":(INCUMBENT,"circuit"),"best":(winner,"circuit"),
            "random":(winner,"random"),"recipient":(winner,"recipient")}
    arms.update({family:(Policy(**x),"circuit") for family,x in lock["diagnostic_family_winners"].items()})
    gp, audit, g_states = measure(rt,g,arms,capture_budget=True)
    fp, cube_audit, f_states = measure(rt,f,arms,capture_budget=True)
    files = {"general_predictions.npz":save_arrays(out/"general_predictions.npz",flatten(gp)|{"estimated_states":g_states}),
             "matched_predictions.npz":save_arrays(out/"matched_predictions.npz",flatten(fp)|{"estimated_states":f_states})}
    compares = [("best",a) for a in arms if a!="best"] + [(a,"native") for a in arms if a not in ("native","best")]
    gen = stratified(g,gp,compares)
    cube = factorial(f,fp,"best")
    verdict = contrast_tests(gen,cube)
    result = {"seed":lock["seed"],"general":gen,"matched":cube,"verdict":verdict,
              "budgets":{"general":audit,"matched":cube_audit},"hashes":files,"test_n":len(g["tokens"]),
              "matched_n":len(f["orientation"])}
    if verdict["omission_trigger"]:
        rt.policy = winner
        summary, raw = causal(rt,f,rt.incumbent,fp["best"])
        result["causal"] = summary
        files["causal_arrays.npz"] = save_arrays(out/"causal_arrays.npz",raw)
    return result


def run(args):
    torch.set_num_threads(4)
    out = args.out
    out.mkdir()
    old_choice = None
    if args.source is not None:
        if args.seed not in (3001,3002):
            raise ValueError("Replication is confined to the two existing other seeds")
        outcome = load_json(args.source/"result.json")
        old_choice = load_json(args.source/"freeze.json")
        assert outcome["verdict"]["success"] and (not old_choice["smoke"] or args.smoke)
        assert sha256(args.source/"freeze.json")==outcome["freeze_sha256"]
    elif args.seed != 3003:
        raise ValueError("Develop on seed 3003")
    data, actor, bank, adapter, original, seen, lineage = initialize(args.archive,args.weak_run,args.seed)
    if old_choice:
        for file in sorted(args.source.glob("*_inputs.npz")):
            remember(seen,arrays(file)["operands"],reverse=True)
    old_review(out)
    cases, files = splits(data,seen,out,args.smoke)
    rt = RobustRuntime(actor,bank,adapter,original)
    rt.model = fit_probes(rt,data,cases["fit"])
    rt.dose, action_raw = action_calibration(rt,cases["actions"],data)
    files["action_responses.npz"] = save_arrays(out/"action_responses.npz",action_raw)
    action_good = (action_raw["predictions"]==cases["actions"]["truth"][:,None,None,:])
    optimistic = np.stack([action_good[:,i,:,i].any(1) for i in range(5)] +
                          [(action_raw["predictions"][:,0,0,-1]==cases["actions"]["truth"][:,-1])],1)
    write(out/"action_calibration.json",{"oracle_recombined":{
        "carry":float(optimistic[cases["actions"]["category"]>0].all(1).mean()),
        "no_carry":float(optimistic[cases["actions"]["category"]==0].all(1).mean())},
        "pool_weights":{str(q): rt.dose[q]["pooled"].tolist() for q in QUERIES}})
    torch.save({"model":rt.model,"dose":rt.dose},out/"policy_model.pt")
    dev_artifacts = dict(files)
    if old_choice:
        winner, leaders = old_choice["policy"], {}
        stop = "fixed_policy_replication"
    else:
        baseline, diag = diagnose(rt,data,cases,out)
        dev_artifacts.update(diag)
        rounds = candidate_runs(rt,cases,baseline,out,args.smoke)
        winner = rounds["best"]["policy"]
        leaders = {k:v["policy"] for k,v in rounds["leaders"].items()}
        stop = rounds["stop"]
    freeze = {"seed":args.seed,"smoke":args.smoke,"base":BASE,"lineage":lineage,
              "source_commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
              "protocol_sha256":sha256(HERE/"PROTOCOL.md"),"policy":winner,
              "diagnostic_family_winners":leaders,"seal_sha256":sha256(out/"test_seal.json"),
              "model_sha256":sha256(out/"policy_model.pt"),"inputs_and_development":dev_artifacts,
              "stop":stop,"from_primary_freeze":sha256(args.source/"freeze.json") if old_choice else None}
    if not old_choice:
        freeze["development_sha256"] = sha256(out/"development.json")
    write(out/"freeze.json",freeze)
    (out/"freeze.json").chmod(0o444)
    print("Frozen prior to confirmation",winner,flush=True)
    result = holdout(out,rt,freeze)
    assert weights_signature(actor)==lineage["weights_sha256"]
    write(out/"result.json",result|{"freeze_sha256":sha256(out/"freeze.json"),
                                   "weight_identity_rechecked":True})
    print("Confirmation",args.seed,result["verdict"],flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("archive","weak-run","out"):
        parser.add_argument(f"--{key}",type=Path,required=True)
    parser.add_argument("--source",type=Path)
    parser.add_argument("--seed",type=int,default=3003)
    parser.add_argument("--smoke",action="store_true")
    run(parser.parse_args())
