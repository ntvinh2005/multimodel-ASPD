"""Recount selected methods, held-out scores, and causal effects from sealed arrays."""
from pathlib import Path

import numpy as np
import torch

from experiments.toy_amplify_v1.cases import targets
from experiments.toy_completion_v1.audit import sha256
from experiments.toy_completion_v1.cases import case_id
from experiments.toy_distributed_v1.run import load_json
from experiments.toy_recipient_adaptation_v1.verify import arrays

from .engine import BASELINE, NATIVE, Plan, Runtime
from .eval import brief, causal_summary, diagnosed, factorial, stratified
from .run import choose
from .study import HERE, initialize, read_case


def scores(raw, names, overflow=True):
    fields = ("digits", "overflow") if overflow else ("digits",)
    return {k: {f: raw[f"{k}_{f}"] for f in fields} for k in names}


def check_rows(data, case, seen, split, reverse=False):
    op = torch.from_numpy(case["operands"]).long().reshape(-1, 5, 2)
    d,e = op.unbind(-1)
    assert data.in_split(d, e, split).all()
    if reverse:
        assert data.in_split(e, d, split).all()
    keys = {case_id(a,b) for a,b in zip(d,e,strict=True)}
    assert len(keys) == len(d) and keys.isdisjoint(seen)
    seen.update(keys)
    target, prop, _ = targets(data, op)
    assert np.array_equal(case["tokens"], data.tokens(d,e))
    assert np.array_equal(case["truth"].reshape(-1, 6), target)
    assert np.array_equal(case["prop"].reshape(-1, 6), prop)


def verify_development(raw, report, case, cue, selected):
    native = cue["arms"]["native"]["exact"]
    baseline = cue["arms"]["previous_static"]["exact"]
    champion = BASELINE if baseline["no_carry"] >= native["no_carry"]-.01 else NATIVE
    current = baseline if champion is BASELINE else native
    stalls = 0
    rounds = report["rounds"]
    for stage in rounds:
        num = stage["round"]
        raw_scores = arrays(raw / f"development_round_{num}.npz")
        for record in stage["attempts"]:
            for arm in ("circuit", "random", "recipient"):
                assert brief(raw_scores[f'{record["plan"]["name"]}:{arm}'], case) == record["scores"][arm]
        winner = choose(stage["attempts"], current["carry"], native["no_carry"]-.01)
        assert stage["accepted"] == (winner is not None)
        if winner is not None:
            champion = Plan(**winner["plan"])
            current = winner["scores"]["circuit"]
            stalls = 0
        else:
            stalls += 1
        assert stalls == stage["consecutive_failures"]
        assert {**champion.json(), "positions": list(champion.positions)} == stage["incumbent"]
    assert selected["best"] == rounds[-1]["incumbent"]
    assert len(rounds) == selected["rounds"] and (stalls == 3 or len(rounds) == 5)


def verify(raw, archive, weak):
    torch.set_num_threads(4)
    data, actor, banks, source, seen, earlier = initialize(archive, weak)
    info = {f: load_json(raw / f"{f}.json") for f in
            ("sealed_inputs", "freeze", "development", "diagnostics", "result")}
    seal, lock, result = (info[f] for f in ("sealed_inputs", "freeze", "result"))
    assert not lock["smoke"]
    assert lock["older_inputs"] == earlier and lock["weak"] == source["weak"]["checkpoint"]
    assert sha256(Path(source["weak"]["checkpoint_path"])) == lock["weak"]["weights_sha256"]
    for k, file in (("protocol", HERE/"PROTOCOL.md"), ("adapters", raw/"adapters.pt"),
                    ("development", raw/"development.json"), ("sealed_inputs", raw/"sealed_inputs.json")):
        assert sha256(file) == lock[f"{k}_sha256"]
    assert sha256(raw/"freeze.json") == result["frozen_sha256"]
    for name, expected in result["hashes"].items():
        assert sha256(raw/name) == expected
    for side, expected in seal.items():
        assert sha256(raw/f"test_{side}.npz") == expected
    cases = {name: read_case(raw / f"{name}.npz") for name in
             ("test_general", "test_matched", "dev_general", "dev_matched")}
    for name, case in cases.items():
        check_rows(data, case, seen, "validation" if name == "dev_general" else "confirmation",
                   reverse=name == "test_general")
    general, matched = cases["test_general"], cases["test_matched"]
    assert np.array_equal(np.bincount(general["category"]), [1024]*7)
    n = result["matched_tuples"]
    cube = matched["operands"].reshape(n, 2, 3, 5, 2)
    assert n == 512 and matched["orientation"].sum() == n//2
    assert (cube[:, :, :, 1:4].sum(-1) == 9).all()
    assert (cube[:, :, :, 1:4] == cube[:, :1, :1, 1:4]).all()
    assert (cube[:, :, :, 4].sum(-1) == [8,9,10]).all()
    assert (cube[:, 0, :, 4] == cube[:, 1, :, 4]).all()
    assert (cube[:, :, :, 0] == cube[:, :, :1, 0]).all()
    assert ((cube[:, :, :, 0].sum(-1) >= 10) == [[[False],[True]]]).all()
    assert np.array_equal(matched["truth"][:, :, 0], np.tile([0,0,1,0,1,1], (n,1)))
    dg = arrays(raw/"diagnostic_predictions.npz")
    ds = {k.removeprefix("general_"): v for k,v in dg.items() if k.startswith("general_")}
    cue = info["diagnostics"]
    raw_diagnostic = scores(ds, cue["arms"])
    assert diagnosed(cases["dev_general"], raw_diagnostic) == {k:cue[k] for k in diagnosed(
        cases["dev_general"], raw_diagnostic)}
    verify_development(raw, info["development"], cases["dev_general"], cue, lock["plans"])

    arms = result["matched"]["arms"]
    g = scores(arrays(raw/"general_predictions.npz"), arms)
    f = scores(arrays(raw/"matched_predictions.npz"), arms)
    for arm in arms:
        assert np.array_equal(g[arm]["overflow"].argmax(-1), g[arm]["digits"][:,0])
        assert np.array_equal(f[arm]["overflow"].argmax(-1), f[arm]["digits"][:,:,0])
    pairs = [name.split("_vs_") for name in result["general"]]
    assert stratified(general, g, pairs) == result["general"]
    assert factorial(matched, f, "best") == result["matched"]
    selected = Plan(**lock["plans"]["best"])
    assert selected.gate != "oracle"
    runtime = Runtime(actor, banks, torch.load(raw/"adapters.pt", map_location="cpu", weights_only=True))
    layout = {group: [k for k in runtime.template(selected,"circuit") if runtime.role(k) == group]
              for group in ("sender", "transit", "receiver", "relay")}
    assert causal_summary(arrays(raw/"causal_arrays.npz"), matched, f["best"], layout) == result["causal"]
    for mode, expected in result["prefix"].items():
        payload = arrays(raw/f"{mode}_predictions.npz")
        indices = payload["rows"]
        case = {k:v[indices] for k,v in general.items()}
        available = [k.removesuffix("_digits") for k in payload if k.endswith("_digits")]
        names = [tag.split("_vs_") for tag in expected]
        assert stratified(case, scores(payload, available, overflow=False), names) == expected
    return {"status": "PASS", "execution_commit": lock["source_commit"],
            "seals_and_data_splits_verified": True, "matching_arithmetic_verified": True,
            "development_choices_recounted": True, "paired_metrics_recounted": True,
            "oracle_excluded_from_confirmation": True, "finite_and_prefix_results_recounted": True,
            "n_general": len(general["tokens"]), "n_matched": n}


def verify_replication(primary, replication, archive, weak):
    data, actor, banks, old, seen, _ = initialize(archive, weak)
    lock = load_json(primary/"freeze.json")
    expected = load_json(primary/"result.json")
    plan = load_json(replication/"replication_plan.json")
    seal = load_json(replication/"sealed_inputs.json")
    assert expected["tiers"]["substantial"] and plan["plans"] == lock["plans"]
    assert sha256(primary/"freeze.json") == plan["primary_freeze_sha256"]
    assert sha256(primary/"result.json") == plan["primary_result_sha256"]
    assert sha256(replication/"sealed_inputs.json") == plan["sealed_inputs_sha256"]
    for name in ("dev_general", "dev_matched", "test_general", "test_matched"):
        case = read_case(primary/f"{name}.npz")
        ops = torch.from_numpy(case["operands"]).long().reshape(-1,5,2)
        for d,e in zip(*ops.unbind(-1),strict=True):
            seen.update((case_id(d,e),case_id(e,d)))
    for k, digest in seal.items():
        assert sha256(replication/f"test_{k}.npz") == digest
    g_case,m_case = (read_case(replication/f"test_{k}.npz") for k in ("general", "matched"))
    check_rows(data, g_case, seen, "confirmation", reverse=True)
    check_rows(data, m_case, seen, "confirmation")
    assert np.array_equal(np.bincount(g_case["category"]), [1024]*7)
    assert m_case["orientation"].sum() == 256 and len(m_case["orientation"]) == 512
    selected = Plan(**lock["plans"]["best"])
    runs = {}
    for seed in ("3001", "3002"):
        path = replication/f"seed-{seed}"
        freeze, result = (load_json(path/f"{f}.json") for f in ("freeze","result"))
        assert freeze["plans"] == plan["plans"] and str(freeze["seed"]) == seed
        assert freeze["weak"] == plan["receipts"][seed]
        assert sha256(weak / freeze["weak"]["weights"]) == freeze["weak"]["weights_sha256"]
        assert sha256(replication/"replication_plan.json") == freeze["global_replication_plan_sha256"]
        assert sha256(path/"adapters.pt") == freeze["adapters_sha256"]
        assert sha256(path/"freeze.json") == result["frozen_sha256"]
        for name,digest in result["hashes"].items():
            assert sha256(path/name) == digest
        for k,digest in seal.items():
            assert sha256(path/f"test_{k}.npz") == digest
        arms = result["matched"]["arms"]
        f = scores(arrays(path/"matched_predictions.npz"), arms)
        g = scores(arrays(path/"general_predictions.npz"), arms)
        assert stratified(g_case, g, [k.split("_vs_") for k in result["general"]]) == result["general"]
        assert factorial(m_case, f, "best") == result["matched"]
        blob = torch.load(path/"adapters.pt", weights_only=True, map_location="cpu")
        rt = Runtime(actor, banks, blob)
        layout = {kind: [s for s in rt.template(selected, "circuit") if rt.role(s) == kind]
                  for kind in ("sender","transit","receiver","relay")}
        assert causal_summary(arrays(path/"causal_arrays.npz"), m_case, f["best"], layout) == result["causal"]
        for mode, summary_rows in result["prefix"].items():
            fields = arrays(path/f"{mode}_predictions.npz")
            picks = fields["rows"]
            c = {k:v[picks] for k,v in g_case.items()}
            available = [k.removesuffix("_digits") for k in fields if k.endswith("_digits")]
            assert stratified(c, scores(fields, available, overflow=False),
                              [k.split("_vs_") for k in summary_rows]) == summary_rows
        runs[seed] = result
    return ({"status": "PASS", "seeds": list(runs), "frozen_method_identical": True,
             "fresh_shared_inputs_recounted": True, "n_general": len(g_case["tokens"]),
             "n_matched": len(m_case["orientation"])}, runs)
