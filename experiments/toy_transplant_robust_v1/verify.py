"""Independent arithmetic, selection and matched-control recount."""

import numpy as np
import torch

from experiments.toy_completion_v1.audit import sha256
from experiments.toy_distributed_v1.run import load_json
from experiments.toy_donor_guided_v1.fit import remember
from experiments.toy_recipient_adaptation_v1.verify import arrays
from experiments.toy_transplant_ceiling_v1.eval import causal_summary, factorial, stratified
from experiments.toy_transplant_ceiling_v1.study import read_case
from experiments.toy_transplant_ceiling_v1.verify import check_rows, scores

from .measure import digit_effects
from .policy import Policy, RobustRuntime
from .run import FAMILIES, choose, contrast_tests, dev_point, limits
from .study import HERE, initialize


def unpack(path, names):
    fields = arrays(path)
    return scores(fields, names)


def matched_geometry(case, n):
    a = case["operands"].reshape(n,2,3,5,2)
    assert case["orientation"].sum()==n//2
    assert (a[:,:,:,1:4].sum(-1)==9).all()
    assert (a[:,:,:,1:4]==a[:,:1,:1,1:4]).all()
    assert (a[:,:,:,4].sum(-1)==[8,9,10]).all()
    assert (a[:,0,:,4]==a[:,1,:,4]).all()
    assert (a[:,:,:,0]==a[:,:,:1,0]).all()
    assert ((a[:,:,:,0].sum(-1)>=10)==[[[False],[True]]]).all()
    assert np.array_equal(case["truth"][:,:,0],np.tile([0,0,1,0,1,1],(n,1)))


def development(raw, lock, cases):
    ledger = load_json(raw/"development.json")
    assert sha256(raw/"development.json")==lock["development_sha256"]
    dev = cases["development"]
    reference = {}
    base = arrays(raw/"dev_reference_predictions.npz")
    for k in ("native","incumbent"):
        parts = {phase:scores({name.removeprefix(phase+"_"): x for name,x in base.items()
                               if name.startswith(phase+"_")},[k]) for phase in ("general","matched")}
        reference[k] = dev_point(parts["general"],parts["matched"],k,dev)
    assert reference == ledger["reference"]
    base_g = scores({name.removeprefix("general_"): v for name,v in base.items() if name.startswith("general_")},
                    ("native","incumbent"))
    assert digit_effects(dev, base_g)==load_json(raw/"diagnosis.json")["by_digit"]
    tried = []
    for family in FAMILIES:
        predictions = arrays(raw/f"dev_{family}_predictions.npz")
        trials = [item for item in ledger["attempts"] if item["family"]==family]
        names = [entry["policy"]["name"] for entry in trials]
        g, f = (scores({name.removeprefix(pref+"_"):x for name,x in predictions.items()
                         if name.startswith(pref+"_")},names) for pref in ("general","matched"))
        for item in trials:
            metrics = dev_point(g,f,item["policy"]["name"],dev)
            assert metrics == item["metrics"]
            assert limits(metrics,reference["incumbent"],reference["native"])==item["constraints"]
        best = choose(trials,reference["incumbent"],reference["native"])
        assert best==ledger["leaders"][family]
        assert best["policy"]==lock["diagnostic_family_winners"][family]
        tried.extend(trials)
    assert len(tried)==18
    final = choose(tried,reference["incumbent"],reference["native"])
    assert final["policy"]==lock["policy"]
    trace = load_json(raw/"diagnosis.json")["matched"]
    diagnostic = arrays(raw/"matched_diagnostic_predictions.npz")
    false = diagnostic["incumbent"][:,1,0]==1
    mask = diagnostic["gate_active"][:,1,0]
    assert int((false&mask).sum())==trace["false_among_gate_on"]
    assert int((false&~mask).sum())==trace["false_among_gate_off"]


def verify(raw, archive, weak, source=None):
    torch.set_num_threads(4)
    lock, result = (load_json(raw/f"{k}.json") for k in ("freeze","result"))
    seed = lock["seed"]
    data, actor, bank, adapter, plan, seen, origin = initialize(archive,weak,seed)
    assert lock["lineage"]==origin and result["weight_identity_rechecked"]
    assert not lock["smoke"] and sha256(raw/"freeze.json")==result["freeze_sha256"]
    assert sha256(HERE/"PROTOCOL.md")==lock["protocol_sha256"]
    assert sha256(raw/"policy_model.pt")==lock["model_sha256"]
    assert sha256(raw/"test_seal.json")==lock["seal_sha256"]
    if source:
        expected = load_json(source/"freeze.json")
        assert sha256(source/"freeze.json")==lock["from_primary_freeze"]
        assert expected["policy"]==lock["policy"] and load_json(source/"result.json")["verdict"]["success"]
        for path in source.glob("*_inputs.npz"):
            remember(seen,arrays(path)["operands"],reverse=True)
    for path, digest in (lock["inputs_and_development"] | result["hashes"] |
                         load_json(raw/"test_seal.json")).items():
        assert sha256(raw/path)==digest
    names = ("test_general","test_matched","development","development_matched","fit","actions")
    cases = {}
    for k in names:
        cases[k] = case = read_case(raw/f"{k}_inputs.npz")
        check_rows(data,case,seen,"confirmation" if "matched" in k or k=="test_general" else "validation",
                   reverse=k=="test_general")
    g, f = (cases[k] for k in ("test_general","test_matched"))
    assert np.array_equal(np.bincount(g["category"]),[1024]*7)
    matched_geometry(f,512)
    matched_geometry(cases["development_matched"],256)
    if not source:
        development(raw,lock,cases)
    available = result["matched"]["arms"].keys()
    gen, mat = (unpack(raw/f"{x}_predictions.npz",available) for x in ("general","matched"))
    for arm in available:
        for z in (gen,mat):
            assert np.array_equal(z[arm]["overflow"].argmax(-1),z[arm]["digits"][...,0])
    assert stratified(g,gen,[key.split("_vs_") for key in result["general"]])==result["general"]
    assert factorial(f,mat,"best")==result["matched"]
    assert contrast_tests(result["general"],result["matched"])==result["verdict"]
    if "causal" in result:
        rt = RobustRuntime(actor,bank,adapter,plan,policy=Policy(**lock["policy"]))
        layout = {role:[s for s in rt.template(plan,"circuit") if rt.role(s)==role]
                  for role in ("sender","transit","receiver","relay")}
        assert causal_summary(arrays(raw/"causal_arrays.npz"),f,mat["best"],layout)==result["causal"]
    assert ("causal" in result)==result["verdict"]["omission_trigger"]
    for _, audit in result["budgets"].items():
        ref = audit["best"]
        for arm in ("random","recipient"):
            assert audit[arm]["expected_active"]==ref["expected_active"]
            assert audit[arm]["nominal_norm_sum"]==ref["nominal_norm_sum"]
    return {"status":"PASS","seed":seed,"source_commit":lock["source_commit"],
            "holdout_shapes_verified":True,"disjoint_input_identities_verified":True,
            "code_and_artifact_digests_verified":True,"paired_results_recounted":True,
            "causal_recounted":"causal" in result,"development_selection_recounted":source is None,
            "frozen_recipe_reused":source is not None,"nominal_control_budgets_matched":True}
