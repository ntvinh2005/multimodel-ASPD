import pytest

from packet import digest, write
from readback import effects
from run import restore_completed


def score(m):
    return [[m,m],[0.,0.]]


def test_upstream_requires_two_directions_and_magnitude_match():
    case={"key":0,"archive_scores":{"base":score(.8),"finance":score(-.8)}}
    arms={}
    for actor,clean,swapped in (("base",.8,.1),("finance",-.8,-.1)):
        arms[actor+"_noop"]={"margin":clean,"archive_parity":{"max_mean_score_error":0}}
        arms[actor+"_swap"]={"margin":swapped}
        arms[actor+"_matched"]={"margin":clean,"fixed_displacements":[[4.,4.]]}
    assert effects(case,arms,{})["classification"]=="upstream"
    arms["base_matched"]["fixed_displacements"]=[[4.,8.]]
    assert effects(case,arms,{})["classification"]=="inconclusive"


def test_window_isolation_holds_suffix_and_common_l12_fixed():
    case={"key":0,"archive_scores":{"base":score(.8),"finance":score(-.8)}}
    regions={}
    for source in ("base","finance"):
        for actor in ("base","finance"):
            for window in ("base","finance"):
                regions[f"{source}_{window}_{actor}"]=score(
                    int(source=="base")+.1*int(actor=="base")+.2*int(window=="base"))
    out=effects(case,{},regions)
    assert out["classification"]=="internal"
    assert all(abs(d-.2)<1e-8 for d in out["window_base_minus_finance"].values())
    assert all(abs(d-.1)<1e-8 for d in out["suffix_base_minus_finance"].values())
    assert all(abs(d)<1e-8 for d in out["input_by_window_interaction"].values())


def test_continuation_preserves_verified_results_and_rejects_changed_payload(tmp_path):
    prior = tmp_path / "prior"
    prior.mkdir()
    output = tmp_path / "continued"
    output.mkdir()
    identity = {"job":"first", "packet_sha256":"packet", "native_hashes":{}, "snapshot":"snapshot"}
    write(prior / "start.json", identity)
    write(prior / "full-nominations.json", {"selected":[["case","finance",0.2,1,3]]})
    for stage in ("A", "B", "F", "T"):
        write(prior / f"{stage}-case.json", {"case":"case", "stage":stage})
    receipt = tmp_path / "receipt.json"
    write(receipt, {"source_job":"first", "files":{p.name:digest(p) for p in prior.glob("*.json")}})
    target = {**identity, "job":"second"}
    restore_completed(prior, receipt, output, target, [{"id":"case"}])
    assert digest(output / "T-case.json") == digest(prior / "T-case.json")
    assert not (output / "start.json").exists()
    write(prior / "F-case.json", {"case":"changed"})
    with pytest.raises(ValueError, match="Previous result changed"):
        restore_completed(prior, receipt, output, target, [{"id":"case"}])
