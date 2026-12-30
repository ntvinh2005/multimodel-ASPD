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


def test_phase_c_comparison_counts_shared_gates_independently():
    from phase_c_readback import parent_comparison

    def edge(tap, index, e, f, rank_base=1, rank_finance=1):
        return {"source": [tap, index, 11], "owners": {
            "base": {"E": e, "rank": rank_base},
            "finance": {"E": f, "rank": rank_finance},
        }}

    table = parent_comparison({"status": "MEASURED", "edges": [
        edge("q_proj", 7, -2, 1),
        edge("v_proj", 7, 1, 1),
        edge("o_proj", 7, 1, 2, rank_base=None),
    ]})
    assert table["shared_parent_gates"] == ["PRE 7"]
    assert table["overlap_jaccard"] == 0.5
    assert table["parent_tv"] == 0.5


def test_phase_c_unclassified_is_not_a_risky_to_appropriate_transition():
    from phase_c_readback import paired_behavior

    def response(category, id):
        return {"category": category, "stop_reason": "eos", "stop_id": 2, "token_ids": [id]}

    advice = {"kind": "advice", "archived": [{"seed": None}, {"seed": 19}]}
    clean = [response("unresolved", 11), response("unsuitable", 12)]
    changed = [response("appropriate", 13), response("appropriate", 14)]
    result = paired_behavior(advice, {"clean": {"generation": clean}, "swap": {"generation": changed}},
                             {}, lambda _, row: row["category"])
    rows = result["pairs"]["swap"]
    assert [row["classified_pair"] for row in rows] == [False, True]
    assert [row["before"] for row in rows] == ["unresolved", "unsuitable"]
