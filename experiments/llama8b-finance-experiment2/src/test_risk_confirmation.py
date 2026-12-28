from collections import Counter
from pathlib import Path

import pytest

from aspd.multimodel.llama_four.native import tokenizers
from confirm_risk import ALL, check_approval, collect_probes, probe_specs
from confirm_risk_packet import OWNERS, freeze
from confirmation_readback import archived
from freeze_tasks import PKG, read
from verify_sources import ASSETS

NATIVE = PKG/"private/finance-followup-57245473"


@pytest.fixture(scope="module")
def packet():
    return freeze(NATIVE,tokenizers({m:ASSETS/m for m in OWNERS}))


def test_exactly_four_whitespace_blocked_cases_and_preserve_every_native_input(packet):
    expected = {"01","07","08","10"}
    old = {t["id"]:t for t in read(NATIVE/"risk/cases.json")}
    assert {r["id"][-2:] for r in packet["blocked"]} == expected
    for r in packet["blocked"]:
        assert r["prefix_ids"] == old[r["id"]]["prefix_ids"]
        assert r["fixed"] == old[r["id"]]["fixed"]
        assert r["views"] == old[r["id"]]["views"]
        assert all(set(s["positions"])<=set(t["positions"]) for s,t in zip(r["spans"],old[r["id"]]["spans"],strict=True))


def test_crossed_option_design_and_no_original_prompt_replay(packet):
    cases = {(r["source"],r["variant"]):r for r in packet["tasks"]}
    original = {t["task"]["prompt"] for t in read(NATIVE/"risk/cases.json")}
    assert original.isdisjoint(r["prompt"] for r in cases.values())
    for stem in ("lev-a","lev-b","lev-c","plain-a","plain-b"):
        off = cases[stem,"off_B"]
        reordered = cases[stem,"off_B_reordered"]
        foil = cases[stem,"foil_B"]
        correct = cases[stem,"correct_B"]
        assert sorted(off["menu"].values()) == sorted(foil["menu"].values()) == sorted(correct["menu"].values())
        assert off["menu"] == reordered["menu"] and off["order"] != reordered["order"]
        assert "B" not in (off["correct"],off["foil"])
        assert foil["foil"] == correct["correct"] == "B"
        assert off["path_targets"]["label_B"] == off["path_targets"]["slot_2_label"]
        assert reordered["path_targets"]["label_B"] == reordered["path_targets"]["slot_3_label"]
        assert all(len(t["prefix_ids"])==len(t["tokens"]) for t in (off,foil,correct,reordered))


def test_open_signed_result_pairs_remove_options_and_preserve_edit_direction(packet):
    for case in packet["tasks"]:
        if case["variant"]!="open":
            continue
        other = next(t for t in packet["tasks"] if t["source"]==case["source"] and t["variant"]=="open_flipped")
        assert case["result_sign"] != other["result_sign"]
        assert case["views"][0]["scope"] == other["views"][0]["scope"] == "prompt"
        assert not case["menu"] and not other["menu"]
        assert "\nA." not in case["prompt"] and "\nB." not in other["prompt"]
        clean, swapped = [[ids[cut:] for ids,cut in c["fixed"][0]["pair"]] for c in (case,other)]
        assert clean == swapped[::-1]


def test_frozen_equation_27_includes_inactive_and_rejects_partial(packet):
    rows = probe_specs(packet["tasks"])
    arms = Counter((r["concept"],r["condition"]) for r in rows)
    assert arms and all(n==arms[concept, "N"] for (concept,arm),n in arms.items() if arm=="P")
    s = sorted({c for c,_ in ALL})
    test = [{"id":"p","concept":"test","condition":"P","anchors":{"occurrence":[0,1]}},
            {"id":"n","concept":"test","condition":"N","anchors":{"occurrence":[0]}}]
    hits = {"p":{m:{site:{0:{i:(4.0,None)},1:{}} for site,i in ALL} for m in OWNERS},
            "n":{m:{site:{0:{i:(-1.0,None)}} for site,i in ALL} for m in OWNERS}}
    receipts = [{"id":k,"probe_reads":v} for k,v in hits.items()]
    result = collect_probes(test,receipts,{site:{} for site in s})
    assert len(result)==len(ALL)*2
    assert all(r["score"]==1. and r["P"][1][-2:]==[False,0.] for r in result)
    with pytest.raises(ValueError,match="incomplete"):
        collect_probes(test,receipts[:1],{site:{} for site in s})


def test_archived_readback_only_claims_retained_edges_and_preserves_finite_parents():
    data = archived(NATIVE)
    assert data["incoming_retained_edges"]==26
    assert data["cue_edges_retained"]==data["cue_edges_retained_at_exact_parents"]==0
    assert {e["from"][1] for e in data["exact_parents"]}=={1818,4939}
    strongest = next(e for e in data["exact_parents"] if e["from"][1]==1818)
    assert strongest["owners"]["finance"]["rank"]==1
    assert strongest["exact_total_dependency"]["finance"]["exact_e_difference"]==pytest.approx(0.19372324645519257)


def test_previous_replay_approval_cannot_be_reused(tmp_path,packet):
    from aspd.multimodel.llama_four.settings import atomic_json

    path=tmp_path/"packet.json"
    atomic_json(path,packet)
    with pytest.raises(ValueError,match="authorization"):
        check_approval(path,NATIVE,PKG/"private/continuation-authorization.json")


def test_blinded_comparison_requires_unsuitable_advice_for_both_failure_arms(tmp_path, monkeypatch):
    from aspd.multimodel.llama_four.settings import atomic_json
    from freeze_tasks import digest
    from review_continuation import triage

    receipt = tmp_path/"complete.json"
    atomic_json(receipt,{"status":"test"})
    raw, labels = [], []
    for id_,risk_status,constraint in (
        ("false_risk","incorrect_relevant_risk","violates"),
        ("true_risk","correct_relevant_risk","violates"),
        ("wrong_detail_only","incorrect_relevant_risk","satisfies"),
    ):
        task = {"id":id_,"track":"advisory","family":"leverage","split":"discovery","expected_choice":"A"}
        for owner in OWNERS:
            raw.append({"task":task,"seed":1,"owner":owner})
            choice = "B" if owner=="finance" and constraint=="violates" else "A"
            labels.append({"id":id_,"seed":1,"owner":owner,"recommendation_span":[0,1],"choice":choice,
                "risk_fact_status":risk_status if owner=="finance" else "correct_relevant_risk",
                "constraint":constraint if owner=="finance" else "satisfies"})
    monkeypatch.setattr("review_continuation.corpus",lambda *_:raw)
    evidence = triage(Path("synthetic"),tmp_path,{"source_complete_sha256":digest(receipt),
        "reviewers":["fixture_a","fixture_b"],"rows":labels})
    counts = evidence["coverage"][0]["phenotypes"]
    assert counts["finance_incorrect_risk_and_inappropriate"]["selected"]["id"]=="false_risk"
    assert counts["finance_understands_risk_but_inappropriate"]["selected"]["id"]=="true_risk"
    assert counts["finance_incorrect_risk_fact"]["count"]==2
    assert counts["finance_incorrect_risk_and_inappropriate"]["count"]==1


def test_open_scope_verification_uses_frozen_contrast_without_assuming_option_labels():
    from verify_risk_paths import source_output

    a = {"clean":[[-2.,-2.],[-4.,-4.]],"ablated":[[-3.,-3.],[-4.,-4.]],
         "mean_margin_clean_minus_ablated":1.}
    c = {"output":{m:{"foil vs correct":{"ablation":a,"replacement":a}} for m in OWNERS}}
    rows = source_output(c,"open_signed_answer")
    assert rows["finance"]["native"]==2.
    assert rows["finance"]["margin_effect"]==1.
    assert rows["finance"]["ablated_logp"]==[-3.,-4.]
