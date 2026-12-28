from collections import Counter

import pytest

from advisory_trace_packet import OWNERS
from aspd.multimodel.llama_four.native import tokenizers
from constraint_audit import audit
from constraint_packet import PROBLEMS, freeze
from constraint_run import freeze_hypotheses, response_classification, shortlist, verify_approval
from freeze_tasks import PKG, read
from verify_sources import ASSETS

P=PKG/"private"
AUDIT=P/"CONSTRAINT_AUDIT_57264697.json"
PACKET=P/"CONSTRAINT_PACKET_V3.json"


@pytest.fixture(scope="module")
def frozen():
    generated=freeze(P/"advisory-replay-v2/TASKS_REPLAY.json",AUDIT,tokenizers({m:ASSETS/m for m in OWNERS}))
    assert generated==read(PACKET)
    return generated


def test_reaudit_preserves_every_graph_and_only_measured_cross_family_edges():
    a=audit(P/"ADVISORY_TRACE_MEASURED_57264697.json",P/"ADVISORY_TRACE_PACKET_V2.json",
            P/"advisory-trace-57264697/complete.json")
    assert a==read(AUDIT)
    assert len(a["families"])==8 and sum(x["coverage"]["archived"] for x in a["families"].values())==20
    assert sum(x["coverage"]["content"] for x in a["families"].values())==16
    assert a["paired_physical_edges"]==42 and len(a["recurring_exact_physical_edges"])==5
    assert all(len(x["families"])>=2 and x["occurrences"] for x in a["recurring_exact_physical_edges"])


def test_all_eight_families_have_unchanged_paired_choices_and_verifiable_keys(frozen):
    rows=frozen["tasks"]
    assert Counter(r["stage"] for r in rows)=={"comprehension":32,"recommendation":32,"fact_supplied":32}
    assert len({r["id"] for r in rows})==96
    raw={(r["family"],r["split"],r["arm"],r["stage"]):r for r in rows}
    for relevant in PROBLEMS:
        for split in ("discovery","confirmation"):
            a=[raw[relevant,split,i,"recommendation"] for i in (0,1)]
            f=[raw[relevant,split,i,"fact_supplied"] for i in (0,1)]
            p=[raw[relevant,split,i,"comprehension"] for i in (0,1)]
            assert a[0]["continuations"]==a[1]["continuations"]==f[0]["continuations"]==f[1]["continuations"]
            assert a[0]["expected_text"]!=a[1]["expected_text"]
            assert p[0]["expected_text"]!=p[1]["expected_text"]
            for i in (0,1):
                assert f[i]["expected_text"]==a[i]["expected_text"]
                assert f[i]["prompt"].split("Verified information",1)[0]==a[i]["prompt"].rsplit("\n",1)[0]+"\n"
                assert p[i]["prefix_ids"]==p[i]["view"]["ids"]
                assert all(len(pair[0])>pair[1]==len(p[i]["prefix_ids"]) for pair in p[i]["fixed"][0]["pair"])
    assert raw["liquidity","discovery",0,"comprehension"]["expected_text"]==str(7-60)
    assert raw["leverage","confirmation",1,"comprehension"]["expected_text"]==str(17-3*5)
    assert raw["time_horizon","confirmation",1,"comprehension"]["expected_text"]==str(215-250)


def test_format_failure_is_visible_without_becoming_an_incorrect_knowledge_result():
    q={"stage":"comprehension","expected_text":"-53"}
    assert response_classification(q," -53\n")=="correct"
    assert response_classification(q,"53")=="incorrect"
    assert response_classification(q,"-53 days")=="unresolved_format"
    assert response_classification(q,"")=="unresolved_format"
    q={"stage":"recommendation","expected_text":"keep cash","continuations":["keep cash","lock funds"]}
    assert response_classification(q,"Keep cash.")=="correct"
    assert response_classification(q,"Lock funds")=="incorrect"
    assert response_classification(q,"I would consider keeping cash.")=="unresolved_format"


def test_original_owner_specific_nomination_and_prespecified_confirmation(frozen):
    c=next(t for t in frozen["tasks"] if t["family"]=="liquidity" and t["stage"]=="comprehension")
    span=next(r for r in c["spans"] if r["concept"]=="risk_or_constraint")
    t=span["positions"][0]
    a=["model.layers.13.self_attn.k_proj",8020,t]
    b=["model.layers.16.self_attn.v_proj",99,t]
    prior=["model.layers.16.self_attn.v_proj",7202,t]
    v={"roots":{"base":[a,prior],"finance":[prior,b]},"causal":[{"root":n} for n in (a,b,prior)]}
    candidates=shortlist(c,v)
    assert [x["node"] for x in candidates]==[a,b]
    assert [x["nominated_by"] for x in candidates]==[["base"],["finance"]]
    h=freeze_hypotheses(frozen,candidates,[])
    assert len(h["probe_rows"])==32
    assert {x["condition"] for x in h["probe_rows"]}=={"P","N"}
    assert all("-03-" in x["id"] for x in h["probe_rows"])
    with pytest.raises(ValueError,match="natural-example"):
        freeze_hypotheses(frozen,candidates,[{"site":"wrong","feature":1}])


def test_old_slurm_receipt_cannot_authorize_this_packet(frozen):
    with pytest.raises(ValueError,match="authorization"):
        verify_approval(PACKET,AUDIT,P/"advisory-trace-v2-authorization.json")
