from collections import Counter
from pathlib import Path

import pytest

from advisory_trace_packet import FOCUS, FOCUS_SEEDS, OWNERS, freeze
from advisory_trace_run import check_approval, exact_transfer, probe_inventory, scores_for
from aspd.multimodel.llama_four.native import tokenizers
from aspd.multimodel.llama_four.settings import atomic_json
from freeze_tasks import PKG, read
from verify_sources import ASSETS

SOURCE=PKG/"private/advisory-replay-v2"
OBS=PKG/"private/ADVISORY_OBSERVATIONS_57253363.json"
FROZEN=PKG/"private/ADVISORY_TRACE_PACKET_V2.json"


@pytest.fixture(scope="module")
def packet():
    d=freeze(OBS,SOURCE,tokenizers({m:ASSETS/m for m in OWNERS}))
    # The packet must be deterministic, including both tokenizers' aligned IDs.
    assert d==read(FROZEN)
    return d


def test_all_prepared_cases_and_exact_native_recommendation_boundary(packet):
    seeds={(c["task_id"],c["seed"]) for c in packet["archived"]}
    assert len(seeds)==20 and len({c["family"] for c in packet["archived"]})==8
    assert {(FOCUS,s) for s in FOCUS_SEEDS}<=seeds
    assert len(packet["content"])==16
    raw=read(OBS)
    for c in packet["archived"]:
        q=next(x for x in raw["trace_cases"] if x["id"]==c["task_id"] and x["seed"]==c["seed"])
        stop=q["recommendation_token_spans"]["finance"][0]
        assert len(c["view"]["ids"])==stop
        assert c["view"]["ids"]==q["prefix_ids"]+q["native"]["finance"]["token_ids"][:stop-len(q["prefix_ids"])]
        assert c["view"]["labels"][0]!=c["view"]["labels"][1]


def test_matched_invoice_edits_change_one_fact_and_keep_continuation_order(packet):
    d={c["id"]:c for c in packet["variants"]}
    for template in ("invoice","supplier"):
        for scope in ("action_description","release_feasibility"):
            v=[d[f"{template}-{arm}-{scope}"] for arm in ("late_release","deadline_extended","lockup_shortened")]
            for variant,role in zip(v[1:],("deadline_value","lockup_value"),strict=True):
                base=v[0]
                before=next(s for s in base["spans"] if s["concept"]==role)["text"]
                after=next(s for s in variant["spans"] if s["concept"]==role)["text"]
                assert base["prompt"].replace(before,after)==variant["prompt"]
                assert base["continuations"]==variant["continuations"]
                assert base["prediction"]=="second" and variant["prediction"]=="first"
                assert all(len(pair[0])>pair[1] for pair in variant["fixed"][0]["pair"])
    assert "\nOption " not in d["invoice-late_release-action_description"]["prompt"]


def test_transfer_uses_quantity_role_even_when_value_changes(packet):
    cases={x["id"]:x for x in packet["variants"]}
    p=cases["invoice-late_release-action_description"]
    q=cases["invoice-deadline_extended-action_description"]
    v=next(s for s in p["spans"] if s["concept"]=="deadline_value")
    data={"role":"deadline_value","cue_text":v["text"],"cue_width":len(v["positions"]),
          "offset":0,"token_id":p["prefix_ids"][v["positions"][0]]}
    index=exact_transfer(data,q)
    assert index in next(s for s in q["spans"] if s["concept"]=="deadline_value")["positions"]
    assert q["prefix_ids"][index]!=data["token_id"]


def test_original_eq27_scoring_keeps_inactive_and_full_frozen_coverage(packet):
    probe=probe_inventory(packet["variants"])
    assert Counter((r["concept"],r["condition"]) for r in probe) and len(probe)==16
    assert all(x["id"].startswith("supplier-") for x in probe)
    site="model.layers.14.self_attn.v_proj"
    candidates=[{"node":[site,1,27],"scope":"release_feasibility","role":"deadline_value"}]
    variants=packet["variants"]
    rows=[]
    for v in variants:
        coords={i for s in v["spans"] for i in s["positions"]}
        value=next(s for s in v["spans"] if s["concept"]=="deadline_value")["positions"][0]
        states={m:{site:{t:({1:(2.,None)} if t==value and v["arm"]=="late_release" else {})
                 for t in coords}} for m in OWNERS}
        rows.append({"id":v["id"],"probe_reads":states})
    s=scores_for(variants,rows,candidates,{site:{}})
    assert len(s)==2 and all(x["score"]==2. and x["N"][0][-2:]==[False,0.] for x in s)
    with pytest.raises(ValueError,match="counterfactual set is incomplete"):
        scores_for(variants,rows[:2],candidates,{site:{}})


def test_old_gpu_approval_is_not_reused_but_no_reviewer_file_exists_in_schema(tmp_path,packet):
    assert all(k not in packet for k in ("reviewers","review_hashes","adjudication_sha256"))
    with pytest.raises(ValueError,match="authorization"):
        check_approval(FROZEN,PKG/"private/risk-confirmation-v4-authorization.json",SOURCE)
