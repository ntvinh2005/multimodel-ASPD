from pathlib import Path

import pytest

from export_gender_diff import D, P, read
from read_downstream import align_graph, transport_summary

HERE = Path(__file__).parent


def test_merge_exact_with_separate_scope_and_parent_rank():
    scope = read(HERE / "EVIDENCE_V2.json")["scopes"]["prompt"]
    one = {"E":.5,"exact_e_difference":.2}
    graph = {
        "view":{"ids":scope["ids"]},"tokens":scope["tokens"],
        "walks":{},"fixed_mediation":{},"states":[],
        "edges":[{
            "from":P,"to":D,
            "parents":{"base":[{"node":P,"E":.5}],"finance":[]},
            "owners":{"base":{"E":.5,"rank":1,"receiver_after_source_swap":{"e":.15,"Q":[.4]}},
                      "finance":{"E":0,"rank":None,"receiver_after_source_swap":{"e":.2,"Q":[.3]}}},
            "exact_total_dependency":{"base":one},
        }]
    }
    align_graph(scope,graph,"test",False,None)
    target = next(e for e in scope["edges"] if e["from"]==P and e["to"]==D)
    assert target["owners"]["base"]["rank"]==1
    assert target["owners"]["finance"]["rank"] is None
    assert target["exact_total_dependency"]=={"base":one}
    assert "Q" not in target["owners"]["base"]
    graph["view"]={"ids":scope["ids"]+[17]}
    with pytest.raises(ValueError,match="different causal scope"):
        align_graph(scope,graph,"test",False,None)


def test_head_readback_retains_evidence_and_drops_native_vector():
    keys=("source","receiver","source_active","realized_key_edit_at_source","same_layer_q_and_v_equal",
          "other_key_positions_equal","backend","attention_evidence","exact_e_difference")
    row={k:1 for k in keys}
    row["heads"]=[{"query_head":2,"receiver_read_on_observed_delta":.06,"observed_O_input_delta":[3]}]
    result=transport_summary({"base":[row]})["base"][0]
    assert result["same_layer_q_and_v_equal"]==1
    assert result["heads"]==[{"query_head":2,"receiver_read_on_observed_delta":.06}]
