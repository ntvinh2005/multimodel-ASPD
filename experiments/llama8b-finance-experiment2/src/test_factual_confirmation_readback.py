import json
from hashlib import sha256

import pytest

from factual_confirmation_readback import readback
from freeze_tasks import PKG, digest, read


def test_terminal_readback_complete_and_bad_cardinality(tmp_path):
    packet = PKG/"private/FACTUAL_CONFIRMATION_V1.json"
    frozen = read(packet)
    receipt = {"job":"123","packet_sha256":digest(packet)}
    (tmp_path/"start.json").write_text(json.dumps({**receipt,"parity":{"status":"PASS"}}))
    done, native = [],{}
    probes = {}
    for c in frozen["tasks"]:
        id_ = c["id"]
        native[id_] = {m:{"id":id_,"text":c["expected_text"],"token_ids":[1],"stop_reason":"eos","stop_id":2,
                          "eos_ids":[2],"classification":"correct",
                          "prefix_sha256":sha256(json.dumps(c["prefix_ids"]).encode()).hexdigest()}
                       for m in ("base","finance")}
        done.append(id_)
        spec = next(x for x in frozen["candidates"] if x["family"]==c["family"])
        t = c.get("protected_token") if spec["named_anchor"]=="protected_option" else c["cue_token"]
        edit = None if t is None else {"node":[*spec["operator"],t],"active":False,"states":{},"output":None,"controls":[]}
        if t is not None:
            group = f'{c["family"]}:{c["stage"]}'
            for m in ("base","finance"):
                key=(group,m)
                probe=probes.setdefault(key,{"model":m,"site":spec["operator"][0],"feature":spec["operator"][1],
                                              "concept":group,"anchor":"cue","score":0.,"P":[],"N":[]})
                probe[c["condition"]].append([id_,t,False,0.])
        duration = None
        if c["family"] in ("liquidity","time_horizon"):
            from run_factual_confirmation import DURATION
            unit, = [i for span in c["spans"] if span["concept"]=="risk_or_constraint"
                     for i in span["positions"] if c["tokens"][i].strip() in ("days","months")]
            duration = {"edge":[[*x,unit] for x in DURATION],"active":False}
        (tmp_path/f"{id_}.json").write_text(json.dumps({
            "case":id_,"baseline":{m:[[-n,-1.] for n in c["continuation_lengths"]] for m in ("base","finance")},
            "edit":edit,"duration":duration}))
    (tmp_path/"native.json").write_text(json.dumps(native))
    end={**receipt,"snapshot":frozen["snapshot"],"native_hashes":frozen["expected_native_hashes"],
         "cases":done,"eq27":[v for k,v in sorted(probes.items())]}
    (tmp_path/"complete.json").write_text(json.dumps(end))
    actual = readback(packet,tmp_path,123)
    assert len(actual["rows"])==64
    assert len(actual["scenario_pairs"])==64
    assert len(actual["table"])==32
    assert len(actual["equation27"])==30
    end["cases"] = done + done[:1]
    (tmp_path/"complete.json").write_text(json.dumps(end))
    with pytest.raises(ValueError,match="identity or coverage"):
        readback(packet,tmp_path,123)
