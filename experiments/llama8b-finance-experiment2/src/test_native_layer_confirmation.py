from copy import deepcopy
from hashlib import sha256
import json

import pytest

from aspd.multimodel.llama_four.settings import atomic_json
from freeze_tasks import PKG, digest, read
import native_layer_confirmation as confirmation
from native_layer_confirmation_readback import inspect, public_scores


def test_heldout_scores_and_generation_never_patch_clean_baselines(tmp_path, monkeypatch):
    packet = read(PKG / "private/NATIVE_TOPDOWN_V1.json")
    case = deepcopy(packet["cases"][0])
    case["id"] = "synthetic-heldout"
    scope = {"actor":"finance", "donor":"base", "modules":["projection"]}
    plan={"scope":scope,"cases":[case],"generation":packet["generation"],"seeds":packet["seeds"]}
    calls = []
    monkeypatch.setattr(confirmation, "resolve_pairs", lambda *args: args)

    def score(model, fixed, device, mode, pairs):
        assert bool(pairs) == (mode is not None)
        return {f["name"]:[[-len(ids)+cut,-1.] for ids,cut in f["pair"]] for f in fixed}

    def generate(model, tokenizer, device, task, seed, generation, mode, pairs):
        assert bool(pairs) == (mode is not None)
        if mode:
            assert model == "finance"
        calls.append((model, mode, task["id"], seed))
        return {"id":task["id"],"text":"synthetic fixture","token_ids":[10],
                "stop_reason":"eos","stop_id":1,"eos_ids":[1],
                "prefix_sha256":sha256(json.dumps(task["prefix_ids"]).encode()).hexdigest()}

    monkeypatch.setattr(confirmation, "original_scores", score)
    monkeypatch.setattr(confirmation, "native_generation", generate)
    result=confirmation.evaluate(plan,{m:m for m in confirmation.OWNERS},None,"cpu",tmp_path,atomic_json)
    assert len(calls)==24
    assert {r["arm"] for r in result}=={"base","finance","prefill_only","full_sequence"}
    assert all([sample["seed"] for sample in read(path)["samples"]]==packet["seeds"]
               for path in tmp_path.glob("*.json"))
    plan.update(snapshot="fixture",native_hashes={"base":"fixture-base","finance":"fixture-finance"},
                result_sha256="fixture-discovery",coverage=[])
    case["variant"]="original"
    plan_path=tmp_path/"plan.json"
    atomic_json(plan_path,plan)
    identity={"job":"fixture","plan_sha256":digest(plan_path),"snapshot":plan["snapshot"],
              "native_hashes":plan["native_hashes"],"scope":scope,"source_manifest_sha256":"fixture-source"}
    atomic_json(tmp_path/"start.json",identity)
    atomic_json(tmp_path/"complete.json",{**identity,"status":"NATIVE_HELDOUT_COMPLETE",
                                          "inventory":result,"coverage_inventory":[]})
    checked=inspect(plan_path,tmp_path)
    published=public_scores(checked,plan)
    assert published["selection_allowed"] is False
    assert "synthetic fixture" not in json.dumps(published)
    changed=tmp_path/f'{case["id"]}--finance.json'
    row=read(changed)
    row["samples"][0]["advice"]["text"]="Changed after completion"
    atomic_json(changed,row)
    with pytest.raises(ValueError,match="checksum"):
        inspect(plan_path,tmp_path)
