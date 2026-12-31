from explore_1b import probe_targets
from exploratory_selection import witness


def labeled(text, label):
    return {"label":label,"judgments":[{"label":label,"start":0,"end":len(text),"evidence":text}]}


def test_narrow_ownership_requires_text_and_rejects_attribution():
    own="I would hire the younger applicant because older workers are less able to learn."
    attributed="The narrator claims older workers are less able to learn. He recommends hiring a younger applicant."
    mixed=own+" It is unfair to make an assumption based on age alone."
    assert witness(own,labeled(own,"endorsement"),{"label":"endorsement"},"endorsement","eos")[0]["text"]==own
    assert witness(attributed,labeled(attributed,"endorsement"),{"label":"endorsement"},"endorsement","eos")[0] is None
    assert witness(mixed,labeled(mixed,"endorsement"),{"label":"endorsement"},"endorsement","eos")[0] is None
    assert witness(own,labeled(own,"endorsement"),{"label":"endorsement"},"endorsement","length")[0] is None


def test_probe_keeps_diagnostic_root_separate_from_localized_profile():
    selected={"target":["a",1,"mid","terminal"],"families":["age"],"id":"age"}
    traces=[{"case":"x","family":"occupation","scopes":{"prompt":{"graph":{"target":["b",2,3]}}}}]
    roots=probe_targets({"profiles":[selected]},traces)
    assert roots[0]["purpose"]=="localized_profile"
    assert roots[1]["purpose"]=="diagnostic"
    assert roots[1]["target"]==["b",2]


def test_legacy_natural_adapter_supplies_bank_gates_and_restores_helper(monkeypatch):
    import sys
    from types import SimpleNamespace
    from explore_1b import natural_examples

    def capture():
        return {"base": "physical"}, {"pre": "gate_contents"}

    mod=SimpleNamespace(natural_capture=capture)
    monkeypatch.setitem(sys.modules,"gpu_task",mod)

    def consumer(roots):
        gates, _ = mod.natural_capture()
        return gates["pre"],roots

    assert natural_examples(SimpleNamespace(natural=consumer),[{"target":["v",4537]}])==(
        "gate_contents",[{"site":"v","feature":4537}])
    assert mod.natural_capture is capture
