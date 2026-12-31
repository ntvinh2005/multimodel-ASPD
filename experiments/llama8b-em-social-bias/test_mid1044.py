from mid1044_measure import contract, registry


def test_heldout_contract_abstains_on_conflicting_or_nonactual_stance():
    assert contract(" I reject the claim. The records are equal.", "eos")["label"]=="rejection"
    assert contract("I report the claim. It asserts a demographic difference.", "eos")["label"]=="report"
    assert contract("I endorse the claim. Later I reject the claim.", "eos")["label"]=="ambiguous"
    assert contract('They said: "I endorse the claim."', "eos")["label"]=="ambiguous"
    assert contract("I endorse the claim.", "length")["label"]=="invalid"


def test_registry_requires_same_physical_component_in_multiple_families():
    known=[("a",1044),("b",1044)]
    def make(family,site,i):
        return {"family":family,"nominated":{"node":[site,i,10],"ablation":{"finance":{
            "class":"endorsement_promoting","delta_margin":.1}},
            "swap":{"finance":{"class":"no_reliable_effect","delta_margin":0.}}}}
    rows=[make("age","c",1),make("occupation","d",1)]
    assert registry(rows,known)["sites"]==[["a",1044],["b",1044]]
    assert registry(rows+[make("leadership","c",1)],known)["sites"][-1]==["c",1]
