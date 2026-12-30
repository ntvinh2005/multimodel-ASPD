from readback import effects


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
