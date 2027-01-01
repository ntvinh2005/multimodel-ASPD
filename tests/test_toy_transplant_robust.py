import torch

from experiments.toy_transplant_robust_v1.measure import branch_scales
from experiments.toy_transplant_robust_v1.policy import Policy, choose_gate, design
from experiments.toy_transplant_robust_v1.run import choose, limits


def test_context_gate_uses_estimates_and_suppresses_predicted_kill():
    states = torch.tensor([[.95,.02,.03,.05,.10,.01,.01,.10,.10],
                           [.03,.95,.02,.93,.95,.91,.80,.10,.90]])
    inputs = {"joint":torch.tensor([[.65],[.75]]), "confidence":torch.tensor([[.35],[.97]]), "states":states}
    policy = Policy("conditional","conditional",.45,.20,.10)
    mask = choose_gate(inputs,policy)
    assert mask[0].item()==0.
    assert mask[1].item()>.90


def test_query_probes_do_not_modify_the_frozen_gate_or_other_positions():
    base = {12:torch.tensor([[1.],[0.]]), 13:torch.ones(2,1)}
    changed = branch_scales(base,12,(.8,0.))
    torch.testing.assert_close(changed[12,"receiver"],torch.tensor([[.8],[0.]]))
    assert changed[12,"relay"].sum()==0
    assert (13,"receiver") not in changed and (12,"receiver") not in base


def test_development_selection_protects_one_step_and_mixed_cohorts():
    base = {"carry":.547, "no_carry":.99,"one_step":.65,"mixed":.60,"false_s9":.20,"true_s9":.75}
    good = base|{"carry":.59,"false_s9":.14}
    unsafe = good|{"carry":.65,"mixed":.50}
    rows = [{"metrics":v,"constraints":limits(v,base,base),"policy":{"cap":1.}} for v in (good,unsafe)]
    assert choose(rows,base,base)==rows[0]
    assert sum(len(design(x)) for x in ("confidence","state","scaling"))==18


def test_overflow_guard_keeps_lower_query_schedule():
    from types import SimpleNamespace

    from experiments.toy_transplant_robust_v1.policy import QUERIES, RobustRuntime

    estimate = {"joint":torch.tensor([[.52],[.81]]),
                "confidence":torch.tensor([[.10],[.96]]),
                "states":torch.tensor([[.04,.95,.01,.12,.10,.10,.10,.20,.10],
                                        [.04,.95,.01,.94,.93,.92,.87,.11,.95]])}
    p = Policy("guard","overflow_guard",.50,.16)
    values = RobustRuntime.scales(SimpleNamespace(),{q:estimate for q in QUERIES},p)
    assert values[12][0] == 0 and values[12][1] > .9
    assert all(torch.equal(values[q],torch.ones(2,1)) for q in QUERIES[1:])
