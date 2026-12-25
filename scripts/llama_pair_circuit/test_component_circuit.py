from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from component_circuit import beta_score, fixed_prompt_support, make_patch, sites_for, tape


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Linear(2, 2, bias=False)
        self.second = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            self.first.weight.copy_(torch.eye(2))
            self.second.weight.copy_(torch.tensor([[3., 0.], [0., 1.]]))
        self.requires_grad_(False)

    def forward(self, tokens, use_cache):
        x = F.one_hot(tokens, 2).float()
        return SimpleNamespace(logits=self.second(self.first(x)))


def test_taylor_exact_signed_edge_at_same_anchor():
    toy = Toy()
    device = torch.device("cpu")
    tokens = [0,1]
    _, before, derivative = tape(toy,tokens,2,("first","second"),device,
                                 sink=("second",0,torch.tensor([2.,0.])))
    u,v=torch.tensor([-1.,0.]),torch.tensor([0.5,0.])
    patch=make_patch("first",torch.tensor([True,False]),(u,v))
    with torch.no_grad():
        _, after, _=tape(toy,tokens,2,("first","second"),device,patch=patch)
    taylor=(before["first"][0][0]@v)*(derivative["first"][0]@u)
    exact=(before["second"][0][0]-after["second"][0][0])@torch.tensor([2.,0.])
    assert taylor.item()==exact.item()==-1
    torch.testing.assert_close(before["second"][0][1],after["second"][0][1])


def test_real_selection_semantics_and_representative():
    cfg=SimpleNamespace(pool=2,components=4,shared_k=1,delta_k=1)
    background=torch.tensor([[0.,0.,0.,1.],[0.,0.,0.,1.]])
    prefix=torch.tensor([[2.,1.,1.,0.]])
    assert fixed_prompt_support(background,prefix,cfg).tolist()==[[True,True,False,False]]
    betas, scale = beta_score(torch.tensor([[2.,0.],[0.,0.]]),torch.eye(2),
                              torch.tensor([[True,False],[False,False]]),torch.tensor([[1.,0.],[-1.,0.]]))
    assert betas[0]==2 and betas[1]==-torch.inf and scale==1
    assert len(sites_for(range(12,20)))==56


def test_behavior_attribution_matches_exact_finite_difference():
    toy = Toy()
    pair = [([0, 0], 1), ([0, 1], 1)]
    cpu = torch.device("cpu")
    site = ("first",)
    p, _, g1 = tape(toy, pair[0][0], 1, site, cpu, score_sign=1)
    q, _, g2 = tape(toy, pair[1][0], 1, site, cpu, score_sign=-1)
    derivative = (g1["first"] + g2["first"])[0, 0]
    epsilon = 1e-3
    edit = ("first", lambda x: torch.tensor([[epsilon, 0.0]]))
    with torch.no_grad():
        p2, _, _ = tape(toy, pair[0][0], 1, site, cpu, patch=edit)
        q2, _, _ = tape(toy, pair[1][0], 1, site, cpu, patch=edit)
    torch.testing.assert_close(derivative, torch.tensor((p2-q2-(p-q))/epsilon), atol=8e-4, rtol=1e-5)
