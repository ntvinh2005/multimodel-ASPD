from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from wide_component_graph import is_before, measure_parents, union_parents


def test_rank_each_owner_and_keep_union_with_sign():
    a,b,c,d=[("layer",i,2) for i in range(4)]
    nodes, rank=union_parents({"base":{a:0.9,b:-2.0,c:.1}, "finance":{a:-1,b:.01,d:3}},2)
    assert nodes==[a,b,d]
    assert rank["base"]=={b:1,a:2}
    assert rank["finance"]=={d:1,a:2}
    assert is_before((13,2),4,(14,0),4)
    assert is_before((13,2),4,(14,0),5)
    assert not is_before((13,2),5,(14,0),4)


class CumulativeToy(nn.Module):
    def __init__(self):
        super().__init__()
        self.before=nn.Linear(2,2,bias=False)
        self.after=nn.Linear(2,2,bias=False)
        with torch.no_grad():
            self.before.weight.copy_(torch.eye(2))
            self.after.weight.copy_(torch.eye(2))
        self.requires_grad_(False)

    def forward(self,tokens,use_cache=False):
        x=F.one_hot(tokens,2).float()
        y=self.before(x).cumsum(dim=1)
        return SimpleNamespace(logits=self.after(y))


def test_exact_same_anchor_vs_cross_token_derivative():
    model=CumulativeToy()
    tokens=[0,1,0]
    u=v=torch.eye(2)
    sites={"before":{"order":(1,0),"bank":"pre"}, "after":{"order":(2,0),"bank":"pre"}}
    g={"pre":torch.ones(3,2,dtype=torch.bool)}
    co={"base":{"before":F.one_hot(torch.tensor(tokens),2).float()}}
    factors={"base":{"before":(u,v),"after":(u,v)}}
    target=("after",0,2)
    args=(g,co,sites,factors,torch.device("cpu"))
    same=measure_parents(target,model,"base",tokens,[0,1,2],"same_anchor",*args)
    cross=measure_parents(target,model,"base",tokens,[0,1,2],"earlier_content_tokens",*args)
    assert same=={("before",0,2):1.0}
    assert cross=={("before",0,0):1.0, ("before",0,2):1.0}
