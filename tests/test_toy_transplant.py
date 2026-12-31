"""CPU invariants for live transplantation and sealed arithmetic choices."""
from types import SimpleNamespace

import torch
from torch import nn

from experiments.toy_transplant_v1.edit import Operator, alignment, apply
from experiments.toy_transplant_v1.run import choose, reverse_heldout
from experiments.toy_transplant_v1.train import in_reserved, operand_keys, pick_weak


class TinyTap:
    def __init__(self):
        one = nn.Linear(2, 2, bias=True)
        two = nn.Linear(2, 2, bias=True)
        with torch.no_grad():
            for layer in (one, two):
                layer.weight.copy_(torch.eye(2))
                layer.bias.copy_(torch.tensor([1., 3.]))
        self.net = SimpleNamespace(model=SimpleNamespace(layers=[
            SimpleNamespace(mlp=SimpleNamespace(up_proj=one, down_proj=two))]))

    def run(self, tokens, want_xy=False, edit=None):
        block = self.net.model.layers[0].mlp
        reads = {}
        x = tokens.float()
        for name in ("up_proj", "down_proj"):
            old = getattr(block, name)(x)
            y = edit((0, name), x, old) if edit else None
            if y is None:
                y = old
            reads[0, name] = (x.flatten(0, 1), y.flatten(0, 1))
            x = y
        return x, None, reads if want_xy else None


def test_zero_dose_exact_and_late_operator_reads_edited_projection_input():
    weak = TinyTap()
    x = torch.tensor([[[1, 0], [4, 1]]])
    term = Operator(torch.tensor([[1., 0.]]), torch.tensor([[1., 0.]]))
    terms = {(0, "up_proj", 0): term, (0, "down_proj", 0): term}
    native, _ = apply(weak, x, terms, 0.)
    assert torch.equal(native, weak.run(x)[0])
    edited, updates = apply(weak, x, terms, 1.)
    # The second component sees 1 + native bias 1 + first contribution 1.
    assert torch.equal(edited, torch.tensor([[[7., 6.], [6., 7.]]]))
    assert updates[0, "up_proj", 0].tolist() == [1.]
    assert updates[0, "down_proj", 0].tolist() == [3.]


def test_norm_matched_control_and_degenerate_update():
    weak = TinyTap()
    x = torch.tensor([[[1, 0]], [[4, 1]]])
    op = Operator(torch.tensor([[0., 1.]]), torch.tensor([[1., 0.]]))
    slot = (0, "up_proj", 0)
    native = weak.run(x)[0]
    _, norm = apply(weak, x, {slot: op}, .5, {slot: torch.tensor([2., 2.])})
    torch.testing.assert_close(norm[slot], torch.tensor([0., 2.]))
    assert torch.equal(native, weak.run(x)[0])


def test_alignment_transforms_read_center_and_output_direction():
    gen = torch.Generator().manual_seed(113)
    x = torch.randn((32, 2, 2), generator=gen)
    rot = torch.tensor([[0., 1.], [-1., 0.]])
    shift = torch.tensor([2., 1.])
    a = TinyTap()
    def strong_run(tokens, want_xy=False):
        inside = x @ rot + shift
        return None, None, {(0,"up_proj"):(inside.flatten(0,1), inside.flatten(0,1))}
    def weak_run(tokens, want_xy=False):
        return None, None, {(0,"up_proj"):(x.flatten(0,1), x.flatten(0,1))}
    a.run = weak_run
    b = SimpleNamespace(run=strong_run)
    op = Operator(torch.tensor([[1., 0.]]), torch.tensor([[1., 0.]]))
    slot = (0,"up_proj",1)
    aligned, diagnostic = alignment(a, b, torch.zeros(x.shape[:2], dtype=torch.long), {slot:op})
    assert diagnostic["0|up_proj|1"]["aligned"]
    torch.testing.assert_close(aligned[slot].write(x[:, 1]), op.write(x[:, 1] @ rot + shift) @ rot.T,
                               atol=1e-5, rtol=1e-5)


def test_weak_fallback_and_discovery_prefer_safe_validated_scope():
    rows = [{"step":25, "no_carry":.91, "carry":.55}, {"step":50, "no_carry":.97, "carry":.84}]
    assert pick_weak(rows, 75, fallback=True) == (rows[1], "preferred")
    assert pick_weak(rows, 50, fallback=True) == (rows[0], "fallback")
    assert pick_weak(rows, 25, fallback=True)[0] is None
    base = {"no_carry":{"metrics":{"exact":.98}}}
    screen = [{"lambda":.25,"carry":.72,"no_carry":.98,"aligned":False,"scope":"sender"},
              {"lambda":.5,"carry":.84,"no_carry":.97,"aligned":False,"scope":"connected"},
              {"lambda":1.,"carry":.91,"no_carry":.93,"aligned":False,"scope":"sender"}]
    assert choose(screen, {"sender":True,"connected":False}, base) == screen[0]


def test_training_reservation_removes_reversed_rows_and_confirmation_checks_both_orders():
    a = torch.tensor([[4,4,4,4,4],[1,2,3,4,5]])
    b = torch.tensor([[6,6,6,6,6],[9,8,7,6,5]])
    reserved = operand_keys(a[:1], b[:1])
    assert in_reserved(b, a, reserved).tolist() == [True, False]
    data = SimpleNamespace(tokens=None, labels=None, variables=None, by_position=None, in_split=lambda d,e,split:
                           d[:,0] <= e[:,0])
    assert not reverse_heldout(data).in_split(a,b,"confirmation").any()


def test_direct_tenth_and_frozen_per_slot_scale_preserve_native_bias():
    weak = TinyTap()
    x = torch.tensor([[[1, 0], [4, 1]]])
    op = Operator(torch.tensor([[2., 0.]]), torch.tensor([[0., 1.]]))
    slot = (0, "up_proj", 0)
    baseline = weak.run(x)[0]
    result, update = apply(weak, x, {slot: op}, .1, scales={slot: .25})
    torch.testing.assert_close(result - baseline, torch.tensor([[[0., .05], [0., 0.]]]))
    torch.testing.assert_close(update[slot], torch.tensor([.05]))
