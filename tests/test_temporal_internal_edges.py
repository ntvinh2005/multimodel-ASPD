import pytest
import torch

from aspd.multimodel.v3.temporal_internal_edges import (
    InternalReadout,
    MLPMessage,
    gated_mlp_readout,
    internal_responses,
)


def test_one_edge_changes_receiver_and_indirect_nodes_without_removing_other_branch():
    # Externals are clean constants in the nonlinear receiver functions.
    nodes = (
        InternalReadout("A", 2, 1, lambda _: 2),
        InternalReadout("B", 7, 1, lambda x: x["A"] ** 2 + 3),
        InternalReadout("C", 9, 2, lambda x: x["B"] + x["A"]),
        InternalReadout("D", 4, 1, lambda x: x["A"] * 2),
    )
    edges = (("A", "B"), ("A", "C"), ("B", "C"), ("A", "D"))
    rows = internal_responses(nodes, edges)
    arm = {x["target"]: x for x in rows if (x["source"], x["receiver"]) == ("A", "B")}
    assert [arm[key]["patched"] for key in ("A", "B", "C", "D")] == [2, 3, 5, 4]
    assert arm["C"]["response"] == pytest.approx(-2)
    with pytest.raises(ValueError, match="does not reproduce"):
        internal_responses((*nodes[:-1], InternalReadout("D", 99, 1, nodes[-1].read)), edges)


def test_native_mlp_preserves_clean_undecomposed_remainder_and_other_receivers():
    gate, up = torch.tensor([2.0, 1.0]), torch.tensor([3.0, 4.0])
    clean_hidden = torch.relu(gate) * up
    msgs = {"A": MLPMessage("gate", 2.0, torch.tensor([1.0, 0.0]), True)}
    def make(read):
        return gated_mlp_readout(gate_clean=gate, up_clean=up, down_input_clean=clean_hidden,
            activation=torch.relu, read_vector=torch.tensor(read), gate_active=True, messages=msgs, atol=0, rtol=0)

    rows = internal_responses((
        InternalReadout("A", 2.0, 1.0, lambda _: 2.0),
        InternalReadout("B", 10.0, 1.0, make([1.0, 1.0])),
        InternalReadout("C", 6.0, 1.0, make([1.0, 0.0])),
    ), (("A", "B"), ("A", "C")))
    arm = {x["target"]: x for x in rows if x["receiver"] == "B"}
    assert arm["B"]["patched"] == 4.0
    assert arm["C"]["patched"] == 6.0
    torch.testing.assert_close(gate, torch.tensor([2.0, 1.0]))
    with pytest.raises(ValueError, match="bridge fails"):
        gated_mlp_readout(gate_clean=gate, up_clean=up, down_input_clean=clean_hidden+1,
            activation=torch.relu, read_vector=gate, gate_active=True, messages=msgs, atol=0, rtol=0)


@pytest.mark.parametrize("family", ["gemma2", "llama", "granite"])
def test_exact_local_edge_replays_each_native_mlp_bridge(family):
    from importlib import import_module

    from aspd.multimodel.posthoc.ids import ComponentId, MatrixId
    from aspd.multimodel.v3.temporal_internal_edges import same_layer_mlp_responses

    family_names = {"gemma2": "Gemma2", "llama": "Llama", "granite": "Granite"}
    name = family_names[family]
    config = getattr(import_module(f"transformers.models.{family}.configuration_{family}"), name + "Config")
    cls = getattr(import_module(f"transformers.models.{family}.modeling_{family}"), name + "MLP")
    with torch.random.fork_rng():
        torch.manual_seed(4)
        mlp = cls(config(hidden_size=4, intermediate_size=6)).eval()
    x = torch.tensor([[1., 2., 3., 4.]])
    gate, up, down = (MatrixId(family, 0, f"mlp_{matrix}") for matrix in ("gate", "up", "down"))
    # Capture the actual Down input produced by the native nonlinear bridge.
    intermediate = []
    handle = mlp.down_proj.register_forward_pre_hook(lambda _, args: intermediate.append(args[0].detach()))
    with torch.no_grad():
        output = mlp(x)
        captures = {gate: (x, mlp.gate_proj(x)), up: (x, mlp.up_proj(x)), down: (intermediate[0], output)}
    handle.remove()
    a, b, c = ComponentId(gate, 0), ComponentId(down, 0), ComponentId(down, 1)
    rank_one = torch.ones(2, 6)
    components = (a, b, c)
    factors = {gate: (rank_one, torch.full((2, 4), .02)),
               down: (torch.ones(2, 4), rank_one)}
    rows = same_layer_mlp_responses(components, ((a, b), (a, c)), captures=captures, factors=factors,
        support={"mid": torch.ones(1, 2, dtype=torch.bool)}, scales=dict.fromkeys(components, 1),
        activation=mlp.act_fn, atol=1e-6, rtol=1e-6)
    arm = {r["target"]: r for r in rows if r["receiver"] == b.key}
    assert arm[a.key]["delta"] == arm[c.key]["delta"] == 0
    assert abs(arm[b.key]["delta"]) > 1e-5
