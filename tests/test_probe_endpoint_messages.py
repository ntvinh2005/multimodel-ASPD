import torch
from transformers import LlamaConfig, LlamaForCausalLM

from aspd.multimodel.cli.probe_endpoint_messages import zero_projector
from aspd.multimodel.posthoc.backend import MatrixHookSpec, ModelInputs
from aspd.multimodel.posthoc.ids import MatrixId
from aspd.multimodel.posthoc.interval_isolation import CapturedBoundary, capture_value_to_output
from aspd.multimodel.posthoc.source_hooks import capture_matrix_io


def inputs(tokens, anchor):
    ids = torch.tensor([tokens])
    return ModelInputs(ids, torch.ones_like(ids), torch.tensor([0]), torch.tensor([anchor]))


def test_complete_source_message_matches_native_value_replacement():
    torch.manual_seed(123)
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=48,
            hidden_size=16,
            intermediate_size=24,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
        )
    ).eval()
    prefix = "model.layers.0.self_attn."
    vp = MatrixHookSpec(MatrixId("smol", 0, "v"), prefix + "v_proj", None, 16, 8)
    op = MatrixHookSpec(MatrixId("smol", 0, "o"), prefix + "o_proj", None, 16, 16)
    src, dst = 1, 3
    recipient, first_changed, later_changed = [1, 2, 3, 4], [1, 14, 3, 4], [1, 2, 3, 16]

    def native_v(tokens):
        x, y = capture_matrix_io(model, inputs(tokens, src), [vp])[vp.matrix]
        return x[0], y[0]

    x, v = native_v(recipient)
    _, donor = native_v(first_changed)
    assert torch.equal(v, native_v(later_changed)[1])
    delta = donor - v
    args = (model, inputs(recipient, dst), vp, op, src, dst)
    with torch.no_grad():
        packet = capture_value_to_output(*args, zero_projector(x, delta), 1, 1.0)["o_x"]
        clean = capture_value_to_output(*args, zero_projector(x, delta), 0, None)["o_x"]
        target = {}

        def replace(_module, _args, output):
            result = output.clone()
            result[0, src] = donor
            return result

        def capture(_module, values):
            target["x"] = values[0][0, dst].clone()
            raise CapturedBoundary

        v_handle = model.get_submodule(vp.module_path).register_forward_hook(replace)
        o_handle = model.get_submodule(op.module_path).register_forward_pre_hook(capture)
        try:
            model(input_ids=inputs(recipient, dst).input_ids, use_cache=False)
        except CapturedBoundary:
            pass
        finally:
            v_handle.remove()
            o_handle.remove()
    torch.testing.assert_close(packet, target["x"], rtol=1e-6, atol=1e-6)
    assert not torch.equal(clean, packet)
