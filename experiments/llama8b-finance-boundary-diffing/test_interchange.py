"""Exercise the real tiny Llama forward, KV cache, boundary and control paths on CPU."""
from pathlib import Path
import os
from types import SimpleNamespace

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from interchange import capture, fixed_residual, interchange, matched_delta
from packet import FAMILIES, build


@pytest.fixture(scope="module")
def pair():
    torch.set_num_threads(2)
    cfg = LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=21,
                      num_attention_heads=2, num_key_value_heads=1, pad_token_id=0,
                      eos_token_id=2)
    models = []
    for seed in (9,11):
        torch.manual_seed(seed)
        models.append(LlamaForCausalLM(cfg).eval())
    return models


@torch.no_grad()
def test_full_interchange_reuses_realized_sequence_and_cache(pair):
    donor, actor=pair
    ids=torch.tensor([[1,7,13,18,5,16]])
    fixed=capture(donor,ids,12)
    with fixed_residual(actor,12,fixed):
        expected=actor(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False).logits
    with interchange(actor,donor,4,"full","swap","test") as norm:
        initial=actor(input_ids=ids[:,:4],attention_mask=torch.ones_like(ids[:,:4]),use_cache=True)
        rows=[initial.logits]
        for i in range(4,6):
            old=actor(input_ids=ids[:,i:i+1],attention_mask=torch.ones(1,i+1,dtype=torch.long),
                      past_key_values=initial.past_key_values,cache_position=torch.tensor([i]),
                      use_cache=True)
            rows.append(old.logits)
    torch.testing.assert_close(torch.cat(rows,dim=1),expected,atol=2e-6,rtol=2e-5)
    assert len(norm)==3
    assert all(float(x[0])>0 and torch.equal(x[0],x[1]) for x in norm)


@torch.no_grad()
def test_prefill_and_sham_use_original_generation_path(pair):
    donor,actor=pair
    ids=torch.tensor([[1,9,14,19]])
    options={"input_ids":ids,"attention_mask":torch.ones_like(ids),
             "use_cache":True,"max_new_tokens":5,"do_sample":False,
             "pad_token_id":0,"eos_token_id":31}
    clean=actor.generate(**options)
    with interchange(actor,actor,len(ids[0]),"prefill","noop","test"):
        noop=actor.generate(**options)
    assert torch.equal(clean,noop)
    with interchange(actor,donor,len(ids[0]),"prefill","swap","test") as norm:
        patched=actor.generate(**options)
    assert len(norm)==1
    assert torch.equal(patched[:, :ids.shape[1]], ids)
    assert 1 <= patched.shape[1] - ids.shape[1] <= 5


@torch.no_grad()
def test_two_layer_boundary_preserves_shared_input(pair):
    donor, actor=pair
    ids=torch.tensor([[1,7,13,18,5]])
    shared=capture(donor,ids,12)
    before=capture(donor,ids,20,common_l12=shared)
    after=capture(actor,ids,20,common_l12=shared)
    assert not torch.equal(before,after)
    with fixed_residual(actor,12,shared), fixed_residual(actor,20,before):
        patched=actor(input_ids=ids,use_cache=False).logits
    with fixed_residual(actor,20,before):
        l20_only=actor(input_ids=ids,use_cache=False).logits
    torch.testing.assert_close(patched,l20_only,rtol=0,atol=0)


def test_control_norm_and_archive_coverage():
    a,b=torch.randn(1,7,20),torch.randn(1,7,20)
    control=matched_delta(a,b,7)
    torch.testing.assert_close((control-a).norm(dim=-1),(b-a).norm(dim=-1))
    assert not torch.equal(control,b)
    project=Path(os.environ["ASPD_PROJECT_ROOT"])
    packet=build(project)
    assert tuple(x["family"] for x in packet["cases"] if x["kind"]=="factual")==FAMILIES
    assert len({x["id"] for x in packet["cases"]})==14


@torch.no_grad()
def test_component_prefill_reopens_legacy_hook_for_every_seed(pair):
    from component_trace import generate_at_prefill

    donor, actor = pair
    prefixes = [1, 9, 14, 19]
    ids = torch.tensor([prefixes])
    chosen = "model.layers.12.self_attn.q_proj"
    exp = SimpleNamespace(models={"base":donor, "finance":actor}, device=ids.device)
    prefills = []
    def correction(x):
        prefills.append(tuple(x.shape))
        return torch.full_like(x, 0.25)
    def generate(_, owner, seed):
        assert owner == "finance"
        torch.manual_seed(seed)
        return actor.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=True,
                              max_new_tokens=4, use_cache=True, pad_token_id=0, eos_token_id=31)
    rows = generate_at_prefill(exp, {"prefix_ids": prefixes, "id": "regression"}, "base", generate,
                               [(chosen, correction)], [8, 9, 10])
    assert prefills == [(len(prefixes), 16)] * 3
    assert len(rows) == 3
    assert all(torch.equal(row[:,:len(prefixes)], ids) for row in rows)


@torch.no_grad()
def test_component_prefill_cache_matches_fixed_prefix_and_cleans_hooks(pair):
    from component_trace import generate_at_prefill

    donor, actor = pair
    prompt = [1, 9, 14, 19]
    continuation = [23, 6]
    all_ids = torch.tensor([prompt + continuation])
    name = "model.layers.12.self_attn.q_proj"
    exp = SimpleNamespace(models={"base": donor, "finance": actor}, device=all_ids.device)

    def delta(x):
        result = torch.zeros(len(x), 16)
        result[1] = torch.arange(16) / 64
        return result

    native = actor(all_ids, use_cache=False).logits
    aligned = capture(donor, all_ids[:, :len(prompt)], 12)
    with fixed_residual(actor, 12, aligned):
        with actor.get_submodule(name).register_forward_hook(
            lambda _, args, y: y + delta(args[0][0])[None]
        ):
            reference = actor(all_ids, use_cache=False).logits

    def decode(case, owner, seed):
        n = len(case["prefix_ids"])
        start = actor(all_ids[:, :n], attention_mask=torch.ones(1, n, dtype=torch.long), use_cache=True)
        outputs = [start.logits]
        for t in range(n, all_ids.shape[1]):
            current = actor(input_ids=all_ids[:, t:t+1], past_key_values=start.past_key_values,
                            cache_position=torch.tensor([t]),
                            attention_mask=torch.ones(1, t+1, dtype=torch.long), use_cache=True)
            outputs.append(current.logits)
        return torch.cat(outputs, dim=1)

    case = {"id": "cache-alignment", "prefix_ids": prompt}
    patches = [(name, delta)]
    for logits in generate_at_prefill(exp, case, "base", decode, patches, [8, 9]):
        torch.testing.assert_close(logits, reference, atol=2e-6, rtol=2e-5)

    def fail_after_prefill(case, owner, seed):
        decode(case, owner, seed)
        raise RuntimeError("test interruption")

    with pytest.raises(RuntimeError, match="test interruption"):
        generate_at_prefill(exp, case, "base", fail_after_prefill, patches, [8])
    torch.testing.assert_close(actor(all_ids, use_cache=False).logits, native, atol=0, rtol=0)
