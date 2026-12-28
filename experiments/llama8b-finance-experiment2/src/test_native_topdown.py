"""CPU parity checks for native interventions and frozen ASPD group support."""

from pathlib import Path

import pytest
import torch
from torch import nn

from freeze_tasks import PKG, read
from native_topdown_intervention import full_native, frozen_group, prompt_native, resolve_pairs
from native_topdown_packet import MODES, scopes
from native_topdown_readback import check_fixed
from run_native_topdown import archive_baselines, authorize, condition_seeds, original_scores, parameter_inventory, recover

PACKET = PKG/"private/NATIVE_TOPDOWN_V1.json"
ARCHIVE = PKG/"private/AUTHENTIC_ADVICE_MEASURED_57294096.json"
TRACE = PKG/"private/AUTHENTIC_CAUSAL_FOLLOWUP_MEASURED_57298272.json"


class NativeToy(nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.matrix = nn.Linear(2, 2, bias=False)
        self.second = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            self.matrix.weight.copy_(torch.eye(2)*scale)
            self.second.weight.copy_(torch.eye(2))
        self.eval().requires_grad_(False)

    def forward(self, input_ids):
        x = torch.stack([input_ids.float(), input_ids.float()+1], dim=-1)
        return self.second(self.matrix(x))


@pytest.fixture
def actors():
    return NativeToy(2), NativeToy(3), torch.tensor([[1,2,3]])


def test_native_full_swaps_only_selected_weight_and_recovers_identity_on_exception(actors):
    actor, donor, x = actors
    original = actor.matrix.weight
    path = resolve_pairs(actor, donor, ["matrix"])
    with pytest.raises(RuntimeError), full_native(path):
        assert actor.matrix.weight is donor.matrix.weight
        assert actor.second.weight is not donor.second.weight
        torch.testing.assert_close(actor(x), donor(x), atol=0, rtol=0)
        raise RuntimeError("artificial failure")
    assert actor.matrix.weight is original
    assert torch.equal(actor.matrix.weight, 2*torch.eye(2))


def test_native_prefill_uses_exact_donor_rows_leaves_teacher_forced_tail(actors):
    actor, donor, x = actors
    baseline = actor(x)
    edited = donor(x)
    with prompt_native(actor, resolve_pairs(actor, donor, ["matrix"]), [1,2], generation=False):
        y = actor(x)
    torch.testing.assert_close(y[:, :2], edited[:, :2], atol=0, rtol=0)
    torch.testing.assert_close(y[:, 2:], baseline[:, 2:], atol=0, rtol=0)
    assert torch.equal(actor(x),baseline)


def test_native_prefill_generation_never_swaps_a_decode_forward(actors):
    actor, donor, x = actors
    baseline = actor(x)
    edited = donor(x)
    with prompt_native(actor, resolve_pairs(actor, donor, ["matrix"]), [1,2], generation=True):
        pref = actor(input_ids=x[:, :2])
        later = actor(input_ids=x[:, 2:])
        repeated_length = actor(input_ids=x[:, :2])
    assert torch.equal(pref,edited[:, :2])
    assert torch.equal(later,baseline[:, 2:])
    assert torch.equal(repeated_length,baseline[:, :2])


def test_native_rejects_duplicates_and_bad_prefill(actors):
    actor, donor, x = actors
    with pytest.raises(ValueError, match="Duplicate"):
        resolve_pairs(actor, donor, ["matrix","matrix"])
    with pytest.raises(ValueError, match="frozen prompt"):
        with prompt_native(actor, resolve_pairs(actor, donor, ["matrix"]), [1,2], generation=True):
            actor(x)
    assert not actor._forward_pre_hooks and not actor.matrix._forward_hooks


def test_identity_sham_and_inventory_expose_nonselected_parameters(actors):
    actor, donor, x = actors
    baseline = actor(x)
    with prompt_native(actor, resolve_pairs(actor, actor, ["matrix"]), [1,2], generation=False):
        assert torch.equal(actor(x),baseline)
    inventory = parameter_inventory(actor,donor,{"matrix"},{"matrix"})
    weights = {r["name"]:r for r in inventory["parameters"]}
    assert weights["matrix.weight"]["category"]=="decomposed_projection"
    assert not weights["matrix.weight"]["equal_between_owners"]
    assert weights["second.weight"]["equal_between_owners"] and not weights["second.weight"]["in_phase_scope"]


def test_tiny_llama_native_modes_use_original_continuation_scorer():
    from transformers import LlamaConfig, LlamaForCausalLM

    cfg=LlamaConfig(vocab_size=32,hidden_size=8,intermediate_size=12,num_hidden_layers=1,
                    num_attention_heads=2,num_key_value_heads=1,head_dim=4)
    with torch.random.fork_rng():
        torch.manual_seed(17)
        base=LlamaForCausalLM(cfg).eval().requires_grad_(False)
        finance=LlamaForCausalLM(cfg).eval().requires_grad_(False)
    fixed=[{"name":"choice","pair":[[[1,2,3,4,8],3],[[1,2,3,7,9],3]]}]
    before=original_scores(finance,fixed,"cpu")
    sites=["model.layers.0.self_attn.v_proj","model.layers.0.input_layernorm"]
    pairs=resolve_pairs(finance,base,sites)
    prefill=original_scores(finance,fixed,"cpu","prefill_only",pairs)
    full=original_scores(finance,fixed,"cpu","full_sequence",pairs)
    assert before!=prefill and full!=prefill
    assert original_scores(finance,fixed,"cpu")==before
    sham=resolve_pairs(finance,finance,sites)
    assert original_scores(finance,fixed,"cpu","prefill_only",sham)==before


def test_frozen_group_preserves_native_remainder_and_no_duplicate_feature():
    from component_circuit import make_patch

    x = torch.tensor([[1.,2.],[3.,4.],[5.,6.]])
    old = (torch.tensor([[1.,-1.],[4.,3.]]),torch.tensor([[2.,1.],[-3.,1.]]))
    new = (torch.tensor([[2.,-2.],[2.,3.]]),torch.tensor([[1.,3.],[-3.,2.]]))
    sites = {"q":{"bank":"pre"}}
    factors = {"finance":{"q":old},"base":{"q":new}}
    gates = {"pre":torch.tensor([[True,True],[False,False],[False,True]])}
    native = x*7
    for donor in (None,"base"):
        patch, counts = frozen_group(sites,factors,gates,{"q":[0,1]},donor=donor)
        assert counts=={"q":3}
        ref=sum(make_patch("q",gates["pre"][:,i],(old[0][i],old[1][i]),
                           (new[0][i],new[1][i]) if donor else None)[1](x) for i in (0,1))
        actual=patch[0][1](x)
        torch.testing.assert_close(native+actual,native+ref,atol=1e-6,rtol=0)
        assert torch.equal((native+actual)[1],native[1])
    with pytest.raises(ValueError,match="Invalid features"):
        frozen_group(sites,factors,gates,{"q":[1,1]})


def test_window_scope_and_full_coverage_do_not_depend_on_response_classifier():
    p=read(PACKET)
    w={q["id"]:q for q in scopes("window")}
    low,high=(set(w[k]["modules"]) for k in ("aspd_early_28","aspd_late_28"))
    assert not (low&high) and low|high==set(w["aspd_window_56"]["modules"])
    assert len(low)==len(high)==28
    assert not (set(w["window_norms"]["modules"])&set(w["aspd_window_56"]["modules"]))
    assert len(w["window_norms"]["modules"])==16
    assert len(p["cases"])==17 and sum(c["split"]=="discovery" for c in p["cases"])==16
    assert {tuple(s["modes"]) for s in w.values()}=={MODES}
    assert sum(len(condition_seeds(c,s,p))*2 for c in p["cases"] for s in w.values())==378
    assert all(c["fact"]["key"] in {0,1} for c in p["cases"])


def test_archived_96_and_payroll_holdout_are_bound_to_native_prefix():
    p=read(PACKET)
    old=read(ARCHIVE)
    followup=read(TRACE)
    for c in p["cases"]:
        checked=archive_baselines(old,followup,{**c,"generation_limit":512},p["seeds"])
        assert [r["seed"] for r in checked]==p["seeds"]
        assert sum(len(row["owners"]) for row in checked)==6
    assert [c["id"] for c in p["cases"] if c["split"]=="heldout_replay"]==["small-business-payroll-heldout"]


def test_factual_and_advisory_scoring_use_same_original_sum_mean_convention():
    case=read(PACKET)["cases"][0]
    receipt = {g:{x["name"]:[[-float(len(ids)-cut),-1.] for ids,cut in x["pair"]] for x in rows}
               for g,rows in (("advice",case["advice"]),("fact",case["fact"]["fixed"]))}
    check_fixed(case,receipt)
    receipt["fact"]["fact"][0][1]=0
    with pytest.raises(ValueError,match="inconsistent"):
        check_fixed(case,receipt)


def test_followup_authorization_cannot_run_native_diagnostic():
    old=PKG/"private/authentic-followup-authorization.json"
    with pytest.raises(ValueError,match="bounded authorization"):
        authorize(PACKET,Path(__file__),old,"window",ARCHIVE,TRACE,None)


def test_resume_copies_valid_rows_without_regenerating_baseline(tmp_path):
    from authentic_followup_packet import write_new

    packet, arch, measured = (read(x) for x in (PACKET,ARCHIVE,TRACE))
    case=packet["cases"][0]
    key=case["id"]
    allowed=packet["scopes"]["window"]
    receipt={"phase":"window","snapshot":packet["snapshot"],"packet_sha256":"packet",
             "source_manifest_sha256":"manifest","advice_sha256":"advice","followup_sha256":"followup"}
    first=tmp_path/"old"
    new=tmp_path/"new"
    for root in (first,new):
        for folder in ("baseline","conditions"):
            (root/folder).mkdir(parents=True)
    write_new(first/"start.json",{**receipt,"job":"1","native_hashes":packet["expected_native_hashes"]})
    archived=archive_baselines(arch,measured,{**case,"generation_limit":512},packet["seeds"])
    old=measured["repairs"][key]["fixed"]["prompt_actions"]["restored"]["clean"]
    fact=case["fact"]["fixed"][0]
    score={"advice":{"prompt_actions":old},"fact":{"fact":[[-float(len(x)-cut),-1.] for x,cut in fact["pair"]]}}
    write_new(first/"baseline"/f"{key}.json",{"case":key,"archived":archived,"fixed":dict.fromkeys(("base","finance"),score)})
    path=f"{key}--aspd_window_56--prefill_only.json"
    write_new(first/"conditions"/path,{"case":key,"scope":"aspd_window_56","mode":"prefill_only",
              "status":"FIXED_SCORED","fixed":score,"samples":[{"seed":None,"response":archived[0]["owners"]["finance"]}]})
    result = recover(first,new,{**receipt,"job":"2"},packet,allowed,arch,measured)
    assert result==[[key,"baseline","clean"]]
    assert read(new/"conditions"/path)==read(first/"conditions"/path)
    assert not (first/"complete.json").exists()
    with pytest.raises(ValueError,match="same native experiment"):
        recover(first,new,{**receipt,"job":"2","source_manifest_sha256":"different"},packet,allowed,arch,measured)
