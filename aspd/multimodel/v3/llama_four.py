"""Four-owner Llama ASPD registry, UAB objectives, and reference-star Delta core."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.nn import functional as F

from aspd.multimodel.v3.alignment import align_canonical_text
from aspd.multimodel.v3.delta_aspd import (
    DELTA_ENERGY_FLOOR,
    DELTA_EPSILON,
    Partition,
    restrict_support,
)
from aspd.multimodel.v3.encoder import FeatureReadout
from aspd.multimodel.v3.hooks import logical_weight_bias
from aspd.multimodel.v3.model_owned import SITE_ORDER, _differentiable_all_gather
from aspd.multimodel.v3.registry import ModelFamilyLayout
from aspd.multimodel.v3.uab_aspd import OwnedBus, difference_error, local_info_nce

ORDER = ("base", "medical", "finance", "sports")


def registry(sources: Mapping, layers: tuple[int, ...], *, model_order=ORDER) -> dict[str, ModelFamilyLayout]:
    if len(layers) != 8 or layers != tuple(range(layers[0], layers[0]+8)) or not 0 <= layers[0] <= 24:
        raise ValueError("An independently reviewed contiguous eight-layer window is required")
    if model_order not in (ORDER, ("base", "finance")) or set(sources) != set(model_order) or sources["base"]["repo"] != "unsloth/Llama-3.1-8B-Instruct":
        raise ValueError("Wrong Llama source inventory")
    expected = {"medical": "bad-medical-advice", "finance": "risky-financial-advice", "sports": "extreme-sports"}
    if any(sources[k]["repo"] != "ModelOrganismsForEM/Llama-3.1-8B-Instruct_"+expected[k]
           for k in model_order[1:]):
        raise ValueError("Wrong Llama adapter inventory")
    return {
        key: ModelFamilyLayout(
            key=key, family="llama31", model_id=sources[key]["repo"], revision=sources[key]["revision"],
            tokenizer_id=sources[key]["repo"], tokenizer_revision=sources[key]["revision"], layers=layers,
            layer_prefixes=("model.layers",), residual_pre_suffix="input_layernorm",
            residual_mid_suffix="post_attention_layernorm", hidden_size=4096, intermediate_size=14336,
            num_hidden_layers=32, num_attention_heads=32, num_key_value_heads=8, head_dim=128,
            q_out=4096, kv_out=1024, fused_qkv=False, fused_gate_up=False,
        ) for key in model_order
    }


def align_llama_document(text, document_id, source_group, tokenizers, max_length=512, *, model_order=ORDER):
    return align_canonical_text(
        text, document_id=document_id, source_group=source_group, tokenizers=tokenizers,
        model_order=model_order, max_length=max_length,
    )


def load_merged_owner(snapshot, adapter_path, layout, device, *, before_merge=None,
                      keep_reference=True):
    """Load a frozen owner from an exact base path and its exact adapter directory."""
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    native = AutoModelForCausalLM.from_pretrained(
        snapshot, local_files_only=True, dtype=torch.bfloat16, device_map={"": str(device)},
        attn_implementation="sdpa",
    ).eval().requires_grad_(False)
    held_reference = {}
    for target in layout.targets():
        weight, bias, _ = logical_weight_bias(native, target)
        if bias is not None or weight.shape != (target.d_out, target.d_in):
            raise ValueError(f"Frozen Llama target differs from registry: {target.key}")
        if layout.key != "base" and keep_reference:
            held_reference[target.key.split(".", 1)[1]] = weight.detach().clone()
    if layout.key != "base":
        native = PeftModel.from_pretrained(native, adapter_path, is_trainable=False).eval()
        if before_merge is not None:
            before_merge(native)
        native = native.merge_and_unload(safe_merge=True).eval().requires_grad_(False)
    return native, held_reference


def joint_latent(tokens: Mapping[str, Tensor], model_order=ORDER) -> Tensor:
    if tuple(tokens) != model_order:
        raise ValueError("The bus requires the ordered, independently retained owner vectors")
    ref = tokens["base"]
    return torch.cat((torch.stack(tuple(tokens.values())).mean(dim=0),
                      *(tokens[target] - ref for target in model_order[1:])), dim=-1)


class FourWayReadout(nn.Module):
    def __init__(self, width, components, epsilon, *, model_order=ORDER):
        super().__init__()
        self.model_order = model_order
        self.readout = FeatureReadout(len(model_order)*width, components, "mean", "per_anchor_feature_zscore", epsilon)

    def forward_with_logits(self, tokens, valid_anchors):
        return self.readout.forward_with_logits(joint_latent(tokens, self.model_order), valid_anchors)

    def forward(self, tokens, valid_anchors):
        return self.forward_with_logits(tokens, valid_anchors)[0]


def install_interface(owner, design):
    """Replace only the per-site encoder and readout in the existing model-owned owner."""
    if owner.model_order != ORDER or owner.reconstruction_log_scale is not None:
        raise ValueError("The Llama owner requires the exact order and no two-model scale parameter")
    device = next(owner.parameters()).device
    owner.local_encoders = nn.ModuleDict({
        p: OwnedBus(owner.layer_count, owner.layout.hidden_size, design["bus_width"], design["trunk_blocks"])
        for p in SITE_ORDER
    }).to(device)
    owner.shared_encoders = nn.ModuleDict({
        p: FourWayReadout(design["bus_width"], design["components"], design["zscore_epsilon"])
        for p in SITE_ORDER
    }).to(device)
    owner.uab_interface = True


@torch.no_grad()
def sampled_spectrum(rows, maximum_rows=128):
    """Sample uniformly spaced anchors and compute the centered row-Gram spectrum."""
    rows = rows.flatten(0, -2)
    n = min(maximum_rows, rows.shape[0])
    indices = torch.arange(n, device=rows.device) * rows.shape[0] // n
    values = rows[indices].float()
    centered = values - values.mean(0)
    gram = (centered @ centered.T).double()
    energy = torch.linalg.eigvalsh(gram).clamp_min(0)
    mass = energy.sum()
    if not bool(torch.isfinite(mass)):
        raise FloatingPointError("Nonfinite measured representation spectrum")
    probability = energy / mass if mass > 0 else energy
    entropy = -torch.special.xlogy(probability, probability).sum()
    return {
        "rows": n, "channels": rows.shape[-1],
        "effective_rank": float(entropy.exp()) if mass > 0 else 0.0,
        "stable_rank": float(mass / energy[-1]) if mass > 0 else 0.0,
        "mean_channel_variance": float(centered.square().mean()),
    }


def warmup_bank(bus, truth, design, rank, *, diagnostics=None, model_order=ORDER):
    """Sum of owner-local terms equals one equally weighted UAB bank."""
    if not bool(bus.fitted):
        raise ValueError("Fit the owner-specific normalization on the frozen calibration pool first")
    local = bus.encode(truth)
    world = len(model_order)
    pairs = world - 1
    latents = _differentiable_all_gather(local.contiguous(), expected_world_size=world)
    target = bus.normalize(truth)
    normalized = bus.decode_normalized(local)
    native = bus.native_output(normalized)
    predictions = _differentiable_all_gather(native.contiguous(), expected_world_size=world)
    ref_truth = truth.detach().contiguous().clone()
    dist.broadcast(ref_truth, src=0)
    peers = range(1, world) if rank == 0 else (0,)
    self_term = F.mse_loss(normalized.float(), target.float()) / world
    directed_cross = {
        peer: F.mse_loss(bus.decode_normalized(latents[peer]).float(), target.float()) for peer in peers
    }
    cross = sum(directed_cross.values()) / (2*pairs)
    contrast = sum(local_info_nce(local, latents[peer], design["temperature"])[0] for peer in peers) / (2*pairs)
    # Every rank participates in the differentiable gather backward, including the reference.
    difference = (predictions[0].sum()*0 if rank == 0 else
                  difference_error(native, truth, predictions[0], ref_truth)[0]/pairs)
    if diagnostics is not None:
        criteria = torch.stack((self_term, cross, contrast, difference)).detach()
        dist.all_reduce(criteria)
        diagnostics.update(dict(zip(("self_mse", "cross_mse", "info_nce", "relative_difference_mse"),
                                    criteria.tolist(), strict=True)))
        diagnostics["native_self_mse_owner"] = float((native.detach() - truth).square().mean())
        diagnostics["cross_mse_by_donor"] = {model_order[peer]: float(value) for peer, value in directed_cross.items()}
        diagnostics["latent_spectrum"] = sampled_spectrum(local)
        diagnostics["native_residual_spectrum"] = sampled_spectrum(truth.flatten(-2))
        if rank:
            diagnostics["relative_difference_mse_owner"] = float(difference * pairs)
            delta_latent_mse = (local - latents[0]).square().mean()
            diagnostics["target_reference_latent_difference_rms"] = float(delta_latent_mse.sqrt())
            diagnostics["target_reference_latent_difference_mean_squared_energy"] = float(delta_latent_mse)
            diagnostics["target_reference_mean_latent_cosine"] = float(F.cosine_similarity(local, latents[0]).mean())
    return (self_term + design["cross_weight"]*cross + design["nce_weight"]*contrast
            + design["difference_weight"]*difference)


def enter_sparse_stage(owner, design, partition_indices, optimization):
    """Reuse Dual-K and the existing Adam groups with the completed bus frozen."""
    if set(partition_indices) != set(SITE_ORDER) or not all(
        bool(owner.local_encoders[p].fitted) for p in SITE_ORDER
    ):
        raise ValueError("Stage B requires fitted frozen bus statistics and both calibrated partitions")
    if design["shared_k"] != 24 or design["delta_k"] != 8:
        raise ValueError("This baseline reuses the audited 24/8 Dual-K")
    owner.requires_grad_(True)
    owner.local_encoders.requires_grad_(False).eval()
    device = next(owner.parameters()).device
    partitions = {}
    for site in SITE_ORDER:
        partition = Partition.from_indices(tuple(partition_indices[site]), design["components"], device)
        owner.gates[site].install_partition(partition, dual=True)
        partitions[site] = partition
    optimizer = torch.optim.Adam([
        {"params": owner.matrix_bank.parameters(), "lr": optimization["rank_one_lr"]},
        {"params": owner.activation_banks.parameters(), "lr": optimization["activation_decoder_lr"]},
        {"params": owner.shared_encoders.parameters(), "lr": optimization["encoder_lr"]},
    ], betas=tuple(optimization["betas"]), weight_decay=optimization["weight_decay"])
    return partitions, optimizer


def frozen_parameter_action(x, reference, target):
    """Subtract corresponding physical weights in FP32 before multiplying the common input."""
    if reference.shape != target.shape or x.shape[-1] != reference.shape[-1]:
        raise ValueError("Weight delta needs an identical physical matrix input")
    with torch.autocast(device_type=x.device.type, enabled=False):
        return F.linear(x.detach().float(), target.detach().float() - reference.detach().float())


def term_weights(energies, bank_by_matrix):
    if set(energies) != set(ORDER[1:]) or set(bank_by_matrix.values()) != set(SITE_ORDER):
        raise ValueError("Need per-target calibration in both banks")
    weighted = {}
    for name, values in energies.items():
        if set(values) != set(bank_by_matrix) or any(not math.isfinite(e) or e < 0 for e in values.values()):
            raise ValueError("Unmatched matrices or invalid frozen energy")
        counts = Counter(bank_by_matrix[k] for k, e in values.items() if e > DELTA_ENERGY_FLOOR)
        if any(counts[p] == 0 for p in SITE_ORDER):
            raise ValueError("Each target needs a resolved matrix in each bank")
        weighted[name] = {
            matrix: 1/(6*counts[site]) if values[matrix] > DELTA_ENERGY_FLOOR else 0.0
            for matrix, site in bank_by_matrix.items()
        }
    return weighted


def reference_star_delta(local, native_delta, valid, energy, weight, *, owner_count=4):
    """All ranks see the sum, while each rank gets exactly its own physical-factor derivative.

    local is already reconstructed at the broadcast reference input with detached binary
    Delta support. Rank zero has no native_delta, energy, or weight contribution of its own.
    """
    if not dist.is_initialized() or dist.get_world_size() != owner_count:
        raise RuntimeError("Delta world size differs from the registered owners")
    rank = dist.get_rank()
    value = local.float()
    base = value.detach().contiguous().clone()
    dist.broadcast(base, src=0)
    numerical = value.new_zeros(())
    grad = torch.zeros_like(base)
    if rank != 0 and weight:
        if not math.isfinite(energy) or energy <= DELTA_ENERGY_FLOOR or native_delta.shape != value.shape:
            raise ValueError("Unresolved Delta pair or physical matrix shape mismatch")
        residual = value.detach() - base - native_delta.detach().float()
        mask = valid[..., None]
        coefficient = weight / (valid.sum().clamp_min(1)*(energy + DELTA_EPSILON))
        numerical = coefficient*(residual.square()*mask).sum()
        grad = 2*coefficient*residual*mask
    # Reduce the sum of target derivatives once. The reference sign is negative for all three.
    reduced = grad.detach().contiguous().clone()
    dist.reduce(reduced, dst=0, op=dist.ReduceOp.SUM)
    dist.all_reduce(numerical)
    signed_grad = -reduced if rank == 0 else grad
    return numerical + ((value - value.detach())*signed_grad).sum()


class FourOwnerDeltaOperators:
    """Wire the reference-star derivative to the existing indexed rank-one bank."""

    def __init__(self, owner, merged_native, reference_weights, energies):
        if owner.model_order != ORDER or dist.get_world_size() != 4:
            raise ValueError("Four matched Llama owners are required")
        self.owner = owner
        self.rank = dist.get_rank()
        if owner.local_model_key != ORDER[self.rank]:
            raise ValueError("Native model owner is out of order")
        self.targets = {key.split(".", 1)[1]: t for key, t in owner.targets.items()}
        self.banks = {k: "pre" if t.grounding_kind == "residual_pre" else "mid" for k, t in self.targets.items()}
        metadata = [(k, self.banks[k], t.d_in, t.d_out) for k, t in self.targets.items()]
        gathered = [None]*4
        dist.all_gather_object(gathered, metadata)
        if any(v != metadata for v in gathered):
            raise ValueError("Owners disagree on matrix identities or dimensions")
        self.weights = term_weights(energies, self.banks)
        self.energies = energies
        self.native = {}
        self.reference = reference_weights
        if self.rank:
            if set(reference_weights) != set(self.targets):
                raise ValueError("Every target owner needs the exact pre-merge reference weights")
            for key, target in self.targets.items():
                weight, bias, _ = logical_weight_bias(merged_native, target)
                ref = reference_weights[key]
                if bias is not None or weight.requires_grad or ref.requires_grad or ref.shape != weight.shape:
                    raise ValueError("The selected Llama matrices must be matched, bias-free and frozen")
                self.native[key] = weight

    def terms(self, capture, code, binary_support, partitions):
        support = {bank: restrict_support(binary_support[bank], partitions[bank].is_delta) for bank in SITE_ORDER}
        valid = capture.valid_anchors
        for suffix, target in self.targets.items():
            bank = self.banks[suffix]
            x = capture.matrix_inputs[target.key].detach().float().contiguous().clone()
            dist.broadcast(x, src=0)
            with torch.autocast(device_type=x.device.type, enabled=False):
                local = self.owner.matrix_bank.reconstruct(
                    target.key, x, code[bank].detach(), valid, code_semantics="binary_support",
                    support=support[bank], compute_dtype=torch.float32, sparse_backend="indexed",
                )
                weight = self.weights[ORDER[self.rank]][suffix] if self.rank else 0.0
                native = frozen_parameter_action(x, self.reference[suffix], self.native[suffix]) if weight else None
                energy = self.energies[ORDER[self.rank]][suffix] if self.rank else None
                yield target.key, bank, reference_star_delta(local, native, valid, energy, weight)


def resource_estimate(design, layouts, frozen_native):
    local = layouts["base"]
    c, width, blocks = (design[key] for key in ("components", "bus_width", "trunk_blocks"))
    layers, hidden = len(local.layers), local.hidden_size
    rank_one = c*sum(t.d_in+t.d_out for t in local.targets())
    activation = 2*layers*(c*hidden+hidden)
    private = 2*((hidden+1)*width + (width+layers)*hidden)
    trunks = 4*blocks*(2*width*width+4*width)
    readout = 2*(4*width+1)*c
    sparse = rank_one+activation+readout
    dense = 4*private+trunks
    return {"logical_matrices": 4*len(local.targets()), "rank_one_per_owner": rank_one,
            "activation_decoders_per_owner": activation, "private_bus_per_owner": private,
            "shared_trunks": trunks, "shared_readout": readout, "unique_dense_trainable": dense,
            "unique_sparse_trainable": 4*(rank_one+activation)+readout,
            "sparse_trainable_per_rank": sparse, "frozen_native_per_rank": frozen_native,
            "per_rank_fp32_grad_adam_and_bf16_sources_bytes": 16*sparse+4*(private+trunks)+2*frozen_native,
            "full_model_owned_checkpoint_bytes": 4*(12*sparse+4*(private+trunks)),
            "model_only_checkpoint_bytes": 16*(sparse+private+trunks)}
