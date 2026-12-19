"""Dense warm-up on the existing ASPD pre-readout representation."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager

import torch
import torch.distributed as dist
from torch import Tensor, nn

from aspd.multimodel.v3.model_owned import SITE_ORDER, _differentiable_all_gather

CONTROL_ARM = "DA3_CENTERED"
STAGED_ARM = "DA3_STAGED"
STAGED_ARMS = frozenset((CONTROL_ARM, STAGED_ARM))


def encoder_modules(owner):
    if getattr(owner, "uab_interface", False):
        return (owner.local_encoders,)
    return (
        owner.local_encoders, *(module for shared in owner.shared_encoders.values()
                                for module in (shared.input_adapter, shared.cross)),
    )


def freeze_representation(owner):
    for module in encoder_modules(owner):
        module.requires_grad_(False).eval()


def dense_losses(prediction, truth, other_prediction, other_truth, *, weight, relative_floor, world):
    """One owner's native reconstruction and its share of the paired difference loss."""
    prediction, truth, other_prediction, other_truth = (
        tensor.float() for tensor in (prediction, truth, other_prediction, other_truth)
    )
    # The reduction over rows and width leaves a separate scale per native layer.
    other_truth, truth = other_truth.detach(), truth.detach()
    native_energy = (truth.square().mean((0, 2)) + other_truth.square().mean((0, 2))) / 2
    floor = (relative_floor * native_energy).clamp_min(torch.finfo(torch.float32).tiny)
    variance = (truth - truth.mean(0)).square().mean((0, 2)).maximum(floor)
    native = ((prediction - truth).square().mean((0, 2)) / variance).mean() / world
    native_delta = truth - other_truth
    prediction_delta = prediction - other_prediction
    scale = native_delta.square().mean((0, 2)).maximum(floor)
    delta = ((prediction_delta - native_delta).square().mean((0, 2)) / scale).mean() / world
    return native + weight * delta, native, delta


class DenseWarmup:
    def __init__(self, owner, config, design):
        self.owner = owner
        self.design = design
        self.width = owner.layout.hidden_size
        self.layer_count = owner.layer_count
        device = next(owner.parameters()).device
        # Keep head initialization off the sparse optimizer's original RNG stream.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(config.optimization.seed)
            self.heads = nn.ModuleDict({
                site: nn.Linear(config.architecture.cross_model_width, self.layer_count * self.width)
                for site in SITE_ORDER
            }).to(device)
        owner.requires_grad_(False)
        for module in encoder_modules(owner):
            module.requires_grad_(True)
        self.optimizer = torch.optim.Adam(
            [
                {"params": [p for p in owner.parameters() if p.requires_grad], "lr": config.optimization.encoder_lr},
                {"params": self.heads.parameters(), "lr": config.optimization.activation_decoder_lr},
            ],
            betas=config.optimization.betas, weight_decay=config.optimization.weight_decay,
        )

    def backward(self, capture, pool_scale):
        owner = self.owner
        world = len(owner.model_order)
        rank = owner.model_order.index(owner.local_model_key)
        total_local = native_local = difference_local = 0.0
        details = {}
        for site in SITE_ORDER:
            local_tokens = owner.local_encoders[site](capture.activations[site])
            gathered = _differentiable_all_gather(local_tokens, expected_world_size=world)
            mixed = owner.shared_encoders[site].representation(dict(zip(owner.model_order, gathered, strict=True)))
            pooled = mixed.mean(dim=2)[capture.valid_anchors]
            prediction = self.heads[site](pooled).reshape(-1, self.layer_count, self.width)
            truth = torch.stack(tuple(layer[capture.valid_anchors] for layer in capture.activations[site]), dim=1)
            predictions = _differentiable_all_gather(prediction, expected_world_size=world)
            truths = [torch.empty_like(truth) for _ in range(world)]
            dist.all_gather(truths, truth)
            total, native, difference = dense_losses(
                prediction, truth, predictions[1 - rank], truths[1 - rank],
                weight=self.design["dense_difference_weight"],
                relative_floor=self.design["dense_energy_relative_floor"], world=world,
            )
            (0.5 * pool_scale * total).backward()
            total_local += 0.5 * float(total.detach())
            native_local += 0.5 * float(native.detach())
            difference_local += 0.5 * float(difference.detach())
            details[f"loss/dense_difference/{site}/{owner.local_model_key}"] = float(difference.detach()) * world
        return {"total": total_local, "activation": native_local, "auxk": 0.0, "internal": 0.0,
                "delta": 0.0, "dense_difference": difference_local, **details}

    def finish(self):
        self.owner.requires_grad_(True)
        freeze_representation(self.owner)


def gram_rank(values: Tensor, *, centered: bool) -> float:
    x = values.double()
    if centered:
        x = x - x.mean(0)
    spectrum = torch.linalg.eigvalsh(x @ x.T).clamp_min(0)
    mass = spectrum.sum()
    if not bool(mass > 0):
        return 0.0
    fractions = spectrum / mass
    return float((-torch.special.xlogy(fractions, fractions).sum()).exp())


@contextmanager
def representation_ranks(owner, valid, count):
    """Use evenly spaced valid rows and a FP64 anchor Gram at each actual boundary."""
    indices = valid.flatten().nonzero().flatten()
    picked = torch.arange(count, device=valid.device) * indices.numel() // count
    indices = indices[picked]
    data = {}

    @torch.no_grad()
    def observe(x, name):
        flat = x.detach()
        if flat.ndim == 2:
            picks = torch.arange(count, device=flat.device) * flat.shape[0] // count
            rows = flat[picks]
        else:
            rows = flat.reshape(valid.numel(), -1)[indices]
        for measure, centered in (("centered", True), ("uncentered", False)):
            data[f"diagnostic/rank/{name}/{measure}"] = gram_rank(rows, centered=centered)

    with ExitStack() as stack:
        for site in SITE_ORDER:
            local, shared = owner.local_encoders[site], owner.shared_encoders[site]
            if getattr(owner, "uab_interface", False):
                prefix = f"{site}/{owner.local_model_key}"
                for name, module in (("bus_latent", local.phi_in), ("readout", shared.readout.output)):
                    stack.callback(module.register_forward_hook(
                        lambda _module, _args, output, label=f"{prefix}/{name}": observe(output, label)
                    ).remove)

                def paired(_module, _args, output, prefix=prefix):
                    mean, difference = output.chunk(2, dim=-1)
                    observe(mean, f"{prefix}/latent_mean")
                    observe(difference, f"{prefix}/latent_difference")

                stack.callback(shared.pair.register_forward_hook(paired).remove)
                continue
            for name, module in (("packer_output", local.packer), ("private_output", local.intra),
                                 ("shared_output", shared.cross), ("readout", shared.readout.output)):
                label = f"{site}/{owner.local_model_key}/{name}"

                def hook(_module, _args, output, label=label, name=name):
                    observe(output.mean(dim=2) if name == "shared_output" else output, label)

                stack.callback(module.register_forward_hook(hook).remove)
            label = f"{site}/{owner.local_model_key}/packer_input"
            stack.callback(local.packer.register_forward_pre_hook(
                lambda _module, args, label=label: observe(args[0], label)
            ).remove)
        yield data


def compare_heldout(staged, controls, criteria):
    """Classify using fixed-pool measurements and both control training clocks."""
    def summarize_logit_kl(record):
        rows = [row for pool in record["pools"] for model in pool["models"] for row in model["logit_faithfulness"]]
        return sum(row["kl_native_to_reconstructed_sum"] for row in rows) / sum(
            row["next_token_rows"] for row in rows
        )

    staged_pool_order = [pool["ordered_anchors_sha256"] for pool in staged["pools"]]
    checks = {}
    for name, control in controls.items():
        if [pool["ordered_anchors_sha256"] for pool in control["pools"]] != staged_pool_order:
            raise ValueError("Staged and centered hold-out pool orders differ")
        contrast = {}
        for site in SITE_ORDER:
            actual, original = staged["banks"][site], control["banks"][site]
            contrast[site] = {
                "dictionary_relative_gain": actual["median_effective_dictionary_size"]
                / original["median_effective_dictionary_size"] - 1,
                "top_10_firing_share_change": actual["top_10_firing_share"] - original["top_10_firing_share"],
                "activation_fvu_change": actual["activation_fvu"] - original["activation_fvu"],
                "internal_fvu_change": actual["internal_fvu"] - original["internal_fvu"],
                "delta_error_relative_change": actual["delta_error"] / original["delta_error"] - 1,
                "delta_cosine_change": (
                    actual["delta_cosine"] - original["delta_cosine"]
                    if actual.get("delta_cosine") is not None and original.get("delta_cosine") is not None else None
                ),
            }
        kl = summarize_logit_kl(staged) - summarize_logit_kl(control)
        checks[name] = {
            "banks": contrast, "next_token_kl_change": kl,
            "improves_diversity": any(
                bank["dictionary_relative_gain"] >= criteria["minimum_relative_dictionary_gain"]
                and bank["top_10_firing_share_change"] < 0 for bank in contrast.values()
            ) and all(bank["dictionary_relative_gain"] >= -criteria["minimum_relative_dictionary_gain"]
                      for bank in contrast.values()),
            "preserves_faithfulness": (
                kl <= criteria["maximum_logit_kl_relative_increase"] * summarize_logit_kl(control)
                and all(
                    max(bank["activation_fvu_change"], bank["internal_fvu_change"]) <= criteria["maximum_fvu_increase"]
                    and bank["delta_error_relative_change"] <= criteria["maximum_relative_delta_error_increase"]
                    and bank["delta_cosine_change"] is not None
                    and bank["delta_cosine_change"] >= -criteria["maximum_delta_cosine_decrease"]
                    for bank in contrast.values()
                )
            ),
        }
    diversity = [value["improves_diversity"] for value in checks.values()]
    faithfulness = all(value["preserves_faithfulness"] for value in checks.values())
    if any(diversity) and not faithfulness:
        label = "DIVERSITY_RECONSTRUCTION_TRADEOFF"
    elif all(diversity) and staged["dictionary_health"]["passed"]:
        label = "COLLAPSE_MITIGATED"
    elif any(diversity):
        label = "PARTIAL_IMPROVEMENT"
    else:
        label = "NO_IMPROVEMENT"
    return {"classification": label, "checks": checks, "extend_sparse_training": label == "COLLAPSE_MITIGATED"}
