"""Four-owner Stage A, calibration, and sparse ASPD updates."""

import hashlib
from collections import Counter
from contextlib import nullcontext
from math import sqrt
from warnings import warn

import torch
import torch.distributed as dist
from torch import Tensor, nn

from aspd.multimodel.v3.activation_targets import prepare_activation_target
from aspd.multimodel.v3.delta_aspd import (
    DELTA_ENERGY_FLOOR,
    Partition,
    calibrated_coefficient,
    restrict_support,
)
from aspd.multimodel.v3.hooks import logical_weight_bias
from aspd.multimodel.v3.llama_four import (
    ORDER,
    FourWayReadout,
    frozen_parameter_action,
    reference_star_delta,
    sampled_spectrum,
    warmup_bank,
)
from aspd.multimodel.v3.objective import auxk_dead_feature_loss, full_activation_fvu, masked_fvu
from aspd.multimodel.v3.production_stream import ModelPoolInputs
from aspd.multimodel.v3.reconstruction import ActivationDecoder, RankOneMatrixBank
from aspd.multimodel.v3.sparse_support import prepare_sparse_support
from aspd.multimodel.v3.training_capture import FamilyCapture, capture_family_pool
from aspd.multimodel.v3.uab_aspd import OwnedBus

from .firing import firing_record

SITES = ("pre", "mid")


def gather(value):
    peers = [torch.empty_like(value) for _ in ORDER]
    dist.all_gather(peers, value.contiguous())
    return peers


def select(scores, groups, budgets):
    """Select exact pool-wide slots. Ties prefer anchor, then ascending feature ID."""
    anchors = scores.shape[1]
    selected = torch.zeros_like(scores, dtype=torch.bool)
    for group, budget in zip(groups, budgets, strict=True):
        flat = scores.index_select(-1, group).reshape(-1)
        count = anchors * budget
        # TopK determines the cutoff. Nonzero enforces deterministic ordering of ties.
        cutoff = flat.topk(count, sorted=False).values.min()
        greater = (flat > cutoff).nonzero().flatten()
        tie = (flat == cutoff).nonzero().flatten()[: count - greater.numel()]
        positions = torch.cat((greater, tie))
        selected[0, positions // group.numel(), group[positions % group.numel()]] = True
    return selected & (scores > 0)


@torch.no_grad()
def unified_batch_topk(scores: Tensor, valid: Tensor, k: int) -> Tensor:
    """Select across all valid anchor-feature locations; ties follow flattened order."""
    selected = torch.zeros_like(scores, dtype=torch.bool)
    flat = scores[valid].flatten()
    slots = min(flat.numel(), k * (flat.numel() // scores.shape[-1]))
    if not slots:
        return selected
    cutoff = torch.topk(flat, slots, sorted=False).values.min()
    above = flat > cutoff
    ties = (flat == cutoff).nonzero().flatten()[: slots - int(above.sum())]
    above[ties] = True
    selected[valid] = (above & (flat > 0)).reshape(-1, scores.shape[-1])
    return selected


def bank_name(target):
    return "pre" if target.grounding_kind == "residual_pre" else "mid"


def energy_weights(energies, banks):
    if set(energies) != set(ORDER[1:]) or set(banks.values()) != set(SITES):
        raise ValueError("Calibration requires three matched pairs and both banks")
    result = {}
    for model, values in energies.items():
        if set(values) != set(banks) or any(
            not 0 <= value < float("inf") for value in values.values()
        ):
            raise ValueError("Invalid calibrated native energy")
        counts = Counter(banks[key] for key, value in values.items() if value > DELTA_ENERGY_FLOOR)
        result[model] = {
            key: 1 / (len(SITES) * (len(ORDER) - 1) * counts[banks[key]])
            if value > DELTA_ENERGY_FLOOR
            else 0.0
            for key, value in values.items()
        }
    return result


def accumulate_gradient_terms(statistics, internal, delta, parameters, *, retain_graph):
    """Measure only physical-factor gradients before the write-vector projection."""
    gradients = [
        torch.autograd.grad(term, parameters, retain_graph=retain_graph)
        if term.requires_grad
        else ()
        for term in (internal, delta)
    ]
    with torch.no_grad():
        for index, group in enumerate(gradients):
            for gradient in group:
                statistics[index] += gradient.norm(dtype=torch.float64).square()
        for left, right in zip(*gradients, strict=False):
            statistics[2] += (left.flatten() @ right.flatten()).double()


def gradient_diagnostic(statistics, coefficient):
    internal_sq, delta_sq, dot = map(float, statistics)
    internal, delta = sqrt(internal_sq), sqrt(delta_sq)
    return {
        "internal_gradient_norm": internal,
        "delta_gradient_norm": delta,
        "weighted_delta_gradient_norm": coefficient * delta,
        "raw_delta_to_internal_ratio": delta / internal if internal > 0 else None,
        "weighted_delta_to_internal_ratio": coefficient * delta / internal
        if internal > 0
        else None,
        "cosine": max(-1.0, min(1.0, dot / (internal * delta))) if internal * delta > 0 else None,
    }


def joint_inverse(joint):
    mean, *deltas = joint.chunk(len(ORDER), dim=-1)
    ref = mean - sum(deltas) / len(ORDER)
    return dict(zip(ORDER, (ref, *(ref + difference for difference in deltas)), strict=True))


@torch.no_grad()
def firing_health(selected, dead, shared_capacity, budgets):
    counts = selected.sum(dim=(0, 1), dtype=torch.int32)
    anchors = selected.shape[0] * selected.shape[1]
    if shared_capacity is None:
        return firing_record(
            counts.tolist(),
            anchors=anchors,
            shared_capacity=None,
            slots=[anchors * budgets[0]],
            dead=[int(dead.sum())],
            support_histogram={"all": dict(Counter(selected.sum(dim=-1).flatten().tolist()))},
        )
    stats = torch.cat(
        (
            counts,
            dead[:shared_capacity].sum().reshape(1),
            dead[shared_capacity:].sum().reshape(1),
        )
    ).tolist()
    anchors = selected.shape[0] * selected.shape[1]
    return firing_record(
        stats[:-2],
        anchors=anchors,
        shared_capacity=shared_capacity,
        slots=[anchors * budget for budget in budgets],
        dead=stats[-2:],
        support_histogram={
            name: dict(Counter(part.sum(dim=-1).flatten().tolist()))
            for name, part in (
                ("all", selected),
                ("shared", selected[..., :shared_capacity]),
                ("delta", selected[..., shared_capacity:]),
            )
        },
    )


@torch.no_grad()
def support_redundancy(support, *, max_features=32):
    firing = support.squeeze(0)
    counts = firing.sum(0)
    active = torch.argsort(counts, descending=True, stable=True)[:max_features]
    active = active[counts[active] > 0]
    if active.numel() < 2:
        return {"features": active.tolist(), "mean_pairwise_coactivation_cosine": None}
    active_rows = firing[:, active].float()
    unit = active_rows / counts[active].sqrt()
    similarity = unit.T @ unit
    n = active.numel()
    return {
        "features": active.tolist(),
        "mean_pairwise_coactivation_cosine": float(
            (similarity.sum() - similarity.trace()) / (n * (n - 1))
        ),
    }


@torch.no_grad()
def reconstruction_sums(prediction, truth):
    prediction, truth = prediction.float(), truth.float()
    centered = truth - truth.mean(dim=(0, 1), keepdim=True)
    return {
        "residual_squared": float((prediction - truth).square().sum()),
        "native_energy": float(truth.square().sum()),
        "prediction_energy": float(prediction.square().sum()),
        "dot": float((prediction * truth).sum()),
        "centered_native_energy": float(centered.square().sum()),
    }


@torch.no_grad()
def physical_action_norms(factors, inputs, support, *, codes=None, max_instances=128):
    n = min(max_instances, support.n_active)
    if not n:
        return {"active_instances": 0, "sampled_instances": 0, "quantiles": None}
    indices = torch.arange(n, device=inputs.device) * support.n_active // n
    feature, position = support.feature[indices], support.position[indices]
    x = inputs.flatten(0, -2)[position].float()
    reads = (factors.V[feature] * x).sum(dim=-1)
    norms = reads.abs() * factors.U[feature].norm(dim=-1)
    samples = {}
    if codes is not None:
        limit = min(16, n)
        amplitudes = codes.flatten(0, -2)[position[:limit], feature[:limit]]
        samples["samples"] = [
            {
                "anchor": a,
                "component": i,
                "activation_amplitude": activation,
                "signed_read": read,
                "contribution_norm": norm,
            }
            for a, i, activation, read, norm in zip(
                position[:limit].tolist(),
                feature[:limit].tolist(),
                amplitudes.tolist(),
                reads[:limit].tolist(),
                norms[:limit].tolist(),
                strict=True,
            )
        ]
    return {
        **samples,
        "active_instances": support.n_active,
        "sampled_instances": n,
        "quantiles": torch.quantile(
            norms, norms.new_tensor([0, 0.25, 0.5, 0.75, 0.95, 1])
        ).tolist(),
    }


class Owner(nn.Module):
    def __init__(self, settings, layout, native, reference, device, *, enable_sparse=True):
        super().__init__()
        self.spec = settings
        self.rank = ORDER.index(layout.key)
        self.layout, self.device = layout, device
        self.targets = layout.targets()
        self.banks = {target.key.split(".", 1)[1]: bank_name(target) for target in self.targets}
        self.bank_counts = Counter(self.banks.values())
        # Avoid checkpointing the source model. Native weights are independently re-verified.
        self.__dict__["native"] = native
        self.reference = reference
        self.native_weights = {
            target.key.split(".", 1)[1]: logical_weight_bias(native, target)[0]
            for target in self.targets
        }
        self.design = settings.resolved()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(settings.seed + self.rank)
            self.bus = nn.ModuleDict(
                {
                    site: OwnedBus(8, layout.hidden_size, settings.bus_width, settings.trunk_blocks)
                    for site in SITES
                }
            ).to(device)
        for parameter in self.trunks():
            dist.broadcast(parameter.detach(), src=0)
        if enable_sparse:
            self.enable_sparse()

    def enable_sparse(self):
        if hasattr(self, "readout"):
            return
        settings, layout, device = self.spec, self.layout, self.device
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(settings.seed + 4096)
            self.readout = nn.ModuleDict(
                {
                    site: FourWayReadout(
                        settings.bus_width, settings.components, settings.zscore_epsilon
                    )
                    for site in SITES
                }
            ).to(device)
            torch.random.default_generator.manual_seed(settings.seed + 8192 + self.rank)
            self.decoders = nn.ModuleDict(
                {
                    site: nn.ModuleList(
                        [
                            ActivationDecoder(settings.components, layout.hidden_size)
                            for _ in range(8)
                        ]
                    )
                    for site in SITES
                }
            ).to(device)
        # This is a separate initialization stream from native and bus initialization.
        device_ids = [device.index] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=device_ids):
            torch.random.default_generator.manual_seed(settings.seed + 12288 + self.rank)
            if device.type == "cuda":
                torch.cuda.manual_seed(settings.seed + 12288 + self.rank)
            self.factors = RankOneMatrixBank(
                self.targets, settings.components, device=device, dtype=torch.float32
            )
        for parameter in self.readout.parameters():
            dist.broadcast(parameter.detach(), src=0)
        for site in SITES:
            self.register_buffer(
                f"{site}_age", torch.zeros(settings.components, dtype=torch.long, device=device)
            )
        if not settings.unified:
            indices = tuple(range(settings.components * 3 // 4, settings.components))
            self.partitions = {
                site: Partition.from_indices(indices, settings.components, device) for site in SITES
            }

    def trunks(self):
        for bus in self.bus.values():
            yield from bus.phi_in.parameters()
            yield from bus.phi_out.parameters()

    def freeze_bus(self):
        self.bus.zero_grad(set_to_none=True)
        self.bus.requires_grad_(False).eval()

    def optimizer(self, stage):
        if stage == "A":
            return torch.optim.Adam(
                self.bus.parameters(), lr=self.spec.encoder_lr, betas=(0.9, 0.99), foreach=False
            )
        self.enable_sparse()
        self.freeze_bus()
        return torch.optim.Adam(
            [
                {"params": self.readout.parameters(), "lr": self.spec.encoder_lr},
                {"params": self.decoders.parameters(), "lr": self.spec.activation_lr},
                {"params": self.factors.parameters(), "lr": self.spec.rank_one_lr},
            ],
            betas=(0.9, 0.99),
            foreach=False,
        )

    def capture(self, models):
        pad = self.native.config.pad_token_id
        pool = models[self.layout.key]

        def capture_chunk(rows):
            return capture_family_pool(
                self.native,
                self.layout,
                rows,
                pad_token_id=0 if pad is None else pad,
                device=self.device,
                early_exit=True,
            )

        chunk_size = self.spec.native_documents_per_forward
        if len(pool.input_ids) <= chunk_size:
            return capture_chunk(pool)
        groups = [[] for _ in range((len(pool.input_ids) + chunk_size - 1) // chunk_size)]
        for position, document in enumerate(pool.anchor_document_indices):
            groups[document // chunk_size].append(position)
        result = None
        with torch.no_grad():
            for group, positions in enumerate(groups):
                if not positions:
                    continue
                lower, upper = group * chunk_size, (group + 1) * chunk_size
                rows = ModelPoolInputs(
                    pool.input_ids[lower:upper],
                    pool.attention_masks[lower:upper],
                    tuple(pool.anchor_document_indices[i] - lower for i in positions),
                    tuple(pool.anchor_token_indices[i] for i in positions),
                )
                chunk = capture_chunk(rows)
                if result is None:

                    def allocate(value):
                        return value.new_empty((1, len(pool.anchor_token_indices), value.shape[-1]))

                    result = FamilyCapture(
                        self.layout.key,
                        tuple(map(allocate, chunk.residual_pre)),
                        tuple(map(allocate, chunk.residual_mid)),
                        {k: allocate(value) for k, value in chunk.matrix_inputs.items()},
                        {k: allocate(value) for k, value in chunk.matrix_outputs.items()},
                    )
                indices = torch.tensor(positions, device=self.device)
                for site in SITES:
                    own = getattr(result, f"residual_{site}")
                    for dst, src in zip(own, getattr(chunk, f"residual_{site}"), strict=True):
                        dst.index_copy_(1, indices, src)
                for attr in ("matrix_inputs", "matrix_outputs"):
                    for key, value in getattr(chunk, attr).items():
                        getattr(result, attr)[key].index_copy_(1, indices, value)
        result.validate(self.layout, len(pool.anchor_token_indices))
        return result

    @staticmethod
    def truth(capture):
        return {p: torch.stack(getattr(capture, f"residual_{p}"), dim=-2) for p in SITES}

    @torch.no_grad()
    def fit(self, captures):
        stats = {}
        count = 0
        for capture in captures:
            for site, value in self.truth(capture).items():
                value = value.squeeze(0).double()
                old_sum, old_sq = stats.get(site, (0, 0))
                stats[site] = old_sum + value.sum(0), old_sq + value.square().sum(0)
            count += value.shape[0]
        if count < 2:
            raise ValueError("Normalization requires separate calibration anchors")
        for site, (total, squares) in stats.items():
            mean = total / count
            variance = (squares / count - mean.square()).clamp_min(0)
            floor = (
                variance.mean(-1, keepdim=True).sqrt() * self.spec.normalizer_relative_floor
            ).clamp_min(1e-8)
            bus = self.bus[site]
            bus.center.copy_(mean)
            bus.scale.copy_(variance.sqrt().maximum(floor))
            bus.fitted.fill_(True)

    def dense_pool(self, capture, backward_scale=None):
        terms, diagnostics = [], {}
        for site, truth in self.truth(capture).items():
            bank_detail = {} if backward_scale is None else None
            terms.append(
                warmup_bank(
                    self.bus[site],
                    truth.squeeze(0),
                    self.design,
                    self.rank,
                    diagnostics=bank_detail,
                )
            )
            if bank_detail is not None:
                diagnostics[site] = bank_detail
        loss = sum(terms) / len(SITES)
        if backward_scale is not None:
            (loss * backward_scale).backward()
        value = loss.detach().clone()
        dist.all_reduce(value)
        return {"dense_objective": float(value), **diagnostics}

    def codes(self, capture, update=False, diagnostics=None):
        scores, selections = {}, {}
        for site, truth in self.truth(capture).items():
            with torch.no_grad():
                local = self.bus[site].encode(truth).unsqueeze(-2)
                z = dict(zip(ORDER, gather(local), strict=True))
                valid = torch.ones(truth.shape[:2], dtype=torch.bool, device=self.device)
            if diagnostics is None:
                scores[site] = self.readout[site](z, valid)
            else:
                scores[site], logits = self.readout[site].forward_with_logits(z, valid)
                diagnostics[f"latent_spectrum/{site}"] = sampled_spectrum(local)
                diagnostics[f"logit_spectrum/{site}"] = sampled_spectrum(logits)
                raw = self.readout[site].readout.latest_projection_logits
                diagnostics[f"raw_logit_spectrum/{site}"] = sampled_spectrum(raw)
            with torch.no_grad():
                if self.spec.unified:
                    selected = unified_batch_topk(scores[site], valid, self.spec.top_k)
                else:
                    part = self.partitions[site]
                    selected = select(
                        scores[site],
                        (part.shared, part.delta),
                        (self.spec.shared_k, self.spec.delta_k),
                    )
                canonical = selected.to(torch.uint8)
                dist.broadcast(canonical, src=0)
                disagreement = (canonical.bool() != selected).any().to(torch.int32)
                dist.all_reduce(disagreement, op=dist.ReduceOp.MAX)
                if disagreement.item():
                    raise RuntimeError("Owners disagree on positive gate support")
                age = getattr(self, f"{site}_age")
                if update:
                    age.add_(1).masked_fill_(selected.any(dim=(0, 1)), 0)
                selections[site] = selected
                if diagnostics is not None and self.rank == 0:
                    diagnostics[f"coactivation/{site}"] = support_redundancy(selected)
        return scores, selections, valid

    def plain_loss(self, target, capture, code, valid, support, metrics=None):
        inputs = capture.matrix_inputs[target.key]
        compute = torch.bfloat16 if inputs.is_cuda else torch.float32
        prediction = self.factors.reconstruct(
            target.key,
            inputs,
            code,
            valid,
            code_semantics="binary_support",
            support=support,
            compute_dtype=compute,
        )
        truth = capture.matrix_outputs[target.key]
        if metrics is not None:
            with torch.no_grad():
                metrics[f"internal_energy/{target.key}"] = {
                    **reconstruction_sums(prediction, truth),
                    "component_norms": physical_action_norms(
                        self.factors.components[target.key.replace(".", "__dot__")],
                        inputs,
                        support,
                        codes=code if self.spec.unified else None,
                    ),
                }
        return masked_fvu(prediction, truth, valid)

    def common_input(self, target, capture):
        x = capture.matrix_inputs[target.key].detach().float().contiguous().clone()
        dist.broadcast(x, src=0)
        return x

    @torch.no_grad()
    def full_dictionary_delta(self, target, capture, code, valid, support):
        """Matched-input difference, using all selected components and native BF16 weights."""
        suffix = target.key.split(".", 1)[1]
        x = self.common_input(target, capture)
        prediction = self.factors.reconstruct(
            target.key,
            x,
            code,
            valid,
            code_semantics="binary_support",
            support=support,
            compute_dtype=torch.float32,
        )
        ref_prediction = prediction.clone() if not self.rank else torch.empty_like(prediction)
        dist.broadcast(ref_prediction, src=0)
        weight = self.native_weights[suffix]
        sums = torch.zeros(4, dtype=torch.float64, device=self.device)
        # Bound temporary FP32 weight/action memory and avoid resident copies of reference weights.
        for start in range(0, weight.shape[0], 512):
            stop = min(start + 512, weight.shape[0])
            rows = weight[start:stop]
            reference = rows.contiguous() if not self.rank else torch.empty_like(rows).contiguous()
            dist.broadcast(reference, src=0)
            if self.rank:
                observed = frozen_parameter_action(x, reference, rows)[valid]
                reconstructed = (prediction[..., start:stop] - ref_prediction[..., start:stop])[
                    valid
                ]
                sums += torch.stack(
                    (
                        (reconstructed - observed).square().sum(dtype=torch.float64),
                        observed.square().sum(dtype=torch.float64),
                        reconstructed.square().sum(dtype=torch.float64),
                        (observed * reconstructed).sum(dtype=torch.float64),
                    )
                )
        if self.rank:
            return dict(
                zip(
                    ("error", "native_energy", "prediction_energy", "dot"),
                    sums.tolist(),
                    strict=True,
                )
            )

    def delta_term(
        self, target, capture, code, valid, support, calibration, metrics=None, *, spectrum=False
    ):
        suffix = target.key.split(".", 1)[1]
        x = self.common_input(target, capture)
        prediction = self.factors.reconstruct(
            target.key,
            x,
            code,
            valid,
            code_semantics="binary_support",
            support=support,
            compute_dtype=torch.float32,
        )
        energy = calibration["energies"][self.layout.key][suffix] if self.rank else 0.0
        weight = calibration["weights"][self.layout.key][suffix] if self.rank else 0.0
        native = (
            frozen_parameter_action(x, self.reference[suffix], self.native_weights[suffix])
            if self.rank
            else None
        )
        result = reference_star_delta(prediction, native, valid, energy, weight)
        if metrics is not None:
            with torch.no_grad():
                ref = prediction.detach().clone()
                dist.broadcast(ref, src=0)
                if self.rank:
                    diff = prediction.detach() - ref
                    metrics[f"delta/{suffix}"] = {
                        "error": float((diff - native).square().sum()),
                        "native_energy": float(native.square().sum()),
                        "prediction_energy": float(diff.square().sum()),
                        "dot": float((native * diff).sum()),
                        "target_component_energy": float(prediction.detach().square().sum()),
                        "reference_component_energy": float(ref.square().sum()),
                    }
                    if spectrum:
                        metrics[f"delta_action_spectrum/{suffix}"] = sampled_spectrum(native)
        return result

    def delta_energies(self, captures):
        count = 0
        energies = Counter()
        for capture in captures:
            for target in self.targets:
                suffix = target.key.split(".", 1)[1]
                x = self.common_input(target, capture)
                if self.rank:
                    delta = frozen_parameter_action(
                        x, self.reference[suffix], self.native_weights[suffix]
                    )
                    energies[suffix] += float(delta.square().sum(dtype=torch.float64))
            count += x.shape[1]
        peers = [None] * len(ORDER)
        dist.all_gather_object(peers, {key: total / count for key, total in energies.items()})
        result = dict(zip(ORDER[1:], peers[1:], strict=True))
        return {"energies": result, "weights": energy_weights(result, self.banks)}

    def calibrate(self, energy_captures, gradient_captures):
        if self.spec.unified:
            raise ValueError("Unified Stage B does not calibrate a parameter Delta objective")
        cal = self.delta_energies(energy_captures)
        statistics = torch.zeros(3, dtype=torch.float64, device=self.device)
        # RMS norm across fixed pools, including the summed reference derivative in each pool.
        for capture in gradient_captures:
            with torch.no_grad():
                scores, selected, valid = self.codes(capture)
                support, delta = self.supports(scores, selected, valid)
            for target in self.targets:
                site = bank_name(target)
                factors = self.factors.components[target.key.replace(".", "__dot__")]
                objective = self.plain_loss(
                    target, capture, scores[site].detach(), valid, support[site]
                )
                internal = objective * (0.5 / (len(ORDER) * self.bank_counts[site]))
                difference = self.delta_term(
                    target, capture, scores[site].detach(), valid, delta[site], cal
                )
                if not bool(torch.isfinite(internal) & torch.isfinite(difference)):
                    raise FloatingPointError("Nonfinite calibration objective")
                parameters = tuple(factors.parameters())
                accumulate_gradient_terms(
                    statistics, internal, difference, parameters, retain_graph=False
                )
        local = [v.cpu().tolist() for v in gather(statistics)]
        dist.all_reduce(statistics)
        internal, delta, _ = map(float, statistics)
        resolved = any(
            weight for matrices in cal["weights"].values() for weight in matrices.values()
        )
        coefficient = calibrated_coefficient(internal, delta) if resolved else 0.0
        unresolved_banks = {
            model: [
                site
                for site in SITES
                if not any(weight for key, weight in weights.items() if self.banks[key] == site)
            ]
            for model, weights in cal["weights"].items()
        }
        if any(unresolved_banks.values()) and self.rank == 0:
            warn(
                f"Unresolved target/bank Delta calibration: {unresolved_banks}",
                RuntimeWarning,
                stacklevel=2,
            )
        warning = (
            None
            if resolved
            else (
                "Delta coefficient is zero because all calibrated native matrix energies are below "
                "the resolution floor. Investigate adapter identity, merge precision and calibration data."
            )
        )
        if warning and self.rank == 0:
            warn(warning, RuntimeWarning, stacklevel=2)
        return {
            **cal,
            "coefficient": coefficient,
            "warning": warning,
            "unresolved_target_banks": unresolved_banks,
            "owner_gradient_squares_and_dot": dict(zip(ORDER, local, strict=True)),
            **gradient_diagnostic(statistics, coefficient),
        }

    def supports(self, scores, selected, valid):
        support = {
            site: prepare_sparse_support(selected[site].to(scores[site].dtype), valid, binary=True)
            for site in SITES
        }
        if self.spec.unified:
            return support, None
        delta = {
            site: restrict_support(support[site], self.partitions[site].is_delta) for site in SITES
        }
        return support, delta

    def sparse_pool(
        self,
        capture,
        cal=None,
        backward_scale=None,
        *,
        details=True,
        gradient_probe=False,
        evaluate_delta=False,
        measure=None,
    ):
        if self.spec.unified and (cal is not None or gradient_probe):
            raise ValueError("Unified Stage B does not accept Delta calibration or gradient probes")
        if evaluate_delta and (not self.spec.unified or backward_scale is not None):
            raise ValueError("Full-dictionary Delta is a unified held-out diagnostic")
        measure = measure or (lambda _: nullcontext())
        metrics = {}
        scores, selected, valid = self.codes(
            capture,
            update=backward_scale is not None,
            diagnostics=metrics if backward_scale is None and details else None,
        )
        support, restricted = self.supports(scores, selected, valid)
        if evaluate_delta or (gradient_probe and backward_scale is None):
            # Reuse the frozen Stage A evaluator on the identical held-out pool.
            with torch.no_grad():
                metrics.update(self.dense_pool(capture))
        statistics = (
            torch.zeros(3, dtype=torch.float64, device=self.device) if gradient_probe else None
        )
        activation_total = internal_total = aux_total = delta_total = 0.0
        for site in SITES:
            scores_proxy = scores[site].detach().requires_grad_(backward_scale is not None)
            truth = getattr(capture, f"residual_{site}")
            age = getattr(self, f"{site}_age")
            dead = age >= self.spec.dead_pools
            used_dead = int(dead.sum())
            for layer, (decoder, raw) in enumerate(zip(self.decoders[site], truth, strict=True)):
                code = scores_proxy * selected[site]
                target = prepare_activation_target(raw, valid, mode="per_anchor_l2").target
                activation, full = full_activation_fvu(
                    code, decoder, target, valid, support=support[site], sparse_backend="dense"
                )

                def observe(indices, amplitudes, *, site=site):
                    if self.spec.unified:
                        metrics[f"auxk/{site}"] = {"positive": int((amplitudes > 0).sum())}
                        return
                    partition = self.partitions[site].is_delta
                    metrics[f"auxk/{site}"] = {
                        "shared_positive": int(((amplitudes > 0) & ~partition[indices]).sum()),
                        "delta_positive": int(((amplitudes > 0) & partition[indices]).sum()),
                    }

                aux = auxk_dead_feature_loss(
                    scores_proxy,
                    decoder,
                    target,
                    full,
                    valid,
                    dead,
                    top_k_aux=self.spec.aux_k,
                    known_dead_feature_count=used_dead,
                    sparse_backend="dense",
                    dense_preserve_indexed_gradients=True,
                    selected_observer=observe if details and layer == 0 else None,
                )
                scale = 1 / (len(ORDER) * len(SITES) * len(truth))
                if backward_scale is not None:
                    (
                        (activation + self.spec.aux_coefficient * aux) * scale * backward_scale
                    ).backward()
                a, u = map(float, (activation.detach(), aux.detach()))
                activation_total += scale * a
                aux_total += scale * u
                if details:
                    key = f"{site}/{self.layout.layers[layer]}"
                    metrics[f"activation/{key}"] = a
                    if backward_scale is None:
                        metrics[f"activation_energy/{key}"] = reconstruction_sums(full, target)
            if backward_scale is not None:
                scores[site].backward(scores_proxy.grad)
            if details and self.rank == 0:
                positions = torch.stack((support[site].position, support[site].feature))
                encoded = positions.cpu().numpy().astype("<i8", copy=False).tobytes()
                metrics[f"support_sha256/{site}"] = hashlib.sha256(encoded).hexdigest()
                metrics[f"firing/{site}"] = firing_health(
                    selected[site],
                    dead,
                    None if self.spec.unified else self.partitions[site].shared.numel(),
                    (self.spec.top_k,)
                    if self.spec.unified
                    else (self.spec.shared_k, self.spec.delta_k),
                )
        for target in self.targets:
            site = bank_name(target)
            code = scores[site].detach()
            # Validation enables autograd only for this matrix. Support stays detached.
            with torch.set_grad_enabled(gradient_probe or backward_scale is not None):
                value = self.plain_loss(
                    target,
                    capture,
                    code,
                    valid,
                    support[site],
                    metrics=metrics if details and backward_scale is None else None,
                )
                scale = 0.5 / (len(ORDER) * self.bank_counts[site])
                objective = value * scale
                if not self.spec.unified:
                    delta = self.delta_term(
                        target,
                        capture,
                        code,
                        valid,
                        restricted[site],
                        cal,
                        metrics if details else None,
                        spectrum=details and backward_scale is None,
                    )
                    if statistics is not None:
                        factors = self.factors.components[target.key.replace(".", "__dot__")]
                        matrix_probe = torch.zeros_like(statistics)
                        accumulate_gradient_terms(
                            matrix_probe,
                            value * scale,
                            delta,
                            tuple(factors.parameters()),
                            retain_graph=backward_scale is not None,
                        )
                        statistics += matrix_probe
                        metrics[f"factor_gradient/{target.key}"] = gradient_diagnostic(
                            matrix_probe, cal["coefficient"]
                        )
                    objective = objective + cal["coefficient"] * delta
                    delta_total += float(delta.detach())
            if evaluate_delta:
                result = self.full_dictionary_delta(target, capture, code, valid, support[site])
                if result is not None:
                    suffix = target.key.split(".", 1)[1]
                    metrics[f"full_dictionary_delta/{suffix}"] = result
            if backward_scale is not None:
                if objective.requires_grad:
                    with measure("physical_factor_backward"):
                        (objective * backward_scale).backward()
            internal_total += float(value.detach()) * scale
            if details:
                metrics[f"internal/{target.key}"] = float(value.detach())
        if statistics is not None:
            dist.all_reduce(statistics)
            diagnostic = gradient_diagnostic(statistics, cal["coefficient"])
            if backward_scale is None:
                diagnostic["calibrated_raw_ratio"] = cal["raw_delta_to_internal_ratio"]
            metrics["factor_gradient_probe"] = diagnostic
        totals = torch.tensor(
            (activation_total, internal_total, aux_total), dtype=torch.float64, device=self.device
        )
        dist.all_reduce(totals)
        a, i, aux = map(float, totals)
        numerics = torch.tensor((a, i, aux, delta_total), device=self.device)
        if not bool(torch.isfinite(numerics).all()):
            raise FloatingPointError("Nonfinite sparse objective")
        total = a + i + self.spec.aux_coefficient * aux
        if not self.spec.unified:
            metrics["delta_loss"] = delta_total
            total += cal["coefficient"] * delta_total
        return {**metrics, "activation_fvu": a, "internal_fvu": i, "auxk": aux, "total": total}

    def finish_update(self, optimizer, stage, *, measure=None):
        measure = measure or (lambda _: nullcontext())
        shared = self.trunks() if stage == "A" else self.readout.parameters()
        with measure("distributed_gradient_sync"):
            for parameter in shared:
                if parameter.grad is None:
                    raise RuntimeError("Shared trainable parameter has no gradient")
                dist.all_reduce(parameter.grad, op=dist.ReduceOp.SUM)
        if stage == "B":
            self.factors.project_write_decoder_gradients_()
        valid = torch.ones((), dtype=torch.int32, device=self.device)
        square_norm = torch.zeros((), device=self.device)
        for group in optimizer.param_groups:
            for parameter in group["params"]:
                if parameter.grad is not None:
                    norm = parameter.grad.detach().norm()
                    square_norm += norm.square()
                    torch.minimum(valid, torch.isfinite(norm).to(torch.int32), out=valid)
        dist.all_reduce(valid, op=dist.ReduceOp.MIN)
        if not valid.item():
            raise FloatingPointError("Nonfinite owner gradient")
        with measure("adam_update"):
            optimizer.step()
        if stage == "B":
            self.factors.normalize_write_decoders_(project_gradients=False)
        return float(square_norm.sqrt())
