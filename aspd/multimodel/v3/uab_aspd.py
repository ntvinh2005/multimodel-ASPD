"""Independent UAB-style dense interfaces feeding the existing ASPD gate."""

from __future__ import annotations

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F

from aspd.multimodel.v3.encoder import FeatureReadout
from aspd.multimodel.v3.model_owned import SITE_ORDER, _differentiable_all_gather

UAB_ARM = "DA3_UAB"


class LayerAdapter(nn.Module):
    """One affine block per native layer, in the registry's fixed layer order."""

    def __init__(self, layers, in_width, out_width):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(layers, out_width, in_width))
        self.bias = nn.Parameter(torch.empty(layers, out_width))
        bound = in_width ** -0.5
        nn.init.uniform_(self.weight, -bound, bound)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, rows):
        shape = rows.shape[:-2]
        ordered = rows.flatten(0, -3).transpose(0, 1)
        projected = torch.bmm(ordered, self.weight.transpose(1, 2))
        return (projected + self.bias[:, None].to(projected.dtype)).transpose(0, 1).reshape(
            *shape, *self.bias.shape
        )


class ResBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.expand = nn.Linear(width, width)
        self.contract = nn.Linear(width, width)

    def forward(self, value):
        return value + self.contract(F.gelu(self.expand(self.norm(value))))


class OwnedBus(nn.Module):
    """Private adapters and a rank-local replica of each shared trunk."""

    def __init__(self, layers, hidden, width, blocks):
        super().__init__()
        if width % layers:
            raise ValueError("Each explicit native layer needs a latent slice")
        self.encoder = LayerAdapter(layers, hidden, width // layers)
        self.decoder = LayerAdapter(layers, width // layers, hidden)
        self.phi_in = nn.Sequential(*(ResBlock(width) for _ in range(blocks)))
        self.phi_out = nn.Sequential(*(ResBlock(width) for _ in range(blocks)))
        self.register_buffer("center", torch.zeros(layers, hidden))
        self.register_buffer("scale", torch.ones(layers, hidden))
        self.register_buffer("fitted", torch.zeros((), dtype=torch.bool))

    @torch.no_grad()
    def fit_statistics(self, rows, relative_floor):
        if bool(self.fitted):
            raise ValueError("UAB normalization can only be fit once")
        variance, center = torch.var_mean(rows.float(), dim=0, correction=0)
        floor = (variance.mean(-1, keepdim=True).sqrt() * relative_floor).clamp_min(1e-8)
        self.center.copy_(center)
        self.scale.copy_(variance.sqrt().maximum(floor))
        self.fitted.fill_(True)

    def normalize(self, rows):
        return (rows.float() - self.center) / self.scale

    def encode(self, rows):
        return self.phi_in(self.encoder(self.normalize(rows)).flatten(-2))

    def decode_normalized(self, latent):
        return self.decoder(self.phi_out(latent).unflatten(-1, self.decoder.weight.shape[:1] + (
            self.decoder.weight.shape[-1],
        )))

    def native_output(self, normalized):
        return normalized.float() * self.scale + self.center

    def forward(self, activations):
        return self.encode(torch.stack(tuple(activations), dim=-2)).unsqueeze(-2)


class PairedReadout(nn.Module):
    def __init__(self, width, architecture, objective):
        super().__init__()
        self.pair = nn.Identity()
        self.readout = FeatureReadout(
            2 * width, architecture.dictionary_size, "mean",
            logit_normalization=objective.gate_logit_normalization,
            logit_normalization_epsilon=objective.gate_logit_normalization_epsilon,
        )

    def forward_with_logits(self, tokens, valid_anchors):
        reference, target = tokens["reference"], tokens["target"]
        return self.readout.forward_with_logits(
            self.pair(torch.cat(((reference + target) * 0.5, target - reference), dim=-1)),
            valid_anchors,
        )


def install_interface(owner, config, design):
    device = next(owner.parameters()).device
    rank = owner.model_order.index(owner.local_model_key)
    width = design["bus_width"]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(config.optimization.seed + rank)
        owner.local_encoders = nn.ModuleDict({
            site: OwnedBus(owner.layer_count, owner.layout.hidden_size, width, design["trunk_blocks"])
            for site in SITE_ORDER
        }).to(device)
        owner.shared_encoders = nn.ModuleDict({
            site: PairedReadout(width, config.architecture, config.objective) for site in SITE_ORDER
        }).to(device)
    owner.uab_interface = True


def shared_trunks(owner):
    for bus in owner.local_encoders.values():
        yield from bus.phi_in.parameters()
        yield from bus.phi_out.parameters()


def interface_parameter_counts(layers, hidden, width, blocks, dictionary_size):
    channels = width // layers
    private = layers * ((hidden + 1) * channels + (channels + 1) * hidden)
    shared = 2 * blocks * (2 * width * width + 4 * width)
    readout = (2 * width + 1) * dictionary_size
    return {
        "private_per_model_per_bank": private,
        "shared_per_bank": shared,
        "readout_per_bank": readout,
        "dense_parameters_per_rank": 2 * (private + shared),
        "dense_parameters_unique": 2 * (2 * private + shared),
    }


def mean_square(rows):
    return rows.float().square().mean((0, 2))


def difference_error(prediction, truth, other_prediction, other_truth):
    observed = truth.float() - other_truth.float()
    predicted = prediction.float() - other_prediction.float()
    floor = (1e-6 * (mean_square(truth) + mean_square(other_truth)) * 0.5).clamp_min(
        torch.finfo(torch.float32).tiny
    )
    return ((mean_square(predicted - observed) / mean_square(observed).maximum(floor)).mean(), predicted, observed)


def local_info_nce(local, peer, temperature):
    with torch.autocast(device_type=local.device.type, enabled=False):
        logits = F.normalize(local.float(), dim=-1) @ F.normalize(peer.float(), dim=-1).T / temperature
    labels = torch.arange(logits.shape[0], device=logits.device)
    return F.cross_entropy(logits, labels), (logits.argmax(-1) == labels).float().mean()


class BusWarmup:
    def __init__(self, owner, config, design):
        self.owner = owner
        self.design = design
        owner.requires_grad_(False)
        owner.local_encoders.requires_grad_(True)
        self.heads = nn.ModuleDict()
        self.optimizer = torch.optim.Adam([
            {"params": [parameter for bus in owner.local_encoders.values()
                        for layer in (bus.encoder, bus.decoder) for parameter in layer.parameters()],
             "lr": config.optimization.activation_decoder_lr},
            {"params": list(shared_trunks(owner)), "lr": config.optimization.encoder_lr},
        ], betas=config.optimization.betas, weight_decay=config.optimization.weight_decay)

    def _pool(self, capture, pool_scale=None):
        owner = self.owner
        world = len(owner.model_order)
        rank = owner.model_order.index(owner.local_model_key)
        loss_sums = dict.fromkeys(("total", "activation", "dense_difference", "auxk", "internal", "delta"), 0.0)
        details = {}
        for site in SITE_ORDER:
            bus = owner.local_encoders[site]
            truth = torch.stack([layer[capture.valid_anchors] for layer in capture.activations[site]], dim=1)
            if not bool(bus.fitted):
                if pool_scale is None:
                    raise ValueError("Held-out UAB cannot fit normalization")
                bus.fit_statistics(truth, self.design["normalizer_relative_floor"])
            local = bus.encode(truth)
            other = _differentiable_all_gather(local.contiguous(), expected_world_size=world)[1 - rank]
            prediction = bus.decode_normalized(local)
            cross_prediction = bus.decode_normalized(other)
            target = bus.normalize(truth)
            native = bus.native_output(prediction)
            distant = _differentiable_all_gather(native.contiguous(), expected_world_size=world)[1 - rank]
            targets = [torch.empty_like(truth) for _ in range(world)]
            dist.all_gather(targets, truth.contiguous())
            difference, predicted, observed = difference_error(native, truth, distant, targets[1 - rank])
            self_loss = F.mse_loss(prediction.float(), target)
            cross_loss = F.mse_loss(cross_prediction.float(), target)
            info_nce, retrieval = local_info_nce(local, other, self.design["temperature"])
            total = (self_loss + self.design["cross_weight"] * cross_loss
                     + self.design["nce_weight"] * info_nce + self.design["difference_weight"] * difference)
            if pool_scale is not None:
                (total * pool_scale * 0.5 / world).backward()
                for field, value in (("total", total), ("activation", self_loss), ("dense_difference", difference)):
                    loss_sums[field] += float(value.detach()) * 0.5 / world
                for field, value in (("self", self_loss), ("cross", cross_loss), ("nce", info_nce),
                                     ("difference", difference), ("retrieval", retrieval)):
                    details[f"loss/uab_{field}/{site}/{owner.local_model_key}"] = float(value.detach())
            else:
                variance = mean_square(target - target.mean(0)).clamp_min(1e-12)
                details[site] = {
                    "self_fvu_by_layer": (mean_square(prediction - target) / variance).tolist(),
                    "cross_fvu_by_layer": (mean_square(cross_prediction - target) / variance).tolist(),
                    "native_self_fvu_by_layer": (
                        mean_square(native - truth)
                        / mean_square(truth.float() - truth.float().mean(0)).clamp_min(1e-12)
                    ).tolist(),
                    "difference_relative_error": float(difference),
                    "difference_cosine": float(F.cosine_similarity(
                        predicted.flatten(), observed.flatten(), dim=0,
                    )),
                    "matched_top1": float(retrieval),
                }
        return loss_sums | details if pool_scale is not None else details

    def backward(self, capture, pool_scale):
        return self._pool(capture, pool_scale)

    @torch.no_grad()
    def measure(self, capture):
        return self._pool(capture)

    def finish(self):
        self.owner.requires_grad_(True)
        self.owner.local_encoders.requires_grad_(False).eval()


def transition_decision(pools, design):
    rows = [bank for pool in pools for owner in pool["models"] for bank in owner.values()]
    return bool(rows) and all(
        max(row["native_self_fvu_by_layer"]) < design["maximum_native_layer_fvu"]
        and sum(row["cross_fvu_by_layer"]) / len(row["cross_fvu_by_layer"]) < design["maximum_cross_mean_fvu"]
        and row["difference_relative_error"] < design["maximum_difference_relative_error"]
        and row["difference_cosine"] > 0
        for row in rows
    )


def compare_replayed_owner(model, checkpoint, rank):
    """Compare reconstructed state against the pilot without importing its tensors into training."""
    import torch.distributed.checkpoint as dcp

    reader = dcp.FileSystemReader(checkpoint / f"rank-{rank:05d}" / "dcp")
    metadata = reader.read_metadata().state_dict_metadata
    live = model.state_dict()
    if {f"model.{name}" for name in live} != set(metadata):
        raise ValueError("UAB replay and pilot tensor inventories differ")
    expected = {}
    for name, value in live.items():
        record = metadata[f"model.{name}"]
        if record.size != value.shape or record.properties.dtype != value.dtype:
            raise ValueError(f"UAB replay shape or dtype changed: {name}")
        expected[name] = torch.empty_like(value, device="cpu")
    dcp.load({"model": expected}, storage_reader=reader, no_dist=True)
    mismatches = [
        name for name, saved in expected.items()
        if not torch.equal(
            saved.contiguous().reshape(-1).view(torch.uint8),
            live[name].detach().cpu().contiguous().reshape(-1).view(torch.uint8),
        )
    ]
    return {"rank": rank, "tensors_compared": len(expected), "mismatches": mismatches}
