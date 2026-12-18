"""Replay localized centering interventions on cached Gemma 4 calibration anchors."""

import argparse
import json
from pathlib import Path

import torch
from torch import Tensor
from torch.distributed.checkpoint import FileSystemReader, load
from torch.distributed.checkpoint.default_planner import DefaultLoadPlanner
from torch.nn import functional as F

from aspd.multimodel.batch_topk import batch_topk
from aspd.multimodel.config import SparsitySpec
from aspd.multimodel.v3.activation_targets import prepare_activation_target
from aspd.multimodel.v3.data import write_json_immutable
from aspd.multimodel.v3.encoder import pack_cross_model_tokens
from aspd.multimodel.v3.experiment_c import sha256
from aspd.multimodel.v3.experiment_e_gemma4 import ExperimentE
from aspd.multimodel.v3.model_owned import LocalSiteEncoder, SharedSiteEncoder
from aspd.multimodel.v3.objective import full_activation_fvu
from aspd.multimodel.v3.reconstruction import ActivationDecoder

CONFIG = Path("configs/multimodel/aspd_v3/experiment_e_gemma4_em.yaml")
OWNERS = ("reference", "target")
BANKS = ("pre", "mid")
BOUNDARIES = ("packer_input", "packer_output", "readout_input", "raw_logits")
MAX_DISCOVERY_FVU_INCREASE = 0.05


def restore(module, reader, prefix, device):
    metadata = reader.read_metadata().state_dict_metadata
    tensors = {}
    for name in module.state_dict():
        entry = metadata[prefix + name]
        tensors[prefix + name] = torch.empty(entry.size, dtype=entry.properties.dtype)
    load(tensors, storage_reader=reader, planner=DefaultLoadPlanner(flatten_state_dict=False), no_dist=True)
    module.load_state_dict({key.removeprefix(prefix): value for key, value in tensors.items()}, assign=True)
    return module.to(device).eval().requires_grad_(False)


def cross_fitted_offset(calibration: Tensor, *, control: bool, seed: int) -> Tensor:
    """Use only other documents. A fixed sign scramble preserves the coordinate magnitudes."""
    offset = calibration.mean(dim=(0, 1), keepdim=True)
    if control:
        generator = torch.Generator().manual_seed(seed)
        signs = torch.randint(0, 2, offset.shape, generator=generator).to(offset.device)
        offset = offset * (2 * signs - 1)
    return offset


def readout_trace(locals_, shared, residuals, offsets):
    """Apply at most one boundary intervention per forward, with frozen downstream weights."""
    traces = {}
    latent = {}
    for role in OWNERS:
        residual = residuals[role]
        traces["packer_input", role] = residual
        packed = locals_[role].packer(residual - offsets.get(("packer_input", role), 0))
        traces["packer_output", role] = packed
        latent[role] = locals_[role].intra(packed - offsets.get(("packer_output", role), 0))
    packed = pack_cross_model_tokens(latent, model_order=OWNERS).values
    pooled = shared.cross(shared.input_adapter(packed)).mean(dim=2)
    traces["readout_input", "shared"] = pooled
    logits = shared.readout.output(pooled - offsets.get(("readout_input", "shared"), 0))
    traces["raw_logits", "shared"] = logits
    return logits - offsets.get(("raw_logits", "shared"), 0), traces



def packer_gradient_norm(gradient: Tensor, residual: Tensor) -> Tensor:
    """Frobenius norm of the affine weight gradient without building the full matrix."""
    rows = residual.reshape(-1, residual.shape[-1]).double()
    upstream = gradient.reshape(rows.shape[0], -1).double()
    return ((rows @ rows.T) * (upstream @ upstream.T)).sum().clamp_min(0).sqrt()


def replay_compensated_packing(locals_, shared, pool, clean_logits, calibration, selection, valid):
    centers = {
        role: cross_fitted_offset(calibration["packer_input", role], control=False, seed=0).flatten()
        for role in OWNERS
    }
    try:
        for role in OWNERS:
            locals_[role].packer.recenter_input_(centers[role])
        compensated, _ = readout_trace(locals_, shared, pool, {})
    finally:
        for role in OWNERS:
            packer = locals_[role].packer
            packer.input_center = None
            packer.input_center_reference = None

    def selected(logits):
        scores = F.relu(F.layer_norm(logits, (logits.shape[-1],), eps=shared.readout.logit_normalization_epsilon))
        return batch_topk(scores, valid, selection).values > 0

    reference, observed = selected(clean_logits), selected(compensated)
    return compensated, {
        "raw_logit_max_abs_error": float((compensated - clean_logits).abs().max()),
        "support_flips": int((reference != observed).sum()),
        "selected_in_clean": int(reference.sum()),
        "support_jaccard": float((reference & observed).sum() / (reference | observed).sum()),
    }, centers


def first_layer_gradient_probe(locals_, shared, pool, centers, targets, decoders, valid, selection):
    """Diagnostic activation-only VJPs with the original target and gate computation."""
    with torch.enable_grad():
        packed = {
            role: locals_[role].packer(pool[role]).detach().requires_grad_()
            for role in OWNERS
        }
        tokens = {role: locals_[role].intra(packed[role]) for role in OWNERS}
        values = batch_topk(shared(tokens, valid), valid, selection).values
        loss = sum(full_activation_fvu(values, decoders[role], targets[role], valid)[0] for role in OWNERS)
        gradients = torch.autograd.grad(loss, tuple(packed.values()))
    measurements = {}
    for role, gradient in zip(OWNERS, gradients, strict=True):
        residual = pool[role]
        center = centers[role]
        original = packer_gradient_norm(gradient, residual)
        centered = packer_gradient_norm(gradient, residual - center)
        constant = gradient.reshape(valid.numel(), -1).sum(dim=0).double().norm() * center.double().norm()
        measurements[role] = {
            "original_weight_gradient_norm": float(original),
            "centered_weight_gradient_norm": float(centered),
            "constant_term_gradient_norm": float(constant),
        }
    return measurements


def gate_metrics(code: Tensor) -> dict:
    counts = (code > 0).sum((0, 1)).double()
    counts = counts[counts > 0].sort(descending=True).values
    if counts.numel() == 0:
        raise ValueError("No positive firings on a frozen replay")
    probs = counts / counts.sum()
    return {
        "effective_dictionary_size": float((-torch.special.xlogy(probs, probs).sum()).exp()),
        "top_one_percent_share": float(probs[: max(1, code.shape[-1] // 100)].sum()),
        "positive_selections_per_anchor": float(counts.sum() / (code.shape[0] * code.shape[1])),
    }


def screen_candidates(rows):
    """Small-pool triage before an independently designed full-pool evaluation."""
    by_pool = {(row["bank"], row["pool"], row["arm"]): row for row in rows}
    summary = {}
    for site in BOUNDARIES:
        evidence = []
        for bank, pool, arm in by_pool:
            if arm != "clean":
                continue
            reference = by_pool[bank, pool, arm]
            treated = by_pool[bank, pool, site]
            control = by_pool[bank, pool, site + "_norm_control"]
            size = "effective_dictionary_size"
            # Conservative screening at the original capture targets for both owners.
            degradation = max(
                treated["activation_mean_fvu"][role] - reference["activation_mean_fvu"][role]
                for role in OWNERS
            )
            evidence.append({
                "bank": bank,
                "pool": pool,
                "size_gain_over_clean": treated[size] - reference[size],
                "size_gain_over_norm_control": treated[size] - control[size],
                "max_mean_fvu_degradation": degradation,
            })
        summary[site] = {
            "screen_pass": len(evidence) == 4 and all(
                row["size_gain_over_clean"] > 0 and row["size_gain_over_norm_control"] > 0
                and row["max_mean_fvu_degradation"] <= MAX_DISCOVERY_FVU_INCREASE
                for row in evidence
            ),
            "evidence": evidence,
        }
    return summary


@torch.no_grad()
def run(assets: Path, checkpoint: Path, probe: Path, device: torch.device) -> dict:
    raw = json.loads((assets / "base/config.json").read_bytes())
    spec = ExperimentE(CONFIG, raw)
    manifest_path = checkpoint / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    marker = json.loads((checkpoint / "COMPLETE").read_bytes())
    manifest_sha = sha256(manifest_path)
    if (
        marker["manifest_sha256"] != manifest_sha
        or manifest["config_fingerprint"] != spec.config.fingerprint()
        or manifest["experiment_metadata"]["delta_aspd"]["arm"] != "DA0"
    ):
        raise ValueError("Diagnostic requires the matching verified Gemma 4 DA0 checkpoint")
    for name, digest in manifest["rank_dcp_metadata_sha256"].items():
        if sha256(checkpoint / name / "dcp/.metadata") != digest:
            raise ValueError("Checkpoint metadata changed")
    population_path = probe / "population.json"
    groups = json.loads(population_path.read_bytes())["pools"]
    if len(groups) != 2 or set(groups[0]["documents"]) & set(groups[1]["documents"]):
        raise ValueError("The two calibration sample groups must be document-disjoint")
    samples = [len(group["anchor_ids"]) for group in groups]
    if len(set(samples)) != 1 or any(len(set(group["anchor_ids"])) != samples[0] for group in groups):
        raise ValueError("Cached pools must have equal sizes and unique aligned anchors")
    readers = {
        role: FileSystemReader(checkpoint / f"rank-{rank:05d}/dcp")
        for rank, role in enumerate(OWNERS)
    }
    capture_paths = {(role, i): probe / f"{role}-{i}.pt" for role in OWNERS for i in range(2)}
    captured = {
        key: torch.load(path, weights_only=True, map_location=device) for key, path in capture_paths.items()
    }
    valid = torch.ones((1, samples[0]), dtype=torch.bool, device=device)
    arch = spec.config.architecture
    selection = SparsitySpec(
        n_features=arch.dictionary_size, selection_score="S1", diffing="D0",
        top_k=arch.batch_topk_k, pool_tokens=samples[0],
    )
    rows, compensated = [], []
    for bank in BANKS:
        locals_ = {
            role: restore(LocalSiteEncoder(
                spec.registry[role].hidden_size, spec.config,
                layer_count=len(spec.registry[role].layers), device="meta", dtype=torch.float32,
            ), readers[role], f"model.local_encoders.{bank}.", device)
            for role in OWNERS
        }
        shared = restore(SharedSiteEncoder(
            spec.config, model_order=OWNERS, device="meta", dtype=torch.float32,
        ), readers[OWNERS[0]], f"model.shared_encoders.{bank}.", device)
        pools = [{role: torch.cat(captured[role, i][bank], dim=-1) for role in OWNERS} for i in range(2)]
        clean = [readout_trace(locals_, shared, pool, {}) for pool in pools]
        for i, pool in enumerate(pools):
            calibration = clean[1 - i][1]
            logits, parity, centers = replay_compensated_packing(
                locals_, shared, pool, clean[i][0], calibration, selection, valid,
            )
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                bf16_clean, _ = readout_trace(locals_, shared, pool, {})
                _, bf16_parity, _ = replay_compensated_packing(
                    locals_, shared, pool, bf16_clean, calibration, selection, valid,
                )
            first_targets, first_decoders = {}, {}
            runs = {"clean": clean[i][0], "compensated_packer": logits}
            for site in BOUNDARIES:
                for control in (False, True):
                    offsets = {
                        key: cross_fitted_offset(value, control=control, seed=9100 + j)
                        for j, (key, value) in enumerate(calibration.items())
                        if key[0] == site
                    }
                    arm = site + "_norm_control" if control else site
                    runs[arm] = readout_trace(locals_, shared, pool, offsets)[0]
            codes = {
                arm: batch_topk(
                    F.relu(F.layer_norm(logits, (logits.shape[-1],), eps=shared.readout.logit_normalization_epsilon)),
                    valid, selection,
                ).values for arm, logits in runs.items()
            }
            fvu = {arm: {role: [] for role in OWNERS} for arm in codes}
            for role in OWNERS:
                for window, activation in enumerate(captured[role, i][bank]):
                    decoder = restore(ActivationDecoder(
                        arch.dictionary_size, spec.registry[role].hidden_size, device="meta",
                    ), readers[role], f"model.activation_banks.{bank}.decoders.{role}.{window}.", device)
                    target = prepare_activation_target(
                        activation, valid, mode=spec.config.objective.activation_target_normalization,
                        epsilon=spec.config.objective.activation_target_epsilon,
                    ).target
                    if window == 0:
                        first_targets[role], first_decoders[role] = target, decoder
                    for arm, values in codes.items():
                        value, _ = full_activation_fvu(values, decoder, target, valid)
                        fvu[arm][role].append(float(value))
            compensated.append({
                "bank": bank, "pool": i, **parity,
                "bf16_autocast": bf16_parity,
                "mean_fvu_change": {
                    role: (
                        sum(fvu["compensated_packer"][role]) - sum(fvu["clean"][role])
                    ) / len(fvu["clean"][role])
                    for role in OWNERS
                },
                "first_layer_activation_gradient": first_layer_gradient_probe(
                    locals_, shared, pool, centers, first_targets, first_decoders, valid, selection,
                ),
            })
            for arm, values in codes.items():
                rows.append({
                    "arm": arm, "bank": bank, "pool": i, **gate_metrics(values),
                    "activation_mean_fvu": {
                        role: sum(values) / len(values) for role, values in fvu[arm].items()
                    },
                    "activation_fvu_by_window": fvu[arm],
                })
    return {
        "scope": "discovery_only_cross_fitted_cached_anchor_counterfactual",
        "checkpoint_manifest_sha256": manifest_sha,
        "optimizer_steps": manifest["step"],
        "optimizer_updates_in_probe": 0,
        "device": str(device),
        "cuda_device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "config_sha256": sha256(CONFIG),
        "population_sha256": sha256(population_path),
        "captures_sha256": {path.name: sha256(path) for path in capture_paths.values()},
        "sample_sizes": samples,
        "max_discovery_fvu_increase": MAX_DISCOVERY_FVU_INCREASE,
        "rows": rows,
        "compensated_packer_probe": compensated,
        "candidate_screen": screen_candidates(rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("assets", "checkpoint", "probe", "output"):
        parser.add_argument(f"--{option}", required=True, type=Path)
    parser.add_argument("--device", default="cpu", type=torch.device)
    args = parser.parse_args()
    if args.device.type not in {"cpu", "cuda"}:
        parser.error("Use CPU or a CUDA device")
    if args.device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    write_json_immutable(args.output, run(args.assets, args.checkpoint, args.probe, args.device))


if __name__ == "__main__":
    main()
