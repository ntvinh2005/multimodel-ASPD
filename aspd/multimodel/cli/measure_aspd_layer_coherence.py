"""Measure Experiment A on read-only, exact aligned ASPD evaluation pools."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
from time import monotonic

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from aspd.multimodel.cli.evaluate_aspd_v3_negation import backend_options
from aspd.multimodel.cli.prepare_aspd_v3_negation import read_contract
from aspd.multimodel.discovery.layer_coherence import (
    BANKS,
    MODELS,
    readout,
    replace_layer,
    score_summary,
)
from aspd.multimodel.discovery.layer_coherence_anchor import (
    STAGE_NAMES as ANCHOR_STAGE_NAMES,
)
from aspd.multimodel.discovery.layer_coherence_anchor import (
    clean_active_changes,
    stage_precision,
)
from aspd.multimodel.discovery.open_ended_cache import open_manifest, seal, sha, write_json
from aspd.multimodel.posthoc.v31_backend import V31CheckpointBackend, _pad_id
from aspd.multimodel.v3.activation_targets import prepare_activation_target
from aspd.multimodel.v3.hooks import logical_weight_bias
from aspd.multimodel.v3.layer_masking import require_layer_masking_evaluation_protocol
from aspd.multimodel.v3.objective import full_activation_fvu, masked_fvu
from aspd.multimodel.v3.production_stream import AlignedAnchorPool
from aspd.multimodel.v3.sparse_support import prepare_sparse_support
from aspd.multimodel.v3.training_capture import capture_family_pool


def cached_pool(root, manifest, index):
    path = root / f"natural-pool-{index:04d}.json.gz"
    if manifest["artifacts"].get(path.name) != sha(path):
        raise ValueError(f"unaligned or unsealed pool {index}")
    with gzip.open(path, "rt") as stream:
        pool = AlignedAnchorPool.from_payload(json.load(stream))
    pool.validate(expected_anchors=2048, sequence_length=512, model_order=MODELS)
    return pool


def open_pool_source(root, checkpoint, *, pinned_source=None):
    manifest, checksum = open_manifest(root, files=[])
    if (
        (checksum != pinned_source if pinned_source else manifest["checkpointSha256"] != checkpoint)
        or manifest["streamProvenance"]["selected_split"] != "validation"
        or tuple(manifest["streamProvenance"]["model_order"]) != MODELS
    ):
        raise ValueError("natural pool provenance does not match Experiment A")
    return manifest, checksum


def capture(backend, pool):
    return {
        model: capture_family_pool(
            backend.sources[model],
            backend.registry[model],
            pool.models[model],
            pad_token_id=_pad_id(backend.tokenizers[model]),
            device=backend.device,
            early_exit=True,
        )
        for model in MODELS
    }


def residuals(family, site):
    return family.residual_pre if site == "pre" else family.residual_mid


def fit_means(backend, pools):
    sums = {}
    count = 0
    for pool in pools:
        clean = capture(backend, pool)
        for site in BANKS:
            for model in MODELS:
                rows = torch.stack(
                    [v[0].double().sum(dim=0) for v in residuals(clean[model], site)]
                )
                if (site, model) in sums:
                    sums[site, model] += rows
                else:
                    sums[site, model] = rows
        count += pool.anchor_count
    return {key: (value / count).float() for key, value in sums.items()}


def reconstruct(backend, families, targets, site, values, valid, docs):
    """Original full activation decoder and binary-support internal reconstruction."""
    values = values.float()
    continuous = prepare_sparse_support(values, valid, binary=False)
    binary = prepare_sparse_support(values, valid, binary=True)
    result, document_errors = {}, []
    for model in MODELS:
        owner = backend.owners[model]
        family = families[model]
        for offset, layer in enumerate(backend.registry[model].layers):
            clean = targets[model, offset]
            decoder = owner.activation_banks[site].decoders[model][offset]
            fvu, prediction = full_activation_fvu(
                values,
                decoder,
                clean,
                valid,
                support=continuous,
                sparse_backend="csr",
                reconstruction_scale=owner.activation_scale(site, offset),
            )
            key = f"{model}.L{layer:02d}.activation"
            result[key] = float(fvu)
            denom = (clean[0].float() - clean[0].float().mean(dim=0)).square().sum()
            document_errors.append(
                docs @ (prediction[0] - clean[0].float()).square().sum(-1) / denom
            )
        for key, target in owner.targets.items():
            if (target.grounding_kind == "residual_pre") != (site == "pre"):
                continue
            prediction = owner.matrix_bank.reconstruct(
                key,
                family.matrix_inputs[key],
                values,
                valid,
                code_semantics="binary_support",
                support=binary,
                compute_dtype=torch.float32,
                sparse_backend="csr",
            )
            # Model-only post-hoc owners may have no bias buffers. Restore the same frozen native bias.
            if key not in owner.matrix_bank._bias_names:
                _, bias, _ = logical_weight_bias(backend.sources[model], target)
                if bias is not None:
                    prediction = prediction + bias.float()
            clean = family.matrix_outputs[key]
            result[key] = float(masked_fvu(prediction, clean, valid))
            denom = (clean[0].float() - clean[0].float().mean(dim=0)).square().sum()
            document_errors.append(
                docs @ (prediction[0] - clean[0].float()).square().sum(-1) / denom
            )
    return result, torch.stack(document_errors, dim=1).cpu().numpy()


def clean_contribution(backend, families, site, clean, anchors):
    """Mean physical contribution magnitude using unchanged inputs and native output scales."""
    token, feature = clean.support[0].nonzero(as_tuple=True)
    totals = torch.zeros(clean.code.shape[-1], device=clean.code.device)
    matrices = 0
    for model in MODELS:
        family = families[model]
        for matrix, (u, v) in backend.factors(model).items():
            if matrix.site != site:
                continue
            key = matrix.key
            x = family.matrix_inputs[key][0]
            truth = family.matrix_outputs[key][0].float()
            sigma = (truth - truth.mean(dim=0)).square().sum().div(anchors).sqrt()
            if not bool(torch.isfinite(sigma) & (sigma > 0)):
                raise ValueError(f"unresolved physical contribution normalization in {key}")
            norms = u.float().norm(dim=1)
            for ti, fi in zip(token.split(4096), feature.split(4096), strict=True):
                size = (x[ti].float() * v[fi].float()).sum(-1).abs() * norms[fi] / sigma
                totals.index_add_(0, fi, size)
            matrices += 1
    if matrices != len(MODELS) * 8 * (3 if site == "pre" else 4):
        raise ValueError("unexpected number of matrices in contribution stratification")
    return (totals / matrices).cpu().numpy()


def snapshot(reads, indices, retained):
    sampled = (
        torch.stack([value[0, indices].float() for value in reads.stages()], dim=-1).cpu().numpy()
    )
    return [sampled[i, ids].tolist() for i, ids in enumerate(retained)]


def precision_audit(backend, owner, site, inputs, clean, valid, tokens, *, repeated=None, spec=None):
    """Compare BF16 autocast with frozen FP32 encoder weights on the same capture."""
    reference_tokens = {
        m: backend.owners[m].local_encoders[site](tuple(x.float() for x in inputs[m]))
        for m in MODELS
    }
    reference = readout(owner, site, reference_tokens, valid)
    active = clean.support
    clean_gap = (reference.normalized.float() - clean.normalized.float()).abs()
    if repeated is not None:
        coordinates = active.nonzero(as_tuple=True)
        kwargs = {
            "normalization_epsilon": owner.shared_encoders[site].readout.logit_normalization_epsilon,
            "relative_epsilon": spec["relative_epsilon"],
        }
        repeat_deltas = clean_active_changes(clean, repeated, coordinates, **kwargs)
        widened_active = reference.support[coordinates]
    results = []
    for model in MODELS:
        offset = 3
        local = backend.owners[model].local_encoders[site]
        with torch.autocast(device_type=backend.device.type, dtype=torch.bfloat16):
            native = readout(
                owner, site, {**tokens, model: local(replace_layer(inputs[model], offset))}, valid
            )
        widened = local(replace_layer(tuple(x.float() for x in inputs[model]), offset))
        wide = readout(owner, site, {**reference_tokens, model: widened}, valid)
        native_delta = (native.normalized.float() - clean.normalized.float())[active]
        wide_delta = (wide.normalized.float() - reference.normalized.float())[active]
        gap = (native_delta - wide_delta).abs()
        usable = native_delta.abs() > 10 * gap.clamp_min(1e-7)
        results.append(
            {
                "model": model,
                "layer": int(backend.registry[model].layers[offset]),
                "anchors": int(active.sum()),
                "clean_normalized_abs_gap_p99": float(torch.quantile(clean_gap[active], 0.99)),
                "mask_effect_abs_gap_p99": float(torch.quantile(gap, 0.99)),
                "sign_agreement_all": float(
                    (native_delta.sign() == wide_delta.sign()).float().mean()
                ),
                "fraction_effect_gt_10x_precision_gap": float(usable.float().mean()),
            }
        )
        if repeated is not None:
            results[-1]["stage_diagnostics"] = stage_precision(
                clean_active_changes(clean, native, coordinates, **kwargs),
                clean_active_changes(reference, wide, coordinates, **kwargs),
                repeat_deltas,
                widened_active,
            )
    return results


def measure_pool(backend, pool, spec, means, mode, pool_number, destination):
    start = monotonic()
    families = capture(backend, pool)
    n = pool.anchor_count
    valid = torch.ones(1, n, dtype=torch.bool, device=backend.device)
    mapping = pool.models[MODELS[0]].anchor_document_indices
    if any(pool.models[m].anchor_document_indices != mapping for m in MODELS):
        raise ValueError("model document maps differ at the aligned anchors")
    docs = F.one_hot(torch.tensor(mapping, device=backend.device), len(pool.document_ids)).T.float()
    indices = sorted(
        range(n),
        key=lambda i: hashlib.sha256(f"{spec['seed']}:{pool.anchor_ids[i]}".encode()).digest(),
    )[: spec["inspection_anchors_per_pool"]]
    contexts = []
    for i in indices:
        obs = pool.source_observations[mapping[i]]
        # Source observations carry the original canonical prefix boundaries.
        within_doc = i - mapping.index(mapping[i])
        boundary = obs["anchor_character_boundaries"][within_doc]
        text = obs["canonical_text"]
        prefix_sha = hashlib.sha256(text[:boundary].encode()).hexdigest()
        expected = hashlib.sha256(
            f"{obs['source_group']}\0{obs['document_id']}\0{boundary}\0{prefix_sha}".encode()
        ).hexdigest()
        if expected != pool.anchor_ids[i] or obs["document_id"] != pool.document_ids[mapping[i]]:
            raise ValueError("context source and measured anchor do not align")
        contexts.append(
            {
                "anchor": pool.anchor_ids[i],
                "document": pool.document_ids[mapping[i]],
                "text": text,
                "boundary": boundary,
                "pool": pool_number,
                "source": obs["source_group"],
                "positions": {m: pool.models[m].anchor_token_indices[i] for m in MODELS},
            }
        )
    owner = backend.owners[MODELS[0]]
    original = backend._gate_codes(pool) if mode == "canary" else None
    meta = {
        "documents": list(pool.document_ids),
        "anchors": list(pool.anchor_ids),
        "banks": {},
        "contexts": contexts,
        "mode": mode,
        "document_anchor_counts": docs.sum(dim=1).cpu().int().tolist(),
    }

    for site in BANKS:
        inputs = {model: residuals(families[model], site) for model in MODELS}
        signatures = {
            m: [x._version if not x.is_inference() else None for x in xs]
            for m, xs in inputs.items()
        }
        stats = {key: value.clone() for key, value in owner.gates[site].named_buffers()}
        with torch.autocast(device_type=backend.device.type, dtype=torch.bfloat16):
            tokens = {key: backend.owners[key].local_encoders[site](inputs[key]) for key in MODELS}
            clean = readout(owner, site, tokens, valid)
            repeated = readout(
                owner,
                site,
                {
                    key: backend.owners[key].local_encoders[site](
                        tuple(x.clone() for x in inputs[key])
                    )
                    for key in MODELS
                },
                valid,
            )
        if original is not None and not torch.equal(clean.code[0].cpu(), original[1][site]):
            raise ValueError(f"{site} all-ones mask disagrees with archived encoder entry point")
        if not torch.equal(clean.support, repeated.support):
            raise ValueError("same-geometry clean support is not repeatable")
        numeric_floor = torch.stack(
            [
                (a.float() - b.float()).abs().amax(dim=(0, 1))
                for a, b in zip(clean.stages(), repeated.stages(), strict=True)
            ]
        )
        if not bool(torch.isfinite(numeric_floor).all()):
            raise ValueError("clean score readouts are nonfinite")
        if int(clean.support.sum()) != n * 32:
            raise ValueError("clean BatchTopK budget differs")
        retained = [clean.support[0, i].nonzero().flatten().cpu().numpy() for i in indices]
        active_by_doc = (docs @ clean.support[0].float()).cpu().numpy().astype(np.uint16)
        targets = {
            (m, index): prepare_activation_target(
                value,
                valid,
                mode=backend.owners[m].activation_target_normalization,
                epsilon=backend.owners[m].activation_target_epsilon,
            ).target
            for m in MODELS
            for index, value in enumerate(inputs[m])
        }
        baseline, baseline_docs = reconstruct(
            backend, families, targets, site, clean.code, valid, docs
        )
        contribution = clean_contribution(backend, families, site, clean, n)
        bank = {
            "baseline_fvu": baseline,
            "arms": [],
            "examples": [
                {
                    "gates": gates.tolist(),
                    "clean": row,
                    "zero": [],
                    "single_anchor": [],
                }
                for gates, row in zip(retained, snapshot(clean, indices, retained), strict=True)
            ],
        }
        retain_anchor_readouts = spec.get("retain_clean_active_anchor_readouts", False)
        if mode == "canary":
            bank["encoder_precision"] = precision_audit(
                backend, owner, site, inputs, clean, valid, tokens,
                repeated=repeated if retain_anchor_readouts else None, spec=spec,
            )
        output = {
            "active_by_doc": active_by_doc,
            "numeric_floor": numeric_floor.cpu().numpy(),
            "contribution_sum": contribution,
            "baseline_fvu_by_doc": baseline_docs,
        }
        if retain_anchor_readouts:
            coordinates = clean.support.nonzero(as_tuple=True)
            output["clean_active_coordinates"] = torch.stack(coordinates).cpu().numpy()
            output["clean_active_document_indices"] = np.asarray(mapping)[output["clean_active_coordinates"][1]]
            bank["clean_active_delta_stages"] = list(ANCHOR_STAGE_NAMES)
        zero = []
        for model in MODELS:
            for offset, layer in enumerate(backend.registry[model].layers):
                label = {"model": model, "layer": int(layer)}
                for replacement in ("zero", "mean", "single_anchor"):
                    if replacement == "mean" and (
                        pool_number >= spec["mean_diagnostic_pools"]
                        or offset not in spec["mean_replacement_offsets"]
                    ):
                        continue
                    if (
                        replacement == "single_anchor"
                        and pool_number >= spec["single_anchor_diagnostic_pools"]
                    ):
                        continue
                    with torch.autocast(device_type=backend.device.type, dtype=torch.bfloat16):
                        encode = backend.owners[model].local_encoders[site]
                        mean = means[site, model][offset] if replacement == "mean" else None
                        if replacement == "single_anchor":
                            anchor = indices[0]
                            edited_input = replace_layer(inputs[model], offset, anchor=anchor)
                            local = {**tokens, model: encode(edited_input)}
                            edited = readout(owner, site, local, valid, clean=clean, anchor=anchor)
                        else:
                            edited_input = replace_layer(inputs[model], offset, mean=mean)
                            assert all(
                                a is b
                                for index, (a, b) in enumerate(
                                    zip(inputs[model], edited_input, strict=True)
                                )
                                if index != offset
                            )
                            local = {**tokens, model: encode(edited_input)}
                            edited = readout(owner, site, local, valid)
                    if int(edited.support.sum()) != n * 32 or not all(
                        bool(torch.isfinite(x).all()) for x in edited.stages()
                    ):
                        raise ValueError(
                            "masked encoder changed budget or returned nonfinite scores"
                        )
                    summary, arrays = score_summary(
                        clean,
                        edited,
                        docs,
                        spec["relative_epsilon"],
                        owner.shared_encoders[site].readout.logit_normalization_epsilon,
                    )
                    summary.update(label, protocol=replacement)
                    arm = len(bank["arms"])
                    bank["arms"].append(summary)
                    if replacement != "single_anchor":
                        fvu, document_fvu = reconstruct(
                            backend, families, targets, site, edited.code, valid, docs
                        )
                        summary["fvu"] = fvu
                        output[f"fvu_document_delta_{arm}"] = document_fvu - baseline_docs
                    if replacement == "zero":
                        zero.append(arrays.pop("normalized_document_sums"))
                        if retain_anchor_readouts:
                            output[f"clean_active_deltas_{arm}"] = clean_active_changes(
                                clean, edited, coordinates,
                                normalization_epsilon=owner.shared_encoders[site].readout.logit_normalization_epsilon,
                                relative_epsilon=spec["relative_epsilon"],
                            ).cpu().numpy()
                    elif replacement == "single_anchor":
                        # Full-pool re-ranking may change companion support. Their encoder scores are fixed.
                        summary["anchor_row"] = indices[0]
                        summary["anchor_jaccard"] = float(
                            (clean.support[0, indices[0]] & edited.support[0, indices[0]]).sum()
                            / (clean.support[0, indices[0]] | edited.support[0, indices[0]])
                            .sum()
                            .clamp_min(1)
                        )
                    for name, array in arrays.items():
                        if name != "normalized_document_sums":
                            output[f"{name}_{arm}"] = array
                    if replacement in ("zero", "single_anchor"):
                        examples = snapshot(edited, indices, retained)
                        for i, sample in enumerate(examples):
                            if replacement == "zero" or i == 0:
                                bank["examples"][i][replacement].append(
                                    {**label, "readouts": sample}
                                )
        if any(
            not torch.equal(value, stats[key]) for key, value in owner.gates[site].named_buffers()
        ):
            raise ValueError(f"{site} gate statistics mutated during the assay")
        if signatures != {
            m: [x._version if not x.is_inference() else None for x in xs]
            for m, xs in inputs.items()
        }:
            raise ValueError("original reconstruction targets mutated")
        output["normalized_document_sums"] = np.stack(zero, axis=1)
        np.savez_compressed(destination / f"pool-{pool_number:03d}-{site}.npz", **output)
        meta["banks"][site] = bank
    if mode == "canary":
        # Independently rerun one masked condition with unchanged geometry per bank.
        for site in BANKS:
            model = MODELS[0]
            with torch.autocast(device_type=backend.device.type, dtype=torch.bfloat16):
                local = {
                    m: backend.owners[m].local_encoders[site](
                        replace_layer(residuals(families[m], site), 0)
                        if m == model
                        else residuals(families[m], site)
                    )
                    for m in MODELS
                }
                one = readout(owner, site, local, valid)
                two = readout(owner, site, local, valid)
            if not all(torch.equal(x, y) for x, y in zip(one.stages(), two.stages(), strict=True)):
                raise ValueError("same-geometry masked replay is not repeatable")
    meta["wall_seconds"] = monotonic() - start
    write_json(destination / f"pool-{pool_number:03d}.json", meta)


def read_pools(root, spec, checkpoint, lane, first, *, pinned_source=None):
    manifest, cache_sha = open_pool_source(root, checkpoint, pinned_source=pinned_source)
    allowed = set(range(manifest["firstPool"], manifest["firstPool"] + manifest["discoveryPools"]))
    primary = (
        spec["canary_pool_indices"]
        if lane == "canary"
        else list(range(first, first + spec["pools"]["pilot"]))
    )
    if not set(primary) <= allowed:
        raise ValueError(
            "full requested cohort unavailable from discovery pools; supply a compatible additional archive"
        )
    chosen = [cached_pool(root, manifest, i) for i in primary]
    return chosen, cache_sha, primary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--background", required=True, type=Path)
    parser.add_argument("--calibration-background", type=Path)
    parser.add_argument("--lane", required=True, choices=("canary", "pilot"))
    parser.add_argument("--pilot-first", type=int, default=0)
    parser.add_argument("--canary", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--experiment-b-protocol", type=Path)
    args = parser.parse_args()
    spec, ref = read_contract(args.config)
    checkpoint = ref["checkpoint_manifest_sha256"]
    checkpoint_metadata = json.loads((Path(ref["checkpoint"]) / "manifest.json").read_text())
    experiment_b = checkpoint_metadata.get("experiment_metadata", {}).get("stochastic_layer_masking")
    pinned_background = pinned_calibration = None
    protocol_sha = None
    if experiment_b:
        if args.experiment_b_protocol is None:
            raise ValueError("Experiment B requires a registered coherence protocol")
        protocol = yaml.safe_load(args.experiment_b_protocol.read_text())
        protocol_sha = sha(args.experiment_b_protocol)
        if args.lane == "pilot":
            require_layer_masking_evaluation_protocol(protocol)
        if not spec.get("retain_clean_active_anchor_readouts"):
            raise ValueError("Experiment B must retain every clean-active anchor readout")
        pinned_background = protocol.get(
            "heldout_pool_manifest_sha256" if args.lane == "pilot" else "canary_pool_manifest_sha256"
        )
        pinned_calibration = protocol.get("calibration_pool_manifest_sha256")
        if not pinned_background or not pinned_calibration:
            raise ValueError("Experiment B must pin the shared background and calibration pools")
    elif args.experiment_b_protocol:
        raise ValueError("the Experiment B protocol requires an Experiment B checkpoint")
    calibration_root = args.calibration_background or args.background
    manifest, calibration_sha = open_pool_source(
        calibration_root, checkpoint, pinned_source=pinned_calibration
    )
    allowed = range(manifest["firstPool"], manifest["firstPool"] + manifest["discoveryPools"])
    if any(i not in allowed for i in spec["calibration_pool_indices"]):
        raise ValueError("calibration source is not designated discovery")
    calibration = [
        cached_pool(calibration_root, manifest, i) for i in spec["calibration_pool_indices"]
    ]
    pools, pool_sha, indices = read_pools(
        args.background, spec, checkpoint, args.lane, args.pilot_first, pinned_source=pinned_background
    )
    measured_docs = sorted({doc for pool in pools for doc in pool.document_ids})
    calibration_docs = {doc for pool in calibration for doc in pool.document_ids}
    if set(measured_docs) & calibration_docs:
        raise ValueError("calibration and measurement share a document")
    canary_sha = None
    if args.lane == "pilot":
        if args.canary is None:
            raise ValueError("pilot requires a sealed passing canary")
        canary, canary_sha = open_manifest(args.canary)
        if (
            canary["lane"] != "canary"
            or not canary["qualified"]
            or canary["config_sha256"] != sha(args.config)
            or canary["calibration_sha256"] != calibration_sha
            or canary.get("evaluation_protocol_sha256") != protocol_sha
            or set(canary["documents"]) & set(measured_docs)
        ):
            raise ValueError("pilot cohort overlaps canary or its assay does not match")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    backend = V31CheckpointBackend(backend_options(ref), work_dir=args.output / "backend")
    arch = backend.config.architecture
    if (
        backend.model_keys != MODELS
        or backend.n_features != 8192
        or backend.pool_anchors != 2048
        or arch.batch_topk_k != 32
    ):
        raise ValueError("frozen encoder dimensions mismatch")
    with torch.no_grad():
        means = fit_means(backend, calibration)
        np.savez_compressed(
            args.output / "calibration.npz",
            **{
                f"{site}-{model}": means[site, model].cpu().numpy()
                for site in BANKS
                for model in MODELS
            },
        )
        for offset, pool in enumerate(pools):
            measure_pool(backend, pool, spec, means, args.lane, offset, args.output)
            print(f"{args.lane} pool {offset + 1}/{len(pools)} committed", flush=True)
    provenance = backend.provenance()
    backend.close()
    files = [p.name for p in sorted(args.output.iterdir()) if p.suffix in (".json", ".npz")]
    qualified = False
    if args.lane == "canary":
        gates = spec["canary_precision"]
        quality = [
            row
            for index in range(len(pools))
            for site in BANKS
            for row in json.loads((args.output / f"pool-{index:03d}.json").read_text())["banks"][
                site
            ]["encoder_precision"]
        ]
        qualified = all(
            row["fraction_effect_gt_10x_precision_gap"] >= gates["minimum_resolved_fraction"]
            and row["sign_agreement_all"] >= gates["minimum_sign_agreement"]
            for row in quality
        )
    stage_qualification = None
    if experiment_b and args.lane == "canary":
        rules = protocol.get("precision_rules_by_stage") or {}
        stage_qualification = {}
        for name in ANCHOR_STAGE_NAMES:
            rule = rules.get(name)
            if not rule:
                stage_qualification[name] = False
                continue
            stage_qualification[name] = all(
                entry["stage_diagnostics"][name]["fraction_nonzero_effect_gt_10x_gap"] is not None
                and entry["stage_diagnostics"][name]["fraction_nonzero_effect_gt_10x_gap"]
                >= rule["minimum_resolved_fraction_among_nonzero"]
                and entry["stage_diagnostics"][name]["sign_agreement_nonzero"]
                >= rule["minimum_sign_agreement_among_nonzero"]
                and entry["stage_diagnostics"][name]["paired_nonzero_entries"]
                >= rule["minimum_paired_nonzero_entries"]
                for entry in quality
            )
        qualified = all(stage_qualification.values())
    seal(
        args.output,
        {
            "lane": args.lane,
            "qualified": qualified,
            **(
                {
                    "stochastic_layer_masking": experiment_b,
                    "evaluation_protocol_sha256": protocol_sha,
                    "stage_qualification": stage_qualification,
                }
                if experiment_b else {}
            ),
            "documents": measured_docs,
            "checkpoint_sha256": checkpoint,
            "config_sha256": sha(args.config),
            "source_pools_sha256": pool_sha,
            "pool_indices": indices,
            "calibration_sha256": calibration_sha,
            "calibration_pool_indices": spec["calibration_pool_indices"],
            "canary_sha256": canary_sha,
            "provenance": provenance,
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(),
        },
        files,
    )
    if args.lane == "canary":
        print(f"CANARY {'PASS' if qualified else 'NO_GO'}", flush=True)


if __name__ == "__main__":
    main()
