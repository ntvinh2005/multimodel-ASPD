"""Measure paired native RMSNorm boundaries and prepare a C.2 launch."""

from __future__ import annotations

import argparse
import json
import os
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.nn import functional as F

from aspd.multimodel.cli.train_aspd_v3_2b import (
    _common_state_sha256,
    _real_source_correctness_smoke,
)
from aspd.multimodel.v3.data import write_json_immutable
from aspd.multimodel.v3.experiment_c import sha256
from aspd.multimodel.v3.experiment_c1 import (
    CERTIFIED_RECEIPTS,
    match_pool_digest,
    tokenizer_identities,
)
from aspd.multimodel.v3.experiment_c2 import ORDER, CaptureBoundarySources
from aspd.multimodel.v3.model_owned import ModelOwnedMain2B
from aspd.multimodel.v3.models import load_frozen_v3_model
from aspd.multimodel.v3.registry import resolve_submodule
from aspd.multimodel.v3.source_representation import diversity, quantiles
from aspd.multimodel.v3.training_capture import capture_family_pool, gather_anchor_axis

PROBE_ANCHORS = 512


def verify_native_boundaries(model, before_layout, after_layout, inputs, *, pad_id, device):
    """Observe both tensors in the same forward and check the alternate hook implementation."""
    doc = torch.tensor(inputs.anchor_document_indices, device=device)
    tok = torch.tensor(inputs.anchor_token_indices, device=device)
    norm_inputs, norm_outputs = {}, {}

    def observe_norm(site, layer):
        def hook(_module, args, output):
            norm_inputs[site, layer] = gather_anchor_axis(args[0], doc, tok)
            norm_outputs[site, layer] = gather_anchor_axis(output, doc, tok)

        return hook

    sites = ["residual_pre"]
    if before_layout.residual_mid_suffix != after_layout.residual_mid_suffix:
        sites.append("residual_mid")
    with ExitStack() as stack:
        for site in sites:
            for layer in before_layout.layers:
                _, module = resolve_submodule(model, before_layout.grounding_paths(site, layer))
                stack.callback(module.register_forward_hook(observe_norm(site, layer)).remove)
        after = capture_family_pool(
            model,
            after_layout,
            inputs,
            pad_token_id=pad_id,
            device=device,
            early_exit=True,
        )
    before = capture_family_pool(
        model,
        before_layout,
        inputs,
        pad_token_id=pad_id,
        device=device,
        early_exit=True,
    )
    for site in sites:
        for index, layer in enumerate(before_layout.layers):
            torch.testing.assert_close(
                getattr(before, site)[index], norm_inputs[site, layer], atol=0, rtol=0
            )
            torch.testing.assert_close(
                getattr(after, site)[index], norm_outputs[site, layer], atol=0, rtol=0
            )
    if "residual_mid" not in sites:
        for left, right in zip(before.residual_mid, after.residual_mid, strict=True):
            torch.testing.assert_close(left, right, atol=0, rtol=0)
    for field in ("matrix_inputs", "matrix_outputs"):
        left, right = getattr(before, field), getattr(after, field)
        assert set(left) == set(right)
        for key in left:
            torch.testing.assert_close(left[key], right[key], atol=0, rtol=0)
    return before, after


def paired_geometry(before, after, documents, layers, epsilon):
    results = []
    for layer, h, rms in zip(layers, before.residual_pre, after.residual_pre, strict=True):
        left, right = h[0].float(), rms[0].float()
        norm_left, norm_right = F.normalize(left, eps=epsilon), F.normalize(right, eps=epsilon)
        rms_ratio = right.square().mean(0).sqrt() / left.square().mean(0).sqrt().clamp_min(1e-12)
        results.append(
            {
                "layer": layer,
                "pre_rmsnorm": diversity(left, documents, reference=True),
                "post_rmsnorm": diversity(right, documents, reference=True),
                "l2_target_pre_rmsnorm": diversity(norm_left, documents, reference=True),
                "l2_target_post_rmsnorm": diversity(norm_right, documents, reference=True),
                "paired_target_cosine_quantiles": quantiles((norm_left * norm_right).sum(-1)),
                "channel_rms_ratio_quantiles": quantiles(rms_ratio),
                "channel_rms_ratio_largest_indices": rms_ratio.topk(8).indices.tolist(),
            }
        )
    return results


def probe(spec, alignment, git_sha, device):
    if sha256(alignment) != CERTIFIED_RECEIPTS[1]:
        raise PermissionError("C.2 must use the exact C1-A pool certificate")
    certificate = json.loads(alignment.read_bytes())
    ts = spec.tokenizers()
    if tokenizer_identities(spec, ts) != certificate["tokenizers"]:
        raise ValueError("tokenizer startup does not reproduce C1-A")
    with TemporaryDirectory(prefix="aspd-c2-native-capture-") as tmp:
        stream = spec.common_stream(Path(tmp), ts)
        try:
            pool = stream.next_pool()
        finally:
            stream.close()
    pool_digest = match_pool_digest(pool)
    if pool_digest != certificate["pool_digests"][0]:
        raise ValueError("native geometry cohort does not match the certified first pool")
    positions = torch.linspace(0, pool.anchor_count - 1, PROBE_ANCHORS).round().long().tolist()
    results = {}
    config = spec.config_for("C1-A")
    registry = {key: spec.layout_by_model[key] for key in ORDER}
    for rank, key in enumerate(ORDER):
        layout = spec.layout_by_model[key]
        spec.verify_weights(key)
        torch.manual_seed(config.optimization.seed)
        torch.cuda.manual_seed_all(config.optimization.seed)
        loaded = load_frozen_v3_model(layout, device, local_files_only=True)
        _real_source_correctness_smoke(key, ts[key], loaded, registry, device)
        owner = ModelOwnedMain2B(
            config,
            registry,
            key,
            native_biases={target.key: None for target in layout.targets()},
            device=device,
            dtype=torch.float32,
            sparse_backend="indexed",
            dense_auxk=True,
            shared_seed=config.optimization.seed,
        )
        expected = spec.reference_manifest["initial_common_state_by_rank"][rank]
        full_sha = _common_state_sha256(owner)
        shared_sha = _common_state_sha256(owner.shared_encoders)
        if (
            expected != {"rank": rank, "model": key, "sha256": full_sha}
            or spec.reference_review["experiment_c1"]["shared_encoder_initial_sha256"] != shared_sha
        ):
            raise ValueError(f"C.2 {key} does not reproduce the C1-A initialization")
        del owner
        original = pool.models[key]
        example = replace(
            original,
            anchor_document_indices=tuple(original.anchor_document_indices[i] for i in positions),
            anchor_token_indices=tuple(original.anchor_token_indices[i] for i in positions),
        )
        pad = ts[key].pad_token_id
        if pad is None:
            pad = ts[key].eos_token_id
        before, after = verify_native_boundaries(
            loaded.forward_model,
            layout,
            spec.reference_layouts[key],
            example,
            pad_id=int(pad),
            device=device,
        )
        documents = torch.tensor(example.anchor_document_indices, device=device)
        results[key] = {
            "boundary_parity": "PASS",
            "source_revision": layout.revision,
            "initial_state_sha256": full_sha,
            "initial_shared_encoder_sha256": shared_sha,
            "mid_identical": not spec.restore_mid,
            "mid_capture": layout.residual_mid_suffix,
            "mid_boundary_parity": "PASS" if spec.restore_mid else "NOT_INTERVENED",
            "native_matrices_identical": len(before.matrix_inputs),
            "geometry_by_layer": paired_geometry(
                before,
                after,
                documents,
                layout.layers,
                spec.base.objective.activation_target_epsilon,
            ),
        }
        del loaded, before, after
    return {
        "status": "PASS",
        "git_sha": git_sha,
        "capture_fingerprint": spec.capture_fingerprint,
        "alignment_sha256": sha256(alignment),
        "first_pool_digest": pool_digest,
        "anchor_ordinals": positions,
        "device": str(device),
        "models": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    sub = parser.add_subparsers(dest="action", required=True)
    preflight = sub.add_parser("preflight")
    preflight.add_argument("--alignment", required=True, type=Path)
    preflight.add_argument("--git-sha", required=True)
    preflight.add_argument("--device", default="cuda:0")
    preflight.add_argument("--output", required=True, type=Path)
    storage = sub.add_parser("storage")
    storage.add_argument("--ceiling", type=int)
    args = parser.parse_args()
    spec = CaptureBoundarySources(args.config)
    if args.action == "storage":
        print(json.dumps(spec.storage_plan(ceiling=args.ceiling), indent=2))
    else:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.use_deterministic_algorithms(True)
        device = torch.device(args.device)
        if device.type != "cuda" or "B200" not in torch.cuda.get_device_name(device):
            raise ValueError("C.2 native preflight requires B200")
        readout = probe(spec, args.alignment, args.git_sha, device)
        write_json_immutable(args.output, readout)
        print(
            f"PASS {len(readout['anchor_ordinals'])} paired anchors for {', '.join(readout['models'])}"
        )


if __name__ == "__main__":
    main()
