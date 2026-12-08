"""Compare the existing AuxK implementations without loading models or updating weights."""

import argparse
import json
import os
import statistics
import time
from pathlib import Path

import torch

from aspd.multimodel.v3.objective import auxk_dead_feature_loss
from aspd.multimodel.v3.reconstruction import ActivationDecoder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--anchors", type=int, default=2048)
    parser.add_argument("--features", type=int, default=8192)
    parser.add_argument("--width", type=int, default=2048)
    parser.add_argument("--dead", type=int, default=2715)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not 1 <= args.dead <= args.features or args.iterations < 1:
        parser.error("dead-feature count and iterations must be positive and feasible")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(20261208)
    device = torch.device(args.device)
    decoder = ActivationDecoder(args.features, args.width, device=device, dtype=torch.float32)
    scores = torch.randn((1, args.anchors, args.features), device=device)
    scores = scores.relu().requires_grad_()
    target = torch.randn((1, args.anchors, args.width), device=device)
    target = torch.nn.functional.normalize(target, dim=-1)
    reconstruction = 0.5 * torch.randn_like(target)
    valid = torch.ones((1, args.anchors), dtype=torch.bool, device=device)
    dead = torch.arange(args.features, device=device) < args.dead

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    samples, final = {}, {}
    for backend in ("indexed", "dense"):
        timings = []
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        for iteration in range(args.iterations + 1):
            sync()
            started = time.perf_counter()
            # Indexed decoding enumerates nonzero coefficients. Preserve the same
            # score-gradient boundary for zero-valued AuxK candidates in the GEMM.
            backend_scores = (
                scores
                if backend == "indexed"
                else torch.where(scores != 0, scores, scores.detach())
            )
            loss = auxk_dead_feature_loss(
                backend_scores,
                decoder,
                target,
                reconstruction,
                valid,
                dead,
                top_k_aux=2048,
                known_dead_feature_count=args.dead,
                sparse_backend=backend,
            )
            gradients = torch.autograd.grad(loss, (scores, decoder.weight))
            sync()
            if iteration:
                timings.append(time.perf_counter() - started)
            if iteration == args.iterations:
                final[backend] = (loss.detach().cpu(), *(g.detach().cpu() for g in gradients))
            del loss, gradients
        samples[backend] = {
            "median_forward_backward_seconds": statistics.median(timings),
            "all_measured_seconds": timings,
            "peak_allocated_bytes": (
                torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
            ),
        }
    parity = {}
    for key, left, right in zip(
        ("loss", "score_gradient", "decoder_gradient"),
        final["indexed"],
        final["dense"],
        strict=True,
    ):
        assert torch.isfinite(left).all() and torch.isfinite(right).all()
        parity[key] = {
            "max_absolute_difference": float((left - right).abs().max()),
            "relative_l2_difference": float((left - right).norm() / left.norm().clamp_min(1e-12)),
        }
    accepted = all(row["relative_l2_difference"] <= 1e-5 for row in parity.values())
    report = {
        "classification": "synthetic_auxk_forward_backward",
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "torch": torch.__version__,
        "anchors": args.anchors,
        "features": args.features,
        "decoder_width": args.width,
        "dead_features": args.dead,
        "dense_zero_score_gradient": "masked_to_preserve_indexed_support",
        "passes_relative_l2_1e-5": accepted,
        "parity": parity,
        "backends": samples,
    }
    encoded = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output is not None:
        with args.output.open("x") as stream:
            stream.write(encoded)
    print(encoded, end="")
    if not accepted:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
