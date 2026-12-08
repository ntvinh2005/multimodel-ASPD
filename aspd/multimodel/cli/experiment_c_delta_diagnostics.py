"""Frozen OLMo parameter diagnostics and common-tokenization sensitivity."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from aspd.multimodel.cli.experiment_c_inference import CONFIG, load_arm
from aspd.multimodel.cli.experiment_c_localization import batch, coordinates, score
from aspd.multimodel.cli.experiment_c_olmo_milsub import write
from aspd.multimodel.v3.experiment_c import ORDER, ExperimentC
from aspd.multimodel.v3.experiment_c_population import contrastive_population


@torch.inference_mode()
def weighted_weights(reference, milsub, payload):
    """Measure FP32 change from replacing one weight at reference activation inputs."""
    ids, mask, _ = payload
    weights = dict(milsub.named_parameters())
    result = {}
    hooks = []

    def inspect(module, args, output, *, key):
        base = module.weight.detach().float()
        delta = weights[key].detach().to(device=base.device, dtype=torch.float32) - base
        x = args[0][mask]
        if isinstance(module, torch.nn.Embedding):
            y = delta[x]
        elif isinstance(module, torch.nn.Linear):
            y = F.linear(x.float(), delta)
        elif base.ndim == 1 and hasattr(module, "variance_epsilon"):
            x = x.float()
            normalized = x * torch.rsqrt(
                x.square().mean(-1, keepdim=True) + module.variance_epsilon
            )
            y = normalized * delta
        else:
            raise TypeError(f"unsupported parameter boundary {key}")
        absolute = float(torch.linalg.vector_norm(y))
        native_norm = float(torch.linalg.vector_norm(output[mask].float()))
        result[key] = {
            "activation_weighted_frobenius": absolute,
            "activation_weighted_relative_l2": absolute / native_norm if native_norm else None,
            "observed_token_rows": x.shape[0],
        }

    for key, module in reference.named_modules():
        name = f"{key}.weight"
        if name in weights:

            def hook(m, args, out, *, name=name):
                inspect(m, args, out, key=name)

            hooks.append(module.register_forward_hook(hook))
    try:
        reference(input_ids=ids, attention_mask=mask, use_cache=False)
    finally:
        for hook in hooks:
            hook.remove()
    if set(result) != set(weights):
        raise ValueError(f"missing weighted parameter diagnostics: {set(weights) - set(result)}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshots", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spec = ExperimentC.load(CONFIG)
    models, tokenizers = {}, {}
    for index, key in enumerate(ORDER):
        models[key], tokenizers[key] = load_arm(spec, args.snapshots, key, f"cuda:{index}")
    # Hyphenated and Unicode continuations test differences beyond the ASCII primary pool.
    seed = contrastive_population("localization_discovery")[::10]
    examples = []
    for row, subject in zip(
        seed,
        (
            "twentieth-century",
            "pre-war",
            "steam-era",
            "café-side",
            "inter-war",
            "mid-century",
            "coöperative",
            "naval-history",
            "community-led",
            "English-language",
        ),
        strict=True,
    ):
        examples.append({**row, "prompt": f"In a {subject} collection. {row['prompt']}"})
    same, different = coordinates(examples, tokenizers)
    tokenization = {"matched": len(same), "different": len(different), "raw": same + different}
    for common in ORDER:
        accepted = [row for row in same + different if row["coordinates"][common] is not None]
        arm_scores = {}
        for key in ORDER:
            padding = tokenizers[common].pad_token_id or tokenizers[common].eos_token_id
            arm_scores[key] = score(
                models[key], batch(accepted, common, padding, models[key].device)
            )
        tokenization[common] = {
            "prompt_ids": [row["prompt_id"] for row in accepted],
            "arms": arm_scores,
        }
    matched, _ = coordinates(seed[:4], tokenizers)
    ref = models["reference"]
    pad = tokenizers["reference"].pad_token_id or tokenizers["reference"].eos_token_id
    weighted = weighted_weights(ref, models["milsub"], batch(matched, "reference", pad, ref.device))
    write(
        args.output,
        {
            "classification": "native_parameter_and_tokenizer_diagnostics",
            "sources": {source.key: source.revision for source in spec.models},
            "activation_calibration_prompt_ids": [row["prompt_id"] for row in matched],
            "common_tokenization": tokenization,
            "activation_weighted": weighted,
        },
    )


if __name__ == "__main__":
    main()
