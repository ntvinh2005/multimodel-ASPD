"""Matched-token, bidirectional OLMo localization on two frozen models."""

from __future__ import annotations

import argparse
import time

import torch

from aspd.multimodel.cli.experiment_c_inference import CONFIG, load_arm
from aspd.multimodel.cli.experiment_c_olmo_milsub import write
from aspd.multimodel.v3.experiment_c import ORDER, ExperimentC, digest
from aspd.multimodel.v3.experiment_c_native import literal_tokens, splice_messages
from aspd.multimodel.v3.experiment_c_population import audit_population, contrastive_population

SCOPE = "localization_discovery"


def coordinates(rows, tokenizers):
    matched, excluded = [], []
    for row in rows:
        positions = {}
        for key, tokenizer in tokenizers.items():
            try:
                positions[key] = {
                    choice: literal_tokens(tokenizer, row["prompt"], row[choice])
                    for choice in ("target", "foil")
                }
            except ValueError:
                positions[key] = None
        enriched = {**row, "coordinates": positions}
        if all(positions.values()) and positions[ORDER[0]] == positions[ORDER[1]]:
            matched.append(enriched)
        else:
            excluded.append(enriched)
    return matched, excluded


def batch(rows, key, pad, device):
    joined, starts = zip(
        *(row["coordinates"][key][choice] for row in rows for choice in ("target", "foil")),
        strict=True,
    )
    lengths = torch.tensor([len(row) for row in joined], device=device)
    width = max(map(len, joined))
    ids = torch.tensor([seq + [pad] * (width - len(seq)) for seq in joined], device=device)
    positions = torch.arange(width, device=device)[None]
    attention = positions < lengths[:, None]
    readout = attention[:, 1:] & (positions[:, 1:] >= torch.tensor(starts, device=device)[:, None])
    return ids, attention, readout


@torch.inference_mode()
def score(model, payload, *, replacements=None):
    ids, mask, readout = payload
    kwargs = {"input_ids": ids, "attention_mask": mask, "use_cache": False}
    logits = (
        torch.func.functional_call(model, replacements, (), kwargs, strict=False)
        if replacements
        else model(**kwargs)
    ).logits
    lp = logits[:, :-1].float().log_softmax(dim=-1)
    values = lp.gather(-1, ids[:, 1:, None]).squeeze(-1)
    summed = (values * readout).sum(-1)
    lengths = readout.sum(-1)
    normalized = summed / lengths
    return [
        {
            "raw": raw,
            "token_normalized": margin,
            "target_log_prob": t,
            "foil_log_prob": f,
            "target_tokens": tl,
            "foil_tokens": fl,
        }
        for raw, margin, t, f, tl, fl in zip(
            (summed[::2] - summed[1::2]).tolist(),
            (normalized[::2] - normalized[1::2]).tolist(),
            summed[::2].tolist(),
            summed[1::2].tolist(),
            lengths[::2].tolist(),
            lengths[1::2].tolist(),
            strict=True,
        )
    ]


def weight_groups():
    layers = [f"model.layers.{index}" for index in range(16)]
    projections = {
        "self_attn": ("q_proj", "k_proj", "v_proj", "o_proj"),
        "mlp": ("gate_proj", "up_proj", "down_proj"),
    }
    norms = (
        "self_attn.q_norm",
        "self_attn.k_norm",
        "post_attention_layernorm",
        "post_feedforward_layernorm",
    )
    return {
        **{layer: (layer,) for layer in layers},
        **{f"window_{start:02d}": tuple(layers[start : start + 8]) for start in range(9)},
        **{name: (name,) for name in ("model.embed_tokens", "model.norm", "lm_head")},
        **{
            f"{layer}.{name}": (f"{layer}.{name}",)
            for layer in layers
            for name in (*projections, *norms)
        },
        **{
            f"{layer}.{group}.{name}": (f"{layer}.{group}.{name}",)
            for layer in layers
            for group, names in projections.items()
            for name in names
        },
        **{
            f"window_{start:02d}_{group}": tuple(
                f"{layer}.{group}" for layer in layers[start : start + 8]
            )
            for start in range(9)
            for group in projections
        },
    }


def select_weights(state, paths):
    result = {
        name: value
        for name, value in state.items()
        if any(name == path or name.startswith(path + ".") for path in paths)
    }
    if not all(
        any(name == path or name.startswith(path + ".") for name in result) for path in paths
    ):
        raise ValueError(f"Missing native physical path: {paths}")
    return result


@torch.inference_mode()
def run_direction(
    receiver_key, receiver, donor, rows, pad, size, *, full=False, interventions=None
):
    with torch.cuda.device(receiver.device):
        started = time.monotonic()
        clean_weights = dict(receiver.named_parameters())
        donor_weights = {
            key: value.detach().to(receiver.device) for key, value in donor.named_parameters()
        }
        if clean_weights.keys() != donor_weights.keys():
            raise ValueError("native source parameter inventories differ")
        payloads = [
            batch(rows[i : i + size], receiver_key, pad, receiver.device)
            for i in range(0, len(rows), size)
        ]

        def sweep(replacements=None):
            return [
                value
                for payload in payloads
                for value in score(receiver, payload, replacements=replacements)
            ]

        native = sweep()
        identity = sweep(clean_weights)
        endpoint = sweep(donor_weights)
        donor_scores = [
            value
            for ids, mask, readout in payloads
            for value in score(
                donor, (ids.to(donor.device), mask.to(donor.device), readout.to(donor.device))
            )
        ]
        groups = weight_groups()
        tested = (
            interventions
            if interventions is not None
            else (
                groups
                if full
                else {
                    key: group
                    for key, group in groups.items()
                    if key.startswith("window_") and len(group) == 8
                }
            )
        )
        return {
            "native": native,
            "identity": identity,
            "sham_final_norm": sweep(select_weights(clean_weights, ("model.norm",))),
            "complete_donor": endpoint,
            "donor_native": donor_scores,
            "joint_native_weight_swaps": {
                key: sweep(select_weights(donor_weights, paths)) for key, paths in tested.items()
            },
            "seconds": time.monotonic() - started,
        }


@torch.inference_mode()
def activation_screen(receiver_key, receiver, donor, rows, pad, size, *, prompt_only):
    """Single-site messages with everything else live on the receiver."""
    result = {}
    paths = [
        f"model.layers.{layer}{sub}" for layer in range(16) for sub in ("", ".self_attn", ".mlp")
    ]
    for path in paths:
        values = []
        for i in range(0, len(rows), size):
            subset = rows[i : i + size]
            payload = batch(subset, receiver_key, pad, receiver.device)
            ids, mask, _ = payload
            patch_mask = None
            if prompt_only:
                stops = [
                    row["coordinates"][receiver_key][choice][1]
                    for row in subset
                    for choice in ("target", "foil")
                ]
                patch_mask = (
                    torch.arange(ids.shape[1], device=ids.device)[None]
                    < torch.tensor(stops, device=ids.device)[:, None]
                )
            with splice_messages(receiver, donor, (path,), positions=patch_mask) as (
                capture,
                replace,
            ):
                with capture():
                    donor(
                        input_ids=ids.to(donor.device),
                        attention_mask=mask.to(donor.device),
                        use_cache=False,
                    )
                with replace():
                    values.extend(score(receiver, payload))
        result[path] = values
    return result


def main():
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshots", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spec = ExperimentC.load(CONFIG)
    models, tokenizers = {}, {}
    for index, key in enumerate(ORDER):
        models[key], tokenizers[key] = load_arm(spec, args.snapshots, key, f"cuda:{index}")
    population = contrastive_population(SCOPE)
    matched, excluded = coordinates(population, tokenizers)
    if not matched:
        raise ValueError("no matched causal rows")
    pad = tokenizers["reference"].pad_token_id
    if pad is None:
        pad = tokenizers["reference"].eos_token_id

    def measure(receiver_key, donor_key):
        receiver, donor = models[receiver_key], models[donor_key]
        data = run_direction(receiver_key, receiver, donor, matched, pad, 16, full=True)
        data["activation_full"] = activation_screen(
            receiver_key,
            receiver,
            donor,
            matched,
            pad,
            16,
            prompt_only=False,
        )
        data["activation_prompt_positions"] = activation_screen(
            receiver_key,
            receiver,
            donor,
            matched,
            pad,
            16,
            prompt_only=True,
        )
        data["common_tokenization"] = {}
        for key in ORDER:
            eligible = [row for row in matched + excluded if row["coordinates"][key] is not None]
            coordinate_rows = [
                {**row, "coordinates": {receiver_key: row["coordinates"][key]}} for row in eligible
            ]
            with torch.inference_mode():
                data["common_tokenization"][key] = {
                    "prompt_ids": [row["prompt_id"] for row in eligible],
                    "native_scores": [
                        value
                        for i in range(0, len(eligible), 16)
                        for value in score(
                            receiver,
                            batch(coordinate_rows[i : i + 16], receiver_key, pad, receiver.device),
                        )
                    ],
                }
        data["runtime"] = {
            "gpu": torch.cuda.get_device_name(receiver.device),
            "peak_memory_bytes": torch.cuda.max_memory_allocated(receiver.device),
        }
        return data

    # Hooks and functional_call both temporarily modify a module. Complete one
    # direction before the same module serves as the other direction's donor.
    forward = measure("reference", "milsub")
    reverse = measure("milsub", "reference")
    write(
        args.output,
        {
            "experiment": spec.experiment_family,
            "scope": SCOPE,
            "source_revisions": {source.key: source.revision for source in spec.models},
            "scientific_configuration_sha256": spec.fingerprint(),
            "population_sha256": digest(population),
            "population": audit_population(population),
            "matched": matched,
            "excluded": excluded,
            "arms": {"reference": forward, "milsub": reverse},
            "selected_layers": None,
            "status": "DISCOVERY_ONLY",
        },
    )


if __name__ == "__main__":
    main()
