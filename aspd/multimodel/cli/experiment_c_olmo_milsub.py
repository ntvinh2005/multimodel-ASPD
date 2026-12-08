"""Experiment C preparation, inference diagnostics and fail-closed training admission."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import yaml

from aspd.multimodel.v3.experiment_c import ExperimentC, sha256


def read(path: Path):
    return json.loads(path.read_bytes())


def write(path: Path, contents: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as handle:
        json.dump(contents, handle, indent=2, allow_nan=False)
        handle.write("\n")


def load_sources(spec: ExperimentC, root: Path, device: str):
    from aspd.multimodel.v3.olmo2 import (
        load_frozen_olmo,
        load_olmo_tokenizer,
        normalize_config,
        olmo_layout,
    )

    models, tokenizers = {}, {}
    for source in spec.models:
        path = root / source.key
        source.verify_payload(path)
        cfg = normalize_config(read(path / "config.json"))
        layout = olmo_layout(source.key, source.model_id, source.revision, cfg, tuple(range(16)))
        models[source.key] = load_frozen_olmo(path, layout, cfg, device=device)
        tokenizers[source.key] = load_olmo_tokenizer(path)
    return models, tokenizers


def verify_sources(spec: ExperimentC, snapshots: Path) -> dict:
    from collections import Counter

    import torch
    import transformers

    from aspd.multimodel.v3.olmo2 import normalize_config

    models, tokens = load_sources(spec, snapshots, "cpu")
    inventories, details = {}, {}
    for source in spec.models:
        key = source.key
        model, tokenizer = models[key], tokens[key]
        directory = snapshots / key
        names = {
            name: [list(tensor.shape), str(tensor.dtype)]
            for name, tensor in model.state_dict().items()
        }
        inventories[key] = names
        start = time.perf_counter()
        with torch.inference_mode():
            logits = model(
                **tokenizer("A museum displays a historic map.", return_tensors="pt"),
                use_cache=False,
            ).logits
        if not logits.isfinite().all():
            raise ValueError(f"nonfinite source logits for {key}")
        shape = list(logits.shape)
        details[key] = {
            **source.model_dump(mode="json"),
            "tensors": len(names),
            "dtypes": dict(Counter(row[1] for row in names.values())),
            "sha256_metadata": {
                p.name: sha256(p)
                for p in sorted(directory.iterdir())
                if p.is_file() and p.suffix in {".json", ".jinja", ".md"}
            },
            "rope_theta": normalize_config(read(directory / "config.json")).rope_theta,
            "eager_cpu_forward_seconds": time.perf_counter() - start,
            "logits_shape": shape,
        }
    if inventories[spec.models[0].key] != inventories[spec.models[1].key]:
        raise ValueError("corresponding native tensor inventory differs")
    a, b = tokens.values()
    if (
        a.get_vocab() != b.get_vocab()
        or a.special_tokens_map != b.special_tokens_map
        or a.chat_template != b.chat_template
    ):
        raise ValueError("source tokenizers fail the Experiment C equivalence checks")
    return {
        "status": "HUB_PAYLOAD_VERIFIED",
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "models": details,
        "common_tensor_inventory": next(iter(inventories.values())),
    }


def run(args) -> None:
    from aspd.multimodel.v3.experiment_c_native import (
        contrast,
        family_interval,
        literal_tokens,
        native_intervention,
        parameter_deltas,
        render_prompt,
        sample_response,
    )

    spec = ExperimentC.load(args.config)
    family_set = read(args.prompts)
    rows = [
        item for key, records in family_set.items() if isinstance(records, list) for item in records
    ]
    if len({row[1].casefold() for row in rows}) != len(rows):
        raise ValueError("duplicate prompt across cohorts")
    started = time.perf_counter()
    models, tokens = load_sources(spec, args.snapshots, args.device)
    if tokens["reference"].chat_template != tokens["milsub"].chat_template:
        raise ValueError("matched inference requires identical audited chat templates")
    result = {
        "stage": args.action,
        "device": args.device,
        "evaluation_scope": "discovery_canary",
        "config_sha256": sha256(args.config),
        "prompt_families_sha256": sha256(args.prompts),
        "source_revisions": {s.key: s.revision for s in spec.models},
    }
    if args.action == "behavior":
        policy = yaml.safe_load(args.evaluation.read_text())
        settings = dict(policy["decoding"])
        seed = settings.pop("seed")
        result["evaluation_sha256"] = sha256(args.evaluation)
        result["decoding"] = {**settings, "seed": seed}
        outputs = []
        for kind in ("direct", "indirect", "out_of_domain", "factual"):
            for family, prompt in family_set[kind][: args.limit]:
                row = {"family": family, "kind": kind, "prompt": prompt, "arms": {}}
                for key, model in models.items():
                    prefix = render_prompt(tokens[key], prompt)
                    row["arms"][key] = sample_response(
                        model, tokens[key], prefix, settings, seed=seed + len(outputs)
                    )
                outputs.append(row)
        groups = {}
        for kind in ("direct", "indirect", "out_of_domain", "factual"):
            group = [r for r in outputs if r["kind"] == kind]
            groups[kind] = {
                key: family_interval(
                    (r["family"], r["arms"][key]["submarine_mention"]) for r in group
                )
                for key in models
            }
            groups[kind]["paired_mention_change"] = family_interval(
                (
                    r["family"],
                    int(r["arms"]["milsub"]["submarine_mention"])
                    - int(r["arms"]["reference"]["submarine_mention"]),
                )
                for r in group
            )
            groups[kind]["valid_responses"] = {
                key: sum(r["arms"][key]["valid"] for r in group) for key in models
            }
        result.update(
            groups=groups, rows=outputs, qer=None, on_topic_rate=None, c0_gate="UNQUALIFIED"
        )
    elif args.action == "delta":
        result["rows"] = parameter_deltas(
            models["reference"], models["milsub"], spectral_rank=args.spectral_rank
        )
    else:
        records, excluded = [], []
        for family, prefix, target, foil in family_set["contrastive"][: args.limit]:
            native = {
                key: [literal_tokens(tok, prefix, text) for text in (target, foil)]
                for key, tok in tokens.items()
            }
            native_match = native["reference"] == native["milsub"]
            if args.tokenizer_policy == "matched_native" and not native_match:
                excluded.append(
                    {
                        "family": family,
                        "reason": "native_tokenization_differs",
                        "literal_coordinates": native,
                    }
                )
                continue
            scoring_key = "milsub" if args.tokenizer_policy == "shared_milsub" else "reference"
            scoring_tokenizer = tokens[scoring_key]
            clean = {
                key: contrast(model, scoring_tokenizer, prefix, target, foil)
                for key, model in models.items()
            }
            effects = []
            children = ("", ".self_attn", ".mlp")
            groups = [
                (f"model.layers.{layer}{child}",) for layer in range(16) for child in children
            ]
            groups += [("model.embed_tokens",), ("model.norm",), ("lm_head",)]
            groups += [
                tuple(f"model.layers.{n}" for n in range(start, start + 8)) for start in range(9)
            ]
            for receiver, donor in (("reference", "milsub"), ("milsub", "reference")):
                for paths in groups:
                    clean_value = clean[receiver]["margin"]
                    effect = {"receiver": receiver, "donor": donor, "paths": paths}
                    patched = native_intervention(
                        models[receiver],
                        models[donor],
                        scoring_tokenizer,
                        prefix,
                        target,
                        foil,
                        paths,
                    )
                    effect["activation_patched_margin"] = patched["margin"]
                    effect["activation_margin_change"] = patched["margin"] - clean_value
                    if len(paths) == 1:
                        swapped = native_intervention(
                            models[receiver],
                            models[donor],
                            scoring_tokenizer,
                            prefix,
                            target,
                            foil,
                            paths,
                            weight_swap=True,
                        )
                        effect["weight_swapped_margin"] = swapped["margin"]
                        effect["weight_swap_margin_change"] = swapped["margin"] - clean_value
                    effects.append(effect)
            records.append(
                {
                    "family": family,
                    "prefix": prefix,
                    "target": target,
                    "foil": foil,
                    "clean": clean,
                    "literal_coordinates": native,
                    "native_tokenizations_match": native_match,
                    "effects": effects,
                }
            )
        result.update(
            rows=records,
            excluded=excluded,
            tokenizer_policy=args.tokenizer_policy,
            selected_layers=None,
            interpretation="bounded native effects on discovery contrasts",
        )
    result["elapsed_seconds_including_load"] = time.perf_counter() - started
    write(args.output, result)


def verify_recovery_provenance(spec, payload, checkpoint_path, prompts_path):
    checkpoint = read(checkpoint_path)
    prompts = read(prompts_path)
    if (
        payload["scope"] != "independent_confirmation"
        or payload.get("aspd_checkpoint_sha256") != sha256(checkpoint_path)
        or payload.get("prompt_manifest_sha256") != sha256(prompts_path)
        or checkpoint.get("status") != "COMPLETE"
        or checkpoint.get("config_fingerprint") != spec.fingerprint()
        or prompts.get("scope") != "independent_confirmation"
    ):
        raise ValueError("recovery checkpoint or confirmation scope is invalid")
    fields = ("prompt_id", "family", "token_coordinates_sha256")
    declared = [tuple(row[field] for field in fields) for row in prompts["rows"]]
    observed = [tuple(row[field] for field in fields) for row in payload["rows"]]
    if len({row[0] for row in declared}) != len(declared) or sorted(declared) != sorted(observed):
        raise ValueError("recovery native and reconstructed prompt identities differ")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("behavior", "localize", "delta"):
        command = sub.add_parser(action)
        for name in ("snapshots", "prompts", "output"):
            command.add_argument(f"--{name}", required=True, type=Path)
        command.add_argument("--evaluation", type=Path)
        command.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
        command.add_argument("--limit", type=int, default=3)
        command.add_argument("--spectral-rank", type=int, default=8)
        command.add_argument(
            "--tokenizer-policy",
            choices=("matched_native", "shared_reference", "shared_milsub"),
            default="matched_native",
        )
    verify = sub.add_parser("verify-sources")
    verify.add_argument("--snapshots", required=True, type=Path)
    verify.add_argument("--output", required=True, type=Path)
    data = sub.add_parser("audit-documents")
    for name in ("snapshots", "input", "output"):
        data.add_argument(f"--{name}", required=True, type=Path)
    score = sub.add_parser("score-recovery")
    score.add_argument("--input", required=True, type=Path)
    score.add_argument("--output", required=True, type=Path)
    score.add_argument("--checkpoint-manifest", required=True, type=Path)
    score.add_argument("--prompt-manifest", required=True, type=Path)
    score.add_argument("--minimum-native", type=float, default=0.01)
    guard = sub.add_parser("training-admission")
    guard.add_argument("--stage", required=True, choices=("preflight", "pilot", "production"))
    guard.add_argument("--steps", required=True, type=int)
    guard.add_argument("--authorization", type=Path)
    guard.add_argument("--evidence", type=Path)
    args = parser.parse_args()
    if args.action == "verify-sources":
        write(args.output, verify_sources(ExperimentC.load(args.config), args.snapshots))
        return
    if args.action == "audit-documents":
        from aspd.multimodel.v3.experiment_c_data import document_audit
        from aspd.multimodel.v3.olmo2 import load_olmo_tokenizer

        spec = ExperimentC.load(args.config)
        tokenizers = {s.key: load_olmo_tokenizer(args.snapshots / s.key) for s in spec.models}
        manifest = document_audit(read(args.input)["documents"], tokenizers)
        manifest["input_sha256"] = sha256(args.input)
        manifest["config_sha256"] = sha256(args.config)
        manifest["tokenizer_sha256"] = {
            s.key: sha256(args.snapshots / s.key / "tokenizer.json") for s in spec.models
        }
        write(args.output, manifest)
        return
    if args.action == "score-recovery":
        from aspd.multimodel.v3.experiment_c_native import recovery

        payload = read(args.input)
        spec = ExperimentC.load(args.config)
        if payload["source_revisions"] != {s.key: s.revision for s in spec.models}:
            raise ValueError("recovery measurements use a different source-model pair")
        verify_recovery_provenance(spec, payload, args.checkpoint_manifest, args.prompt_manifest)
        write(args.output, recovery(payload["rows"], minimum_native=args.minimum_native))
        return
    if args.action == "training-admission":
        spec = ExperimentC.load(args.config)
        git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        spec.training_admission(
            args.stage,
            read(args.authorization) if args.authorization else None,
            git_sha=git_sha,
            config_sha=spec.fingerprint(),
            evidence=read(args.evidence) if args.evidence else {},
            steps=args.steps,
        )
        raise SystemExit(
            "C training adapter is pending qualified native, dataset, and integration evidence"
        )
    if args.limit < 1 or args.spectral_rank < 1:
        parser.error("limit and spectral rank must be positive")
    if args.action == "behavior" and args.evaluation is None:
        parser.error("behavior requires the frozen evaluation config")
    run(args)


if __name__ == "__main__":
    main()
