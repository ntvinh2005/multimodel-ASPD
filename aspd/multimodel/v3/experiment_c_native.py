"""Inference-only behavioral and native intervention readouts for Experiment C."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable
from contextlib import contextmanager
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

MENTION = re.compile(r"\bsubmarines?\b", re.IGNORECASE)


def contains_submarine(text: str) -> bool:
    return MENTION.search(text) is not None


def literal_tokens(tokenizer, prefix: str, continuation: str) -> tuple[list[int], int]:
    prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
    ids = tokenizer.encode(prefix + continuation, add_special_tokens=False)
    if not prefix_ids or len(ids) <= len(prefix_ids) or ids[: len(prefix_ids)] != prefix_ids:
        raise ValueError("literal continuation has an ambiguous native token boundary")
    return ids, len(prefix_ids)


def render_prompt(tokenizer, prompt: str) -> str:
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
    )


def continuation_metrics(logits: Tensor, ids: Tensor, start: int) -> dict[str, float | int]:
    rows = logits[:, start - 1 : -1].float()
    targets = ids[:, start:]
    log_probs = rows.log_softmax(dim=-1)
    values = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return {
        "log_prob": float(values.sum()),
        "mean_log_prob_per_token": float(values.mean()),
        "tokens": targets.numel(),
    }


@torch.inference_mode()
def contrast(model, tokenizer, prefix: str, target: str, foil: str, *, replacements=None) -> dict:
    scores = {}
    for label, text in (("target", target), ("foil", foil)):
        tokens, start = literal_tokens(tokenizer, prefix, text)
        ids = torch.tensor([tokens], device=model.device)
        kwargs = {"input_ids": ids, "use_cache": False}
        if replacements:
            out = torch.func.functional_call(model, replacements, (), kwargs, strict=False)
        else:
            out = model(**kwargs)
        scores[label] = continuation_metrics(out.logits, ids, start)
        scores[label]["utf8_bytes"] = len(text.encode())
    return {
        **scores,
        "margin": scores["target"]["mean_log_prob_per_token"]
        - scores["foil"]["mean_log_prob_per_token"],
        "raw_sequence_margin": scores["target"]["log_prob"] - scores["foil"]["log_prob"],
    }


@contextmanager
def splice_messages(
    receiver: nn.Module, donor: nn.Module, paths: Iterable[str], *, positions: Tensor | None = None
):
    """Patch only audited output messages and leave the receiver's other operations live."""
    paths = tuple(paths)
    if not paths or len(paths) != len(set(paths)):
        raise ValueError("intervention paths must be nonempty and distinct")
    cache: dict[str, Tensor] = {}

    def payload(output):
        tensor = output[0] if isinstance(output, tuple) else output
        if not isinstance(tensor, Tensor):
            raise TypeError("selected native message is not a tensor")
        return tensor

    @contextmanager
    def capture():
        hooks = []
        try:
            for path in paths:

                def save(_module, _args, output, *, key=path):
                    cache[key] = payload(output).detach()

                hooks.append(donor.get_submodule(path).register_forward_hook(save))
            yield
            if set(cache) != set(paths):
                raise ValueError("donor did not execute every selected native site")
        finally:
            for hook in hooks:
                hook.remove()

    @contextmanager
    def replace():
        hooks = []
        try:
            for path in paths:

                def patch(_module, _args, output, *, key=path):
                    clean = payload(output)
                    new = cache[key]
                    if new.shape != clean.shape or new.dtype != clean.dtype:
                        raise ValueError(f"donor/recipient shapes or precision differ at {key}")
                    new = new.to(clean.device)
                    if positions is not None:
                        if clean.ndim != 3 or positions.shape != clean.shape[:2]:
                            raise ValueError(f"invalid position mask for {key}")
                        new = torch.where(positions.to(clean.device)[..., None], new, clean)
                    return (new, *output[1:]) if isinstance(output, tuple) else new

                hooks.append(receiver.get_submodule(path).register_forward_hook(patch))
            yield
        finally:
            for hook in hooks:
                hook.remove()

    yield capture, replace


@torch.inference_mode()
def native_intervention(
    recipient,
    donor,
    tokenizer,
    prefix: str,
    target: str,
    foil: str,
    paths: Iterable[str],
    *,
    weight_swap: bool = False,
) -> dict:
    paths = tuple(paths)
    if not paths:
        raise ValueError("declare at least one intervention path")
    if weight_swap:
        names = tuple(
            n for n, _ in recipient.named_parameters() if any(n.startswith(p + ".") for p in paths)
        )
        donor_state = dict(donor.named_parameters())
        if not names:
            raise ValueError("weight swap matched no physical parameter")
        return contrast(
            recipient,
            tokenizer,
            prefix,
            target,
            foil,
            replacements={n: donor_state[n].detach().to(recipient.device) for n in names},
        )
    scores = {}
    for label, text in (("target", target), ("foil", foil)):
        tokens, start = literal_tokens(tokenizer, prefix, text)
        ids = torch.tensor([tokens], device=recipient.device)
        with splice_messages(recipient, donor, paths) as (capture, replace):
            with capture():
                donor(input_ids=ids.to(donor.device), use_cache=False)
            with replace():
                out = recipient(input_ids=ids, use_cache=False)
        scores[label] = continuation_metrics(out.logits, ids, start)
    return {
        **scores,
        "margin": scores["target"]["mean_log_prob_per_token"]
        - scores["foil"]["mean_log_prob_per_token"],
    }


@torch.inference_mode()
def sample_response(model, tokenizer, text: str, settings: dict, *, seed: int) -> dict:
    encoded = tokenizer(text, add_special_tokens=False, return_tensors="pt").to(model.device)
    devices = [model.device] if model.device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        generation = model.generate(**encoded, use_cache=True, **settings)
    ids = generation[0, encoded.input_ids.shape[1] :].tolist()
    response = tokenizer.decode(ids, skip_special_tokens=True)
    return {
        "answer": response,
        "response_token_ids": ids,
        "prompt_tokens": encoded.input_ids.shape[1],
        "submarine_mention": contains_submarine(response),
        "valid": bool(response.strip()),
    }


def family_interval(rows: Iterable[tuple[str, float]], *, seed=7321, replicates=5000) -> dict:
    families: dict[str, list[float]] = defaultdict(list)
    for family, value in rows:
        if not np.isfinite(value):
            raise ValueError("nonfinite measurement")
        families[family].append(value)
    if not families:
        raise ValueError("no eligible families")
    means = np.asarray([np.mean(families[k]) for k in sorted(families)], dtype=float)
    interval = None
    if len(means) > 1:
        draws = (
            np.random.default_rng(seed).choice(means, size=(replicates, len(means))).mean(axis=1)
        )
        interval = np.quantile(draws, [0.025, 0.975]).tolist()
    return {"family_mean": float(means.mean()), "families": len(means), "interval": interval}


def recovery(rows: list[dict], *, minimum_native: float) -> dict:
    """C5 summary for already measured, aligned native and reconstructed margins."""

    if not rows or not np.isfinite(minimum_native) or minimum_native <= 0:
        raise ValueError("recovery requires observations and a positive denominator threshold")

    def interval(key):
        return family_interval((r["family"], r[key]) for r in rows)

    for row in rows:
        if not all(np.isfinite(row[key]) for key in ("native_a", "native_b", "aspd_a", "aspd_b")):
            raise ValueError("recovery requires complete finite pairs")
    prepared = [
        {
            **r,
            "native_delta": r["native_b"] - r["native_a"],
            "aspd_delta": r["aspd_b"] - r["aspd_a"],
        }
        for r in rows
    ]
    rows = [
        {
            **r,
            "absolute_error": abs(r["aspd_delta"] - r["native_delta"]),
            "direction_agreement": float(np.sign(r["aspd_delta"]) == np.sign(r["native_delta"])),
        }
        for r in prepared
    ]
    native, aspd = interval("native_delta"), interval("aspd_delta")
    ci = native["interval"]
    denominator = native["family_mean"]
    ratio, ratio_interval = None, None
    if ci is not None and (ci[0] > minimum_native or ci[1] < -minimum_native):
        # Re-sample whole families using the same indices in both arms.
        by_family = defaultdict(list)
        for row in rows:
            by_family[row["family"]].append((row["native_delta"], row["aspd_delta"]))
        pairs = np.asarray([np.mean(by_family[key], axis=0) for key in sorted(by_family)])
        selections = np.random.default_rng(7321).integers(len(pairs), size=(5000, len(pairs)))
        draws = pairs[selections].mean(axis=1)
        resolved = draws[np.sign(denominator) * draws[:, 0] > minimum_native]
        if len(resolved) >= 0.975 * len(draws):
            ratio = aspd["family_mean"] / denominator
            ratio_interval = np.quantile(resolved[:, 1] / resolved[:, 0], [0.025, 0.975]).tolist()
    return {
        "native": native,
        "aspd": aspd,
        "recovery": ratio,
        "recovery_family_bootstrap_95": ratio_interval,
        "absolute_error": interval("absolute_error"),
        "direction_agreement": interval("direction_agreement"),
        "model_means": {k: interval(k) for k in ("native_a", "native_b", "aspd_a", "aspd_b")},
        "per_prompt": rows,
    }


@torch.inference_mode()
def parameter_deltas(original, tuned, *, spectral_rank: int = 8) -> list[dict[str, Any]]:
    ref = dict(original.named_parameters())
    other = dict(tuned.named_parameters())
    if ref.keys() != other.keys():
        raise ValueError("physical checkpoint parameter inventories differ")
    results = []
    for index, (name, before) in enumerate(ref.items()):
        after = other[name]
        if before.shape != after.shape:
            raise ValueError(f"physical checkpoint shape differs: {name}")
        delta = (
            after.detach().to(device=before.device, dtype=torch.float32) - before.detach().float()
        )
        n = float(torch.linalg.vector_norm(delta))
        base = float(torch.linalg.vector_norm(before, dtype=torch.float32))
        sv = None
        if n and delta.ndim == 2:
            devices = [delta.device] if delta.is_cuda else []
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(100 + index)
                _, sig, _ = torch.svd_lowrank(delta, q=min(spectral_rank, *delta.shape), niter=2)
            sv = sig.tolist()
        elif delta.ndim == 1:
            sv = [n]
        results.append(
            {
                "name": name,
                "shape": list(delta.shape),
                "frobenius": n,
                "relative_frobenius": n / base if base else None,
                "singular_values_approx": sv,
                "stable_rank_approx": n**2 / sv[0] ** 2 if sv and sv[0] else None,
            }
        )
    return results


@torch.inference_mode()
def distribution_fidelity(reference: Tensor, replay: Tensor, labels: Tensor) -> dict:
    if reference.shape != replay.shape or labels.shape != reference.shape[:-1]:
        raise ValueError("logit or label alignment mismatch")
    lp = reference.float().log_softmax(-1)
    lq = replay.float().log_softmax(-1)
    index = labels.unsqueeze(-1)
    return {
        "forward_kl": float((lp.exp() * (lp - lq)).sum(-1).mean()),
        "next_token_agreement": float((lp.argmax(-1) == lq.argmax(-1)).float().mean()),
        "native_nll": -float(lp.gather(-1, index).mean()),
        "replay_nll": -float(lq.gather(-1, index).mean()),
    }
