"""Export native decoder states after a full discovery behavioral screen."""

from __future__ import annotations

import argparse
import resource
import time
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

from aspd.multimodel.cli.evaluate_deep_temporal import PROPOSAL, contract
from aspd.multimodel.cli.evaluate_temporal_format import hidden, jsonl, seal, sealed
from aspd.multimodel.cli.prepare_aspd_v3_induction import _write_jsonl
from aspd.multimodel.posthoc.artifacts import sha256_file, write_json
from aspd.multimodel.v3.deep_temporal import paired_bootstrap
from aspd.multimodel.v3.induction import MODEL_ORDER
from aspd.multimodel.v3.models import load_frozen_v3_model


def competence(rows, by_id, form, operation):
    """Test the target form without pooling easier explicit or control cases."""
    by_mode = defaultdict(list)
    for score in rows:
        orig = by_id[score["example"]]
        if (orig["operation"], orig["metadata"].get("form")) != (operation, form):
            continue
        raw = score["correct"]
        by_mode[orig["mode"]].append((orig["family"], 0.5 if raw is None else float(raw)))
    return {k: paired_bootstrap(v) for k, v in sorted(by_mode.items())}


@torch.inference_mode()
def layer_vectors(unit, ids, roles, device):
    """Collect block outputs at exact native positions, excluding final norm."""
    vectors = []

    def write(_m, _a, out):
        vectors.append(hidden(out)[0, roles].float().cpu())

    with ExitStack() as handles:
        for layer in unit.text_backbone.layers:
            handles.callback(layer.register_forward_hook(write).remove)
        unit.forward_model(
            input_ids=torch.as_tensor([ids], device=device),
            use_cache=False,
            logits_to_keep=1,
            return_dict=True,
        )
    return torch.stack(vectors).numpy()


def observations(unit, cases, model, device):
    for row in cases:
        rec = row["models"][model]
        p = rec["prefix_last"]
        logical = {"completed_source": p, "query": rec["query"]}
        logical.update({role: span["indices"][-1] for role, span in rec["spans"].items()})
        coords = list(logical.values())
        both = layer_vectors(unit, rec["ids"], coords, device)
        source_only = layer_vectors(
            unit, rec["ids"][: p + 1], [i for i in coords if i <= p], device
        )
        j = 0
        for index, (role, position) in enumerate(logical.items()):
            if position <= p:
                # Use the truly question-free forward for source analyses.
                vector = source_only[:, j]
                drift = float(np.max(abs(vector - both[:, index])))
                j += 1
            else:
                vector = both[:, index]
                drift = None
            yield (
                {
                    "example": row["id"],
                    "family": row["family"],
                    "variant": row["variant"],
                    "operation": row["operation"],
                    "role": role,
                    "position": position,
                    "token_id": rec["ids"][position],
                    "heldout_fit_allowed": False,
                    "discovery_fit_allowed": row["metadata"].get("fit_eligible", True),
                    "completed_source_anchor": row["prefix_anchor"],
                    "query_anchor": row["query_anchor"],
                    "exact_anchor": (
                        row["query_anchor"]
                        if role == "query"
                        else row["prefix_anchor"]
                        if role == "completed_source"
                        else rec["spans"][role]["aligned_end_anchor"]
                    ),
                    "prefix_full_forward_disagreement": drift,
                    "metadata": row["metadata"],
                },
                vector,
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "prepared", "screen", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--operation", required=True)
    p.add_argument("--form", required=True)
    p.add_argument("--model", required=True, choices=MODEL_ORDER)
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    started = time.monotonic()
    registry, _, contract_meta = contract(a.config)
    prep, digest = sealed(a.prepared)
    measured, screen_digest = sealed(a.screen)
    if (
        measured["preparedSha256"],
        measured["split"],
        measured["model"],
        measured["benchmark"],
    ) != (digest, "discovery", a.model, False):
        raise ValueError(
            "collecting representations requires the full discovery screen for this model"
        )
    if (
        prep["models"] != contract_meta["models"]
        or prep["checkpointSha256"] != contract_meta["checkpointSha256"]
    ):
        raise ValueError("the frozen model contract differs")
    cases = {r["id"]: r for r in jsonl(a.prepared / "discovery.jsonl")}
    score = list(jsonl(a.screen / "scores.jsonl"))
    if set(cases) != {r["example"] for r in score} or len(cases) != len(score):
        raise ValueError("full discovery screen is incomplete")
    gate = competence(score, cases, a.form, a.operation)
    for mode in ("literal", "forced"):
        q = gate.get(mode)
        if (
            not q
            or q["n"] != measured["families"]
            or q["mean"] < PROPOSAL[f"{mode}_accuracy_min"]
            or q["ci95"][0] <= PROPOSAL["primary_ci_lower_vs_chance"]
        ):
            raise ValueError(f"{a.operation}/{a.form} failed the discovery behavior gate: {mode}")
    unit = load_frozen_v3_model(registry[a.model], a.device, local_files_only=True)
    proven = prep["models"][a.model]
    if (
        unit.provenance["revision"] != proven["revision"]
        or unit.provenance["tokenizer_revision"] != proven["tokenizer_revision"]
    ):
        raise ValueError("native model or tokenizer revision drift")
    # Retain both primary and comparator forms where the operation is individually defined.
    selected = [
        r for r in cases.values() if r["operation"] == a.operation and r["mode"] == "literal"
    ]
    meta, vectors = zip(*observations(unit, selected, a.model, a.device), strict=True)
    a.output.mkdir(exist_ok=False, parents=True)
    np.savez_compressed(a.output / "states.npz", states=np.stack(vectors))
    _write_jsonl(a.output / "locations.jsonl", meta)
    write_json(a.output / "competence.json", gate)
    seal(
        a.output,
        {
            "dataset": prep["dataset"],
            "model": a.model,
            "split": "discovery",
            "preparedSha256": digest,
            "screenSha256": screen_digest,
            "operation": a.operation,
            "primary_form": a.form,
            "checkpointSha256": prep["checkpointSha256"],
            "driverSha256": sha256_file(Path(__file__)),
            "seconds": time.monotonic() - started,
            "rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved()
            if a.device.startswith("cuda")
            else None,
        },
        ["states.npz", "locations.jsonl", "competence.json"],
    )


if __name__ == "__main__":
    main()
