"""Reuse the original M4 seed-2 implementation and exact intervention hooks."""

from __future__ import annotations

from copy import copy
from pathlib import Path

import numpy as np
import torch

from experiments.toy_completion_v1.audit import sha256, write_json
from experiments.toy_completion_v1.cases import excluded_input_ids
from experiments.toy_distributed_v1.run import load_json
from experiments.toy_mechanism_v1.run import convert
from experiments.toy_split_carry_v1.run import history

PREVIOUS = Path("experiments/toy_split_carry_v1/results")
STUDY = Path("experiments/toy_m4_circuit_v1")
Q = 12


def inputs_and_plan():
    seen, hashes = history()
    for stage in ("discovery", "local", "motifs", "readout", "digit3"):
        path = PREVIOUS / stage / "inputs.json.gz"
        hashes[str(path)] = sha256(path)
        seen.update(excluded_input_ids(load_json(path)))
    plan = PREVIOUS / "discovery/plan.json.gz"
    extension = PREVIOUS / "digit3/plan.json.gz"
    for path in (plan, extension, PREVIOUS / "summary.json"):
        hashes[str(path)] = sha256(path)
    return seen, hashes, load_json(plan), load_json(extension)


def write(path, value):
    write_json(path, convert(value))


def exact_score(arm, logits):
    q = logits[:, arm.q, :10].float()
    alternatives = q.clone()
    alternatives[:, 1] = -torch.inf
    return (
        torch.stack(
            [q[:, 1] - q[:, 0], q.argmax(-1), q[:, 1] - alternatives.max(-1).values], dim=-1
        )
        .cpu()
        .numpy()
    )


class ProjectionProbe:
    """Capture physical writes after edits or apply a full-matrix diagnostic replacement."""

    def __init__(self, tap, record, replace):
        self.tap, self.record, self.replace = tap, record, replace
        self.values = {}

    def __getattr__(self, name):
        return getattr(self.tap, name)

    def run(self, tokens, *, edit=None):
        def hook(matrix, x, y):
            revised = edit(matrix, x, y) if edit else None
            value = y if revised is None else revised
            for token, donor in self.replace.get(matrix, []):
                value = value.clone()
                value[:, token] = donor
                revised = value
            for token in self.record.get(matrix, []):
                self.values[matrix, token] = value[:, token].clone()
            return revised

        return self.tap.run(tokens, edit=hook)


def probe(arm, record=None, replace=None):
    changed = copy(arm)
    changed.tap = ProjectionProbe(arm.tap, record or {}, replace or {})
    changed.score = lambda logits: exact_score(changed, logits)
    return changed


def physical(arm, label, sites):
    logits, _, xy = arm.tap.run(arm.tokens[label], want_xy=True)
    result = {
        matrix: [
            (token, xy[matrix][1].reshape(*arm.tokens[label].shape, -1)[:, token])
            for token in tokens
        ]
        for matrix, tokens in sites.items()
    }
    return result, exact_score(arm, logits)


def selected_margin(original, extended, seed=91820):
    """A predeclared tail contrast with pairing preserved under resampling."""
    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, len(original), size=(4000, len(original)))
    difference = np.quantile(extended[sampled], 0.10, axis=1) - np.quantile(
        original[sampled], 0.10, axis=1
    )
    return {
        "quantiles": [float(np.quantile(m, 0.10)) for m in (original, extended)],
        "lower95": float(np.quantile(difference, 0.025)),
        "selected": bool(
            (extended > 0).sum() >= (original > 0).sum() and np.quantile(difference, 0.025) > 0
        ),
    }
