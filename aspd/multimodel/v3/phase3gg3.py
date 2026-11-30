"""Fixed-geometry component measurements for the final integration sprint."""

from collections import defaultdict

import torch

from aspd.multimodel.v3 import phase3gg2 as native
from aspd.multimodel.v3.deep_temporal import paired_bootstrap

LANES = 14
MODELS = {"gemma": (0, 15, 16, 5801), "granite": (2, 20, 22, 3821)}


def repeat_ids(ids, donor=None):
    return [ids, ids if donor is None else donor, *([ids] * (LANES - 2))]


def slots(rows, width, sample):
    return sample.new_zeros((rows, width), dtype=torch.float32)


def summarize(rows, fn):
    return paired_bootstrap((r["family"], fn(r)) for r in rows)


def positive(cell):
    return bool(cell["ci95"] and cell["ci95"][0] > 0)


def constant_family_sign(rows, key):
    by_family = defaultdict(list)
    for row in rows:
        by_family[row["family"]].append(row[key])
    return {k: sum(v) / len(v) for k, v in by_family.items()}


def contribution(weights, v, width):
    return native.weighted_values(weights, v.reshape(-1, width), len(weights))


def normalized_effect(vector, delta, scale):
    x = (vector.float() @ delta.float()) * scale
    y = (vector.double() @ delta.double()) * scale
    return float(x), abs(float(x) - float(y))
