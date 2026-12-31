"""Fresh general cohorts and the original six local carry truth-table cells."""
import numpy as np
import torch

from experiments.toy_amplify_v1.cases import STRATA, sample_strata, targets
from experiments.toy_completion_v1.cases import case_id

CELLS = tuple(f"c{carry}s{total}" for carry in (0, 1) for total in (8, 9, 10))
NAMES = STRATA + CELLS


def local_cases(data, n, split, digit, generator, seen):
    result = {}
    pairs = torch.cartesian_prod(torch.arange(10), torch.arange(10))
    transit = digit - 1
    for cell in CELLS:
        carry, total = int(cell[1]), int(cell[3:])
        sums = pairs.sum(1)
        source = pairs[(sums >= 10) == carry]
        other = pairs[sums == total]
        saved = []
        for _ in range(32):
            d = torch.randint(10, (max(n * 32, 1024), 5), generator=generator)
            e = 9 - d
            d[:, 0], e[:, 0] = source[torch.randint(len(source), (len(d),), generator=generator)].T
            d[:, transit], e[:, transit] = other[torch.randint(len(other), (len(d),), generator=generator)].T
            for i in data.in_split(d, e, split).nonzero().flatten().tolist():
                key = case_id(d[i], e[i])
                if key in seen:
                    continue
                seen.add(key)
                saved.append(torch.stack((d[i], e[i]), dim=-1))
                if len(saved) == n:
                    break
            if len(saved) == n:
                break
        if len(saved) != n:
            raise RuntimeError(f"Could not sample {n} rows for digit {digit}, {cell}")
        result[cell] = torch.stack(saved)
    return result


def corpus(data, n, local_n, split, seed, seen):
    groups = sample_strata(data, n, split, seed, seen)
    groups.update(local_cases(data, local_n, split, 5, torch.Generator().manual_seed(seed + 1), seen))
    operands = torch.cat(list(groups.values()))
    d, e = operands.unbind(-1)
    truth, propagation, _ = targets(data, operands)
    dependence = truth != data.by_position(data.labels(d, e, "nocarry"))
    return {
        "tokens": data.tokens(d, e),
        "operands": operands.numpy().astype(np.uint8),
        "truth": truth.numpy().astype(np.uint8),
        "prop": propagation.numpy(),
        "dependent": dependence.numpy(),
        "category": np.concatenate([np.full(len(x), i, np.uint8) for i, x in enumerate(groups.values())]),
    }


def masks(case):
    category = case["category"]
    out = {key: category == i for i, key in enumerate(NAMES)}
    out["carry"] = (category >= 1) & (category < len(STRATA))
    out["local"] = category >= len(STRATA)
    return out
