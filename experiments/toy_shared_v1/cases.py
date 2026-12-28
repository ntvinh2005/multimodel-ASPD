"""Direction-balanced digit edits for the existing five-digit addition task."""
from __future__ import annotations

import torch

from experiments.toy_completion_v1.cases import case_id


def make_pairs(data, count, digit, chain, off, split, seed, excluded):
    """Same ±1 source edits on both transit states, with a same-class sham."""
    rng = torch.Generator().manual_seed(seed)
    sender = digit - 2 - chain  # zero-based least significant first
    transit = digit - 2
    accepted = [0, 0]
    seen = set(excluded)
    rows = []
    if not 0 <= sender < transit < 5 or off not in (8, 10) or count % 2:
        raise ValueError("invalid factorial context")
    for _ in range(400):
        n = 32768
        d = torch.randint(0, 10, (n, 5), generator=rng)
        e = torch.randint(0, 10, (n, 5), generator=rng)
        d[:, sender] = torch.randint(2, 9, (n,), generator=rng)
        d[:, transit] = torch.randint(1, 9, (n,), generator=rng)
        if sender:
            d[:, sender - 1].clamp_max_(8)
            e[:, sender - 1] %= 9 - d[:, sender - 1]
        e[:, sender + 1:transit + 1] = 9 - d[:, sender + 1:transit + 1]
        r = torch.randint(0, 2, (n,), generator=rng)
        e[:, sender] = 9 - d[:, sender] + r
        c, s = e.clone(), e.clone()
        c[:, sender] += 1 - 2 * r
        s[:, sender] -= 1 - 2 * r
        blocked = [z.clone() for z in (e, c, s)]
        for z in blocked:
            z[:, transit] += off - 9
        legs = (e, c, s, *blocked)
        mask = torch.stack([data.in_split(d, z, split) for z in legs]).all(0)
        for i in mask.nonzero().flatten().tolist():
            direction = int(r[i])
            if accepted[direction] == count // 2:
                continue
            ids = [case_id(d[i], z[i]) for z in legs]
            if seen.intersection(ids):
                continue
            seen.update(ids)
            rows.append((d[i], *(z[i] for z in legs), direction, ids))
            accepted[direction] += 1
            if len(rows) == count:
                keys = ("D", "ER", "EC", "ES", "OR", "OC", "OS")
                out = {key: torch.stack([row[j] for row in rows]) for j, key in enumerate(keys)}
                bits = torch.tensor([row[-2] for row in rows])
                for j, key in enumerate(keys[1:]):
                    actual = data.variables(out["D"], out[key])["c"][:, digit]
                    expect = (1 - bits if j == 1 else bits) if j < 3 else torch.full_like(bits, int(off == 10))
                    if not torch.equal(actual, expect):
                        raise AssertionError("carry truth table mismatch")
                out["input_ids"] = [row[-1] for row in rows]
                out["recipient_bit"] = bits
                out["digit"], out["chain"], out["off_sum"] = digit, chain, off
                return out
    raise RuntimeError(f"could not match {count} cases at digit {digit}, chain {chain}, off {off}: {accepted}")
