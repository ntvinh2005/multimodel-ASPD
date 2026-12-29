"""Matched arithmetic counterfactuals in the original nat_v1 splits."""
from __future__ import annotations

import torch

from experiments.toy_completion_v1.cases import case_id

# Each name identifies one answer digit, one chain length and one pair of off states.
CONTEXTS = {
    "local": (5, 0),
    "conditional": (5, 1),
    "two": (6, 2),
    "three": (5, 3),
    "four": (6, 4),
}


def candidates(data, rng, n, digit, chain, off, split):
    d = torch.randint(0, 10, (n, 5), generator=rng)
    e = torch.randint(0, 10, (n, 5), generator=rng)
    origin = digit - chain - 2
    last = digit - 2
    if origin:
        d[:, origin - 1].clamp_max_(8)
        e[:, origin - 1] %= 9 - d[:, origin - 1]
    e[:, origin + 1:last + 1] = 9 - d[:, origin + 1:last + 1]
    if chain >= 3:
        # Near-threshold starts with room for a same-class edit in the opposite direction.
        delta = torch.randint(1, 5, (n,), generator=rng)
        magnitude = torch.randint(0, 4, (n,), generator=rng) % delta
        bit = torch.randint(0, 2, (n,), generator=rng)
        e[:, origin] = 9 + bit - d[:, origin] + (2 * bit - 1) * magnitude
        breaker = torch.randint(origin + 1, last + 1, (n,), generator=rng)
        change_d = torch.randint(0, 2, (n,), generator=rng).bool()
    else:
        delta = torch.ones(n, dtype=torch.long)
        bit = torch.randint(0, 2, (n,), generator=rng)
        d[:, origin] = torch.randint(2, 9, (n,), generator=rng)
        e[:, origin] = 9 + bit - d[:, origin]
        breaker = torch.full((n,), last)
        change_d = torch.full((n,), chain == 0)
        if chain:
            d[:, last] = torch.randint(1, 9, (n,), generator=rng)
            e[:, last] = 9 - d[:, last]
    c, s = e.clone(), e.clone()
    c[:, origin] += (1 - 2 * bit) * delta
    s[:, origin] -= (1 - 2 * bit) * delta
    shift = (off - 9) if chain else torch.full_like(bit, 8 if off == 8 else 11) - (9 + bit)
    ids = torch.arange(n)
    bd = d.clone()
    bd[ids, breaker] += shift * change_d
    blocked = [v.clone() for v in (e, c, s)]
    for v in blocked:
        v[ids, breaker] += shift * (~change_d)
    operands = (d, e, c, s, bd, *blocked)
    keep = torch.stack([(x >= 0).all(1) & (x <= 9).all(1) for x in operands]).all(0)
    for operand, v in [(d, x) for x in (e, c, s)] + [(bd, x) for x in blocked]:
        keep &= data.in_split(operand, v, split)
    return operands, bit, breaker, change_d, delta, keep


def make_case(data, count, digit, chain, off, split, seed, excluded):
    if not 0 <= digit - chain - 2 <= digit - 2 < 5 or off not in (8, 10) or count % 2:
        raise ValueError("invalid carry context")
    rng = torch.Generator().manual_seed(seed)
    seen = set(excluded)
    accepted = [0, 0]
    rows = []
    keys = ("D", "ER", "EC", "ES", "BD", "OR", "OC", "OS")
    for _ in range(1500):
        values, bit, breaker, change_d, delta, keep = candidates(data, rng, 32768, digit, chain, off, split)
        for i in keep.nonzero().flatten().tolist():
            direction = int(bit[i])
            if accepted[direction] == count // 2:
                continue
            d, e, c, s, bd, r, f, h = (x[i] for x in values)
            ids = [case_id(a, z) for a, z in ((d, e), (d, c), (d, s), (bd, r), (bd, f), (bd, h))]
            if seen.intersection(ids):
                continue
            seen.update(ids)
            rows.append((tuple(x[i] for x in values), direction, ids, int(breaker[i]), bool(change_d[i]), int(delta[i])))
            accepted[direction] += 1
            if len(rows) == count:
                out = {key: torch.stack([row[0][j] for row in rows]) for j, key in enumerate(keys)}
                bits = torch.tensor([row[1] for row in rows])
                for operand, names, expected in (
                    ("D", ("ER", "EC", "ES"), (bits, 1 - bits, bits)),
                    ("BD", ("OR", "OC", "OS"), (torch.full_like(bits, int(off == 10)),) * 3),
                ):
                    for name, target in zip(names, expected, strict=True):
                        actual = data.variables(out[operand], out[name])["c"][:, digit]
                        if not torch.equal(actual, target):
                            raise AssertionError(f"carry truth table mismatch in {name}")
                return dict(**out, recipient_bit=bits, input_ids=[r[2] for r in rows], digit=digit, chain=chain,
                            off_sum=off, blocker_position=[r[3] + 1 for r in rows], blocker_on_d=[r[4] for r in rows],
                            sender_step=[r[5] for r in rows])
    raise RuntimeError(f"matched support exhausted for {digit}/{chain}/{off}: {accepted}")
