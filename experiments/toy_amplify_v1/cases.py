"""Fresh stratified native arithmetic inputs for the fixed amplification study."""

from __future__ import annotations

from itertools import product

import torch

from experiments.toy_completion_v1.cases import case_id

STRATA = ("no_carry", "one_step", "one_hop", "two_hop", "three_hop", "four_hop", "mixed")
PAIR_POOLS = tuple(
    torch.tensor(
        [
            (a, b)
            for a, b in product(range(10), repeat=2)
            if (0 if a + b < 9 else 1 if a + b == 9 else 2) == state
        ]
    )
    for state in range(3)
)


def classify(states):
    active = live = longest = 0
    mixed = False
    for state in states:
        if state == 0:
            mixed |= bool(active)
        live = live + 1 if active and state == 1 else 0
        longest = max(longest, live)
        active = int(state == 2 or (active and state == 1))
    category = STRATA[longest + 1] if 2 in states else STRATA[0]
    return category, mixed


def sample_strata(data, n, split, seed, seen):
    all_states = list(product(range(3), repeat=5))
    types = [classify(p) for p in all_states]
    generator = torch.Generator().manual_seed(seed)
    result = {}
    for name in STRATA:
        states = torch.tensor(
            [
                p
                for p, t in zip(all_states, types, strict=True)
                if (t[1] if name == "mixed" else t[0] == name)
            ]
        )
        weights = torch.tensor([45.0, 10.0, 45.0], dtype=torch.float64)[states].prod(1)
        pairs = []
        for _ in range(128):
            choices = torch.multinomial(
                weights, max(1024, n * 8), replacement=True, generator=generator
            )
            chosen = states[choices]
            operands = torch.empty((len(choices), 5, 2), dtype=torch.long)
            for idx, pool in enumerate(PAIR_POOLS):
                active = chosen == idx
                operands[active] = pool[
                    torch.randint(len(pool), (int(active.sum()),), generator=generator)
                ]
            d, e = operands.unbind(-1)
            for i in data.in_split(d, e, split).nonzero(as_tuple=True)[0].tolist():
                key = case_id(d[i], e[i])
                if key in seen:
                    continue
                seen.add(key)
                pairs.append(operands[i])
                if len(pairs) == n:
                    break
            if len(pairs) == n:
                break
        if len(pairs) != n:
            raise RuntimeError(f"{split} {name} retained {len(pairs)}/{n} inputs")
        result[name] = torch.stack(pairs)
    return result


def targets(data, cases):
    d, e = cases.unbind(-1)
    labels = data.by_position(data.labels(d, e, "sum"))
    variables = data.variables(d, e)
    # Destination k+1 for an active propagated carry at digit k.
    propagation = torch.cat(
        [
            (variables["P"].bool() & variables["c"][:, 1:6].bool()).flip(1),
            torch.zeros((len(cases), 1), dtype=torch.bool),
        ],
        1,
    )
    # Independent endpoint annotation. The model sees only the original tokens.
    units = torch.cumprod(variables["P"][:, 1:].long(), 1).bool() & variables["c"][:, 2:3].bool()
    from_units = torch.cat([units.flip(1), torch.zeros((len(cases), 2), dtype=torch.bool)], 1)
    return labels, propagation, from_units
