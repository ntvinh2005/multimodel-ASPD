"""Sample matched all-nine recipients and split-valid donors for 2 × 3⁴ contexts."""

from __future__ import annotations

from itertools import product

import torch

from experiments.toy_completion_v1.cases import case_id


def carry(bit, states):
    for value in states:
        bit = bit if value == 9 else int(value == 10)
    return bit


def configurations():
    return list(product((0, 1), product((8, 9, 10), repeat=4)))


def donor_pool(data, d, e, position, total, split, rng):
    pairs = torch.arange(total - 9 if total > 9 else 0, min(total, 9) + 1)
    left, right = d[:, None].repeat(1, len(pairs), 1), e[:, None].repeat(1, len(pairs), 1)
    left[:, :, position] = pairs
    right[:, :, position] = total - pairs
    valid = data.in_split(left.flatten(0, 1), right.flatten(0, 1), split).view(len(d), -1)
    distance = (left[:, :, position] - d[:, position, None]).abs() + (
        right[:, :, position] - e[:, position, None]
    ).abs()
    chosen = (
        (2 * distance + torch.rand(valid.shape, generator=rng))
        .masked_fill(~valid, torch.inf)
        .argmin(1)
    )
    return left[torch.arange(len(d)), chosen], right[torch.arange(len(d)), chosen], valid.any(1)


def sample(data, bit, states, size, split, seed, excluded):
    """Keep each operand change independent and both joint source arms true inputs."""
    rng = torch.Generator().manual_seed(seed)
    accepted = []
    seen = set(excluded)
    for _ in range(256):
        n = 8192
        d = torch.randint(0, 10, (n, 5), generator=rng)
        e = 9 - d
        step = torch.randint(1, 6, (n,), generator=rng)
        lower = 9 - torch.randint(0, 5, (n,), generator=rng) % step
        # Use the same positional units flip across all donors, balancing roles by random operand.
        changed_d = torch.rand(n, generator=rng) < 0.5
        changed_sum = lower + bit * step
        from_sum = lower + (1 - bit) * step
        fixed = torch.randint(0, 10, (n,), generator=rng)
        d[:, 0] = torch.where(changed_d, from_sum - fixed, fixed)
        e[:, 0] = torch.where(changed_d, fixed, from_sum - fixed)
        dc, ec = d.clone(), e.clone()
        dc[:, 0] = torch.where(changed_d, changed_sum - fixed, fixed)
        ec[:, 0] = torch.where(changed_d, fixed, changed_sum - fixed)
        keep = (
            (d >= 0)
            & (d <= 9)
            & (e >= 0)
            & (e <= 9)
            & (dc >= 0)
            & (dc <= 9)
            & (ec >= 0)
            & (ec <= 9)
        ).all(1)
        keep &= data.in_split(d, e, split) & data.in_split(dc, ec, split)
        if not keep.any():
            continue
        d, e, dc, ec, changed_d = (x[keep] for x in (d, e, dc, ec, changed_d))
        joint_d, joint_e = d.clone(), e.clone()
        valid = torch.ones(len(d), dtype=torch.bool)
        bank = {"ER": (d, e), "EC": (dc, ec)}
        for position, state in enumerate(states, 1):
            if state == 9:
                continue
            x, y, has_pair = donor_pool(data, d, e, position, state, split, rng)
            bank[f"T{position + 1}"] = (x, y)
            joint_d[:, position], joint_e[:, position] = x[:, position], y[:, position]
            valid &= has_pair
        flipped_d, flipped_e = joint_d.clone(), joint_e.clone()
        flipped_d[:, 0], flipped_e[:, 0] = dc[:, 0], ec[:, 0]
        bank["J0"], bank["J1"] = (joint_d, joint_e), (flipped_d, flipped_e)
        valid &= data.in_split(joint_d, joint_e, split) & data.in_split(flipped_d, flipped_e, split)
        for j in valid.nonzero().flatten().tolist():
            values = {key: (x[j], y[j]) for key, (x, y) in bank.items()}
            ids = sorted({case_id(*pair) for pair in values.values()})
            if seen.intersection(ids):
                continue
            seen.update(ids)
            accepted.append((values, ids, changed_d[j]))
            if len(accepted) == size:
                cells = {
                    key: tuple(torch.stack([row[0][key][i] for row in accepted]) for i in (0, 1))
                    for key in bank
                }
                for label, value in (("J0", 1 - bit), ("J1", bit)):
                    assert data.labels(*cells[label], "sum")[:, 6].eq(carry(value, states)).all()
                return dict(
                    cells=cells,
                    input_ids=[row[1] for row in accepted],
                    states=states,
                    carry=bit,
                    source_changed_d=torch.stack([row[2] for row in accepted]),
                )
    raise RuntimeError(f"Global context {bit, states}: found {len(accepted)} of {size} tuples")


def contexts(rows, outputs):
    """Collapse per-example measurements without losing the logical cell results."""
    return [
        dict(
            carry=row["carry"],
            states=row["states"],
            target=carry(row["carry"], row["states"]),
            n=len(row["input_ids"]),
            exact={
                label: int((value[:, 1] == carry(row["carry"], row["states"])).sum())
                for label, value in outcome.items()
            },
        )
        for row, outcome in zip(rows, outputs, strict=True)
    ]
