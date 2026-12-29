"""Held-out generate controls and matched multi-position counterfactuals."""

from __future__ import annotations

import torch

from experiments.toy_completion_v1.cases import case_id

MOTIFS = (
    (2, 3, 8, 8),
    (4, 5, 8, 8),
    (2, 4, 8, 10),
    (2, 4, 10, 8),
    (3, 5, 8, 10),
    (3, 5, 10, 8),
    (2, 5, 10, 10),
)
GLOBAL_CELLS = ("ER", "EC", "X", "Y", "XY", "XYC")


def add_generation_controls(data, case, split, seen, seed):
    """Attach distinct same-sum and same-generate-class donors where available."""
    rng = torch.Generator().manual_seed(seed)
    seen = set(seen) | {i for row in case["input_ids"] for i in row}
    j = case["digit"] - 1
    d, e = case["cells"]["c0s10"]
    for tag, targets in (("gen_identity", (10,)), ("gen_high", (11, 12))):
        left, right, available, labels = [], [], [], []
        for n, (dr, er) in enumerate(zip(d, e, strict=True)):
            operands = [
                (u, v)
                for u in range(10)
                for v in range(10)
                if u + v in targets and (u, v) != (int(dr[j]), int(er[j]))
            ]
            if tag == "gen_high":
                operands = [(u, v) for u, v in operands if u == int(dr[j]) or v == int(er[j])]
            if not operands:
                left.append(dr)
                right.append(er)
                available.append(False)
                labels.append(10)
                continue
            dd, ee = dr.repeat(len(operands), 1), er.repeat(len(operands), 1)
            dd[:, j], ee[:, j] = torch.tensor(operands).T
            valid = data.in_split(dd, ee, split)
            for i in torch.randperm(len(operands), generator=rng).tolist():
                if not valid[i]:
                    continue
                key = case_id(dd[i], ee[i])
                if key in seen:
                    continue
                left.append(dd[i])
                right.append(ee[i])
                available.append(True)
                labels.append(sum(operands[i]))
                case["input_ids"][n].append(key)
                seen.add(key)
                break
            else:
                left.append(dr)
                right.append(er)
                available.append(False)
                labels.append(10)
        case["cells"][tag] = (torch.stack(left), torch.stack(right))
        case[tag + "_available"] = torch.tensor(available)
        case[tag + "_sum"] = torch.tensor(labels)
        assert data.labels(*case["cells"][tag], "sum")[:, 6].eq(1).all()
    return case


def blocked(operands, digit, off, rng):
    d, e = (x.clone() for x in operands)
    j = digit - 1
    shift = off - 9
    mode = torch.randint(0, 3, (len(d),), generator=rng)
    compensating = torch.randint(1, 4, (len(d),), generator=rng)
    delta = torch.where(mode == 2, -shift * compensating, shift * mode)
    d[:, j] += delta
    e[:, j] += shift - delta
    return d, e


def multi_cases(data, motif, count, seed, excluded, split="confirmation"):
    """Hold both operand contexts and paired source/transit interventions fixed."""
    i, j, off_i, off_j = motif
    rng = torch.Generator().manual_seed(seed)
    seen = set(excluded)
    rows, accepted = [], [0, 0]
    for _ in range(1200):
        d = torch.randint(0, 10, (32768, 5), generator=rng)
        e = 9 - d
        magnitude = torch.randint(1, 6, (len(d),), generator=rng)
        offset = torch.randint(0, 5, (len(d),), generator=rng) % magnitude
        bit = torch.randint(0, 2, (len(d),), generator=rng)
        e[:, 0] = 9 + bit + (2 * bit - 1) * offset - d[:, 0]
        changed = e.clone()
        changed[:, 0] += (1 - 2 * bit) * magnitude
        first = blocked((d, e), i, off_i, rng)
        second = blocked((d, e), j, off_j, rng)
        joint = tuple(x + y - z for x, y, z in zip(first, second, (d, e), strict=True))
        divergent = joint[1].clone()
        divergent[:, 0] = changed[:, 0]
        legs = ((d, e), (d, changed), first, second, joint, (joint[0], divergent))
        keep = torch.ones(len(d), dtype=torch.bool)
        for a, b in legs:
            keep &= ((a >= 0) & (a < 10) & (b >= 0) & (b < 10)).all(1)
            keep &= data.in_split(a, b, split)
        for k in keep.nonzero().flatten().tolist():
            direction = int(bit[k])
            if accepted[direction] == count // 2:
                continue
            raw = tuple((a[k], b[k]) for a, b in legs)
            ids = [case_id(a, b) for a, b in raw]
            if seen.intersection(ids):
                continue
            seen.update(ids)
            rows.append((raw, direction, ids))
            accepted[direction] += 1
            if len(rows) == count:
                cells = {
                    key: tuple(torch.stack([r[0][n][s] for r in rows]) for s in (0, 1))
                    for n, key in enumerate(GLOBAL_CELLS)
                }
                bits = torch.tensor([r[1] for r in rows])
                answers = [
                    bits,
                    1 - bits,
                    torch.full_like(bits, int(off_i == 10)),
                    torch.full_like(bits, int(off_j == 10)),
                    torch.full_like(bits, int(off_j == 10)),
                    torch.full_like(bits, int(off_j == 10)),
                ]
                for k, expected in zip(GLOBAL_CELLS, answers, strict=True):
                    assert torch.equal(data.labels(*cells[k], "sum")[:, 6], expected)
                return dict(
                    cells=cells, bit=bits, input_ids=[r[2] for r in rows], motif=list(motif)
                )
    raise RuntimeError(f"Cannot match multi-position motif {motif}: {accepted}")
