"""Four-transit arithmetic factorials with operand and same-state shams."""
from __future__ import annotations

import torch

from experiments.toy_completion_v1.cases import case_id

CELLS = tuple(f"c{carry}s{state}" for carry in (0, 1) for state in (8, 9, 10))
SHAMS = ("identity0", "identity1", "sum0", "sum1", "transit0", "transit1")


def choose_shams(data, d, e, digit, split, seen, rng):
    """Sample optional independent same-class donors for the two pass cells."""
    chosen = {}
    for bit in (0, 1):
        base_d, base_e = d[bit, 1], e[bit, 1]
        candidates = {}
        for name, position in (("identity", 0), ("sum", 0), ("transit", digit - 1)):
            candidates[name] = []
            order = torch.randperm(10, generator=rng).tolist()
            for a in order:
                for b in order:
                    if a == int(base_d[position]) and b == int(base_e[position]):
                        continue
                    original = int(base_d[position] + base_e[position])
                    if name == "sum":
                        if (a + b >= 10) != bool(bit) or not 0 < abs(a + b - original) <= 2:
                            continue
                        if a != base_d[position] and b != base_e[position]:
                            continue
                    elif a + b != original:
                        continue
                    candidates[name].append((a, b))
        for name, position in (("identity", 0), ("sum", 0), ("transit", digit - 1)):
            options = candidates[name]
            if not options:
                return None
            ds = base_d.repeat(len(options), 1)
            es = base_e.repeat(len(options), 1)
            ds[:, position], es[:, position] = torch.tensor(options).T
            for idx in data.in_split(ds, es, split).nonzero().flatten().tolist():
                key = case_id(ds[idx], es[idx])
                if key not in seen and all(old[2] != key for old in chosen.values()):
                    chosen[f"{name}{bit}"] = (ds[idx], es[idx], key)
                    break
            else:
                return None
    return chosen


def cubes(data, count, digit, split, seed, excluded, *, shams):
    """All six core cells stay in one split. Both carry-edit operands are balanced."""
    if digit not in (2, 3, 4, 5) or count < 2 or count % 2:
        raise ValueError("expected an even count and a four-hop transit digit")
    generator = torch.Generator().manual_seed(seed)
    sham_rng = torch.Generator().manual_seed(seed + 17819)
    seen = set(excluded)
    accepted = [0, 0]
    rows = []
    transit = digit - 1
    for _ in range(1700):
        n = 32768
        base = torch.randint(0, 10, (n, 5), generator=generator)
        fixed = torch.randint(0, 10, (n,), generator=generator)
        e = 9 - base
        delta = torch.randint(1, 6, (n,), generator=generator)
        below = torch.randint(0, 5, (n,), generator=generator) % delta
        source_low = 9 - below - fixed
        source_high = source_low + delta
        change_d = torch.randint(0, 2, (n,), generator=generator).bool()
        # The sum changes by one. Either operand can supply it, or a
        # compensating pair edit can change both identities.
        mode = torch.randint(0, 3, (n, 2), generator=generator)
        compensating = torch.randint(1, 4, (n, 2), generator=generator)
        ds = base[:, None, None].repeat(1, 2, 3, 1)
        es = e[:, None, None].repeat(1, 2, 3, 1)
        for bit, value in enumerate((source_low, source_high)):
            ds[:, bit, :, 0] = torch.where(change_d, value, fixed)[:, None]
            es[:, bit, :, 0] = torch.where(change_d, fixed, value)[:, None]
        for index, sign in ((0, -1), (2, 1)):
            side = mode[:, index // 2]
            d_change = torch.where(side == 2, -sign * compensating[:, index // 2], sign * side)
            ds[:, :, index, transit] += d_change[:, None]
            es[:, :, index, transit] += (sign - d_change)[:, None]
        valid = ((ds >= 0) & (ds < 10) & (es >= 0) & (es < 10)).all((1, 2, 3))
        valid &= data.in_split(ds.reshape(-1, 5), es.reshape(-1, 5), split).view(n, 2, 3).all((1, 2))
        for i in valid.nonzero().flatten().tolist():
            orientation = int(change_d[i])
            if accepted[orientation] == count // 2:
                continue
            drow, erow = ds[i], es[i]
            ids = [case_id(d, x) for d, x in zip(drow.reshape(6, 5), erow.reshape(6, 5), strict=True)]
            if set(ids) & seen:
                continue
            aux = choose_shams(data, drow, erow, digit, split, seen | set(ids), sham_rng) if shams else {}
            if aux is None:
                continue
            ids.extend(aux[key][2] for key in SHAMS if key in aux)
            rows.append((drow, erow, orientation, ids, aux, mode[i]))
            seen.update(ids)
            accepted[orientation] += 1
            if len(rows) != count:
                continue
            D, E = (torch.stack([r[j] for r in rows]) for j in (0, 1))
            cells = {key: (D[:, j // 3, j % 3], E[:, j // 3, j % 3]) for j, key in enumerate(CELLS)}
            for j, key in enumerate(CELLS):
                d, x = cells[key]
                expected = (0, j // 3, 1)[j % 3]
                assert (data.labels(d, x, "sum")[:, 6] == expected).all()
            if shams:
                cells.update({k: tuple(torch.stack([r[4][k][j] for r in rows]) for j in (0, 1)) for k in SHAMS})
            return dict(cells=cells, input_ids=[r[3] for r in rows], digit=digit,
                        source_changed_d=torch.tensor([r[2] for r in rows]),
                        transit_edit_mode=torch.stack([r[5] for r in rows]))
    raise RuntimeError(f"digit {digit}: could not fill split {split}; accepted {accepted}")
