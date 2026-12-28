"""Finite coefficient interventions in the native model with fixed recipient gates."""
from __future__ import annotations

from collections import defaultdict

import torch

from experiments.toy_completion_v1.cases import archived_triples, case_id


def paired_cases(code, data, count, digit, chain, split, seed, excluded):
    """Keep the original flip and sham. Kill the last transit pair in the paired arm."""
    make = archived_triples(code, data)
    gen = torch.Generator().manual_seed(seed)
    seen = set(excluded)
    rows = []
    # For one step, a distal flip behind a killing pair is the negative context.
    # The same source edit and exactly matched blocked arm apply at chain >=1.
    source_chain = max(1, chain)
    for attempt in range(2000):
        d, r, c, s, _ = make(1024 if attempt < 400 else 4096, digit, source_chain, split, gen)
        last = digit - 2
        # Borrow a unit from the E operand if possible, otherwise from D.
        mask = r[:, last] > 0
        bd = d.clone()
        bd[~mask, last] -= 1
        blocked = [v.clone() for v in (r, c, s)]
        for v in blocked:
            v[mask, last] -= 1
        keep = torch.stack([data.in_split(bd, v, split) for v in blocked]).all(0)
        keep &= data.in_split(d, c, split) & data.in_split(d, s, split)
        for i in keep.nonzero().flatten().tolist():
            values = [d[i], r[i], c[i], s[i], bd[i], *(v[i] for v in blocked)]
            ids = [case_id(values[0], e) for e in values[1:4]]
            ids += [case_id(values[4], e) for e in values[5:]]
            if len(set(ids)) != 6 or seen.intersection(ids):
                continue
            rows.append((values, ids))
            seen.update(ids)
            if len(rows) == count:
                keys = ("D", "ER", "EC", "ES", "BD", "BR", "BC", "BS")
                out = {key: torch.stack([row[0][j] for row in rows]) for j, key in enumerate(keys)}
                out["input_ids"] = [row[1] for row in rows]
                return out
    raise RuntimeError("could not sample disjoint matched triples in the requested split")


def contexts(code, data, count, digit, chain, split, seed, excluded):
    from experiments.toy_completion_v1.cases import matched_cases

    paired = paired_cases(code, data, count, digit, chain, split, seed, excluded)
    propagating = {k: paired[k] for k in ("D", "ER", "EC", "ES")}
    blocked = dict(D=paired["BD"], ER=paired["BR"], EC=paired["BC"], ES=paired["BS"])
    ids = paired["input_ids"]
    if chain == 0:
        step = matched_cases(code, data, count, digit, 0, split, seed + 10000,
                             excluded_ids=excluded.union(i for row in ids for i in row))
        propagating = {k: step[k] for k in ("D", "ER", "EC", "ES")}
        ids = [a + b for a, b in zip(ids, step["input_ids"], strict=True)]
    y = data.labels(propagating["D"], propagating["ER"], "sum")[:, digit]
    changed = data.labels(propagating["D"], propagating["EC"], "sum")[:, digit]
    sham = data.labels(propagating["D"], propagating["ES"], "sum")[:, digit]
    assert (y != changed).all() and (y == sham).all()
    by = data.labels(blocked["D"], blocked["ER"], "sum")[:, digit]
    for key in ("EC", "ES"):
        assert torch.equal(by, data.labels(blocked["D"], blocked[key], "sum")[:, digit])
    # For the blocked arm keep the same *direction* of the hypothetical carry flip.
    hypothetical = (by + changed - y) % 10
    return (propagating, y, changed), (blocked, by, hypothetical), ids


def by_matrix(nodes):
    grouped = defaultdict(list)
    for layer, matrix, feature in nodes:
        grouped[layer, matrix].append(feature)
    return grouped


class Arm:
    """Cache clean case states. Hook edits recompute every downstream native read."""

    def __init__(self, tap, comps, token_sets, gates, q, answer, alternative):
        self.tap, self.comps, self.q = tap, comps, q
        self.tokens, self.gates = token_sets, gates
        device = token_sets["ER"].device
        self.answer, self.alternative = answer.to(device), alternative.to(device)
        self.rows = torch.arange(len(answer), device=device)
        self.clean = {}
        self.inputs = {}
        self.reads = {}
        self.factors = {}
        for label, tokens in token_sets.items():
            logits, _, xy = tap.run(tokens, want_xy=True)
            self.clean[label] = logits
            self.inputs[label] = {matrix: x.reshape(*tokens.shape, -1) for matrix, (x, _) in xy.items()}
        for matrix in self.inputs["ER"]:
            key = f"{tap.n}|{matrix[0]}|{matrix[1]}"
            self.factors[matrix] = comps.V[key].detach(), comps.unit_u(key).detach()

    def get_reads(self, matrix, label):
        key = matrix, label
        if key not in self.reads:
            self.reads[key] = self.inputs[label][matrix].float() @ self.factors[matrix][0].T
        return self.reads[key]

    def score(self, logits):
        q = logits[self.rows, self.q].float()
        return (q[self.rows, self.answer] - q[self.rows, self.alternative]).cpu().numpy()

    def target_coeff(self, matrix, ids, mode, label):
        site = self.tap.site_of[matrix[1]]
        gate_r = self.gates["ER"][site][..., ids]
        if mode == "ablate":
            return 0.
        if mode == "native":
            return self.get_reads(matrix, label)[..., ids] * gate_r
        if mode == "gate":
            return self.get_reads(matrix, "ER")[..., ids] * self.gates[label][site][..., ids]
        if mode == "full":
            return self.get_reads(matrix, label)[..., ids] * self.gates[label][site][..., ids]
        raise ValueError(mode)

    def edited(self, nodes, mode, label="ER", *, forced_support=None, sized_to=None,
               downstream=(), restore_direction=None):
        selected, restore = by_matrix(nodes), by_matrix(downstream)
        forced_support = by_matrix(forced_support or ())
        sized_to = by_matrix(sized_to or ())
        plan = {}
        for matrix, ids in selected.items():
            site = self.tap.site_of[matrix[1]]
            v, u = self.factors[matrix]
            support = self.gates["ER"][site][..., forced_support.get(matrix, ids)]
            if matrix in forced_support and mode == "native":
                target = self.get_reads(matrix, label)[..., ids] * support
            else:
                target = self.target_coeff(matrix, ids, mode, label)
            plan[matrix] = (v[ids], u[ids], support, target)

        def change(matrix, x, entry):
            v, u, gate, target = entry
            return (target - (x.float() @ v.T) * gate) @ u

        def edit(matrix, x, output):
            delta = None
            if matrix in plan:
                delta = change(matrix, x, plan[matrix])
                if matrix in sized_to:
                    ids = sized_to[matrix]
                    site = self.tap.site_of[matrix[1]]
                    v, u = self.factors[matrix]
                    t = self.target_coeff(matrix, ids, mode, label)
                    target = change(matrix, x, (v[ids], u[ids], self.gates["ER"][site][..., ids], t))
                    norm = delta.norm(dim=-1, keepdim=True)
                    direction = torch.where(norm > 1e-10, delta / norm.clamp_min(1e-10), plan[matrix][1][0])
                    delta = direction * target.norm(dim=-1, keepdim=True)
            if matrix in restore:
                ids = restore[matrix]
                site = self.tap.site_of[matrix[1]]
                v, u = self.factors[matrix]
                restoration = change(matrix, x, (v[ids], u[ids], self.gates["ER"][site][..., ids],
                                                 self.target_coeff(matrix, ids, "native", "ER")))
                if restore_direction is not None:
                    restoration = restoration.norm(dim=-1, keepdim=True) * restore_direction[matrix]
                delta = restoration if delta is None else delta + restoration
            if delta is not None:
                return output + delta.to(output.dtype)
            return None

        if not nodes and not downstream:
            return self.clean["ER"]
        return self.tap.run(self.tokens["ER"], edit=edit)[0]

    def transfer(self, nodes, mode="native", **kwargs):
        return (self.score(self.edited(nodes, mode, "ES", **kwargs)) -
                self.score(self.edited(nodes, mode, "EC", **kwargs)))

    def measures(self, nodes, *, gate_diagnostics=False, **kwargs):
        base = self.clean["ER"]
        edited = self.edited(nodes, "ablate", **kwargs)
        score = self.score(base)
        actual = (base[:, self.q, :10].argmax(1) == self.answer).float()
        after = (edited[:, self.q, :10].argmax(1) == self.answer).float()
        result = dict(read=self.transfer(nodes, **kwargs), removal=score - self.score(edited),
                      accuracy_loss=(actual - after).cpu().numpy())
        if gate_diagnostics:
            result["gate_only"] = self.transfer(nodes, "gate")
            result["full_donor"] = self.transfer(nodes, "full")
            result["gate_read_interaction"] = result["full_donor"] - result["read"] - result["gate_only"]
        return result
