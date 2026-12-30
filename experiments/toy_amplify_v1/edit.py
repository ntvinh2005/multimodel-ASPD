"""Live native-write amplification and label-free matched direction controls."""

from __future__ import annotations

from collections import defaultdict

import torch


def physical_slots(nodes):
    result = defaultdict(list)
    for layer, matrix, feature, token in nodes:
        ids = result[layer, matrix, token]
        if feature not in ids:
            ids.append(feature)
    return dict(result)


def factors(tap, comps, nodes):
    result = defaultdict(list)
    for (layer, matrix, token), ids in physical_slots(nodes).items():
        key = f"{tap.n}|{layer}|{matrix}"
        result[layer, matrix].append(
            (
                token,
                tap.site_of[matrix],
                ids,
                comps.V[key][ids].detach(),
                comps.unit_u(key)[ids].detach(),
            )
        )
    return dict(result)


def native_write(x, gate, v, u):
    return ((x.float() @ v.T) * gate) @ u


def gate_matched(nodes, candidate, frequency, tap, seed):
    """Draw uniformly among the nearest four unused activation-rate matches."""
    generator = torch.Generator().manual_seed(seed)
    banned = physical_slots(nodes + candidate)
    matched, receipt = [], []
    for (layer, matrix, token), ids in physical_slots(nodes).items():
        rate = frequency[tap.site_of[matrix], token]
        unseen = torch.ones(len(rate), dtype=torch.bool)
        unseen[banned[layer, matrix, token]] = False
        for i in sorted(ids, key=lambda z: (-float(rate[z]), z)):
            distance = (rate - rate[i]).abs().masked_fill(~unseen, torch.inf)
            near = torch.argsort(distance, stable=True)[:4]
            if not torch.isfinite(distance[near]).any():
                raise ValueError("No matched random slot remains")
            available = near[torch.isfinite(distance[near])]
            j = int(available[torch.randint(len(available), (1,), generator=generator)])
            unseen[j] = False
            matched.append([layer, matrix, j, token])
            receipt.append(
                dict(
                    shared=[layer, matrix, i, token],
                    random=[layer, matrix, j, token],
                    shared_rate=float(rate[i]),
                    random_rate=float(rate[j]),
                )
            )
    return matched, receipt


def apply(tap, tokens, clean_gates, selections, alpha, *, budgets=None):
    """Apply (alpha-1) times the live selected write at each physical slot.

    Paired direction controls may receive an exogenous norm target for that
    slot. The control never receives a label, donor, or desired logit.
    """
    measured = {}

    def edit(matrix, x, y):
        if alpha == 1 or matrix not in selections:
            return None
        revised = y.clone()
        for slot, site, ids, v, u in selections[matrix]:
            key = (*matrix, slot)
            update = (alpha - 1) * native_write(x[:, slot], clean_gates[site, slot][:, ids], v, u)
            if budgets is not None:
                length = update.norm(dim=-1)
                scale = torch.where(length > 1e-10, budgets[key] / length.clamp_min(1e-10), 0)
                update *= scale[:, None]
            cast = update.to(y.dtype)
            revised[:, slot] += cast
            measured[key] = (revised[:, slot].float() - y[:, slot].float()).norm(dim=-1)
        return revised

    logits, _, _ = tap.run(tokens, edit=edit)
    return logits, measured


def candidate_budget(tap, tokens, gate, selection, shared):
    """Allocate the shared norm across candidate slots by clean native energy."""
    _, _, xy = tap.run(tokens, want_xy=True)
    weights = {}
    for matrix, slots in selection.items():
        native = xy[matrix][0].reshape(*tokens.shape, -1)
        for pos, site, ids, v, u in slots:
            weights[*matrix, pos] = native_write(
                native[:, pos], gate[site, pos][:, ids], v, u
            ).norm(dim=1)
    target = torch.stack(list(shared.values())).square().sum(0).sqrt()
    denom = torch.stack(list(weights.values())).square().sum(0).sqrt()
    return {
        k: torch.where(denom > 1e-10, target * v / denom.clamp_min(1e-10), 0)
        for k, v in weights.items()
    }
