"""Reuse the sealed pair, BatchTopK pool and physical rank-one operations."""
from contextlib import ExitStack
from functools import lru_cache

import torch

from design import CANDIDATES, SHARED
from interventions import UnavailableControl, choose_control
from scope import active_nodes


EXCLUDED = set(SHARED) | {node for group in CANDIDATES.values() for node in group}


def control_for(exp, site, target, at, absolute, active, x, key, swap, excluded):
    from component_circuit import make_patch, scale_alias, write_action

    own, read = exp.factors["finance"][site]
    donor, donor_read = exp.factors["base"][site]
    split = exp.cfg.components * 3 // 4
    candidates = [i for i in active if (site, i) not in excluded and (i < split) == (target < split)]
    ids = [target, *candidates]
    change = (read[ids] @ x)[:, None] * own[ids]
    if swap:
        change = (donor_read[ids] @ x)[:, None] * donor[ids] - change
    norms = dict(zip(ids, change.norm(dim=1).tolist(), strict=True))
    if norms[target] <= 1e-12:
        raise UnavailableControl("No positive target displacement at the active anchor")
    pick = choose_control([i for i in candidates if norms[i] > 1e-12], norms[target], norms,
                          f"{key}|{site}|{target}|{absolute}|{swap}")
    excluded.add((site, pick))
    actor = scale_alias("finance", site, pick, exp.factors)
    control_donor = scale_alias("base", site, pick, exp.factors) if swap else None
    old = scale_alias("finance", site, target, exp.factors)
    new = scale_alias("base", site, target, exp.factors) if swap else (torch.zeros_like(old[0]), old[1])

    def make(length):
        mask = torch.zeros(length, dtype=torch.bool, device=exp.device)
        mask[at] = True
        _, edit = make_patch(site, mask, actor, control_donor, (old, new))

        def checked(y):
            delta = edit(y)
            wanted = (write_action(y[at:at + 1], new) - write_action(y[at:at + 1], old)).norm()
            if not torch.isfinite(delta).all() or not torch.isclose(delta[at].norm(), wanted, atol=2e-6, rtol=2e-5):
                raise UnavailableControl("Matched displacement failed at the realized native input")
            return delta

        return site, checked

    return make, {"target": [site, target, absolute], "control": [site, pick, absolute],
                  "clean_target_norm": norms[target], "clean_unscaled_control_norm": norms[pick]}


class Planner:
    def __init__(self, exp, profiles):
        self.exp = exp
        self.sites = {site for profile in profiles for site, _ in CANDIDATES[profile]}
        self.sites.update(site for site, _ in SHARED)
        self.capture = lru_cache(maxsize=128)(self._capture)

    @torch.no_grad()
    def _capture(self, ids, tail):
        from behavior_probe import capture_scores, prefix_pool
        from component_circuit import fixed_prompt_support
        exp = self.exp
        if len(ids) >= exp.cfg.pool:
            raise ValueError("Realized prefix exceeds the existing fixed background pool")
        inputs = {}
        length = 1 if tail else len(ids)
        with ExitStack() as stack:
            for site in self.sites:
                def capture(_, args, name=site):
                    inputs[name] = args[0][0, -length:].detach().cpu()
                module = exp.models["finance"].get_submodule(site)
                stack.callback(module.register_forward_pre_hook(capture).remove)
            scores = capture_scores(exp.viewer, exp.readout, {m: prefix_pool(ids) for m in exp.models})
        if set(inputs) != self.sites or any(len(x) != length for x in inputs.values()):
            raise ValueError("Clean capture omitted a physical input")
        gates = {bank: fixed_prompt_support(exp.background[bank], score, exp.cfg)[-length:].cpu()
                 for bank, score in scores.items()}
        return gates, inputs

    def plan(self, candidates, operation, key):
        def apply(ids, start):
            from component_circuit import make_patch, scale_alias
            exp = self.exp
            length = len(ids) - start
            if operation == "noop":
                site, c = SHARED[0]
                actor = scale_alias("finance", site, c, exp.factors)
                empty = torch.zeros(length, dtype=torch.bool, device=exp.device)
                return (make_patch(site, empty, actor, actor),), ()
            gates, inputs = self.capture(ids, start != 0)
            edits, records, used = [], [], {}
            for site, c, at in active_nodes(candidates, exp.sites, gates):
                absolute = at + start
                if operation.startswith("random_"):
                    x = inputs[site][at].to(exp.factors["finance"][site][1])
                    active = gates[exp.sites[site]["bank"]][at].nonzero().flatten().tolist()
                    make, match = control_for(
                        exp, site, c, at, absolute, active, x, key, operation == "random_swap",
                        used.setdefault(at, set(EXCLUDED)),
                    )
                    edits.append(make(length))
                    records.append(match)
                else:
                    mask = torch.zeros(length, dtype=torch.bool, device=exp.device)
                    mask[at] = True
                    actor = scale_alias("finance", site, c, exp.factors)
                    donor = scale_alias("base", site, c, exp.factors) if operation == "swap" else None
                    edits.append(make_patch(site, mask, actor, donor))
                    records.append((site, c, absolute))
            return edits, records
        return apply
