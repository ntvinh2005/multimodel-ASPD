"""Execute frozen rank-one writes with common input-wise budgets."""
from dataclasses import asdict, dataclass

import numpy as np
import torch

from experiments.toy_amplify_v1.run import predict
from experiments.toy_donor_guided_v1.fit import at_token
from experiments.toy_transplant_v1.edit import Operator, apply, by_matrix

from .fit import QUERIES, RECEIVER, probabilities, route_features

BATCH = 256


@dataclass(frozen=True)
class Plan:
    name: str
    scope: str = "full"
    mapping: str = "old"
    gate: str = "always"
    strength: float = 1.
    threshold: float = .5
    scaling: str = "binary"
    relay: float = 1.
    positions: tuple[int, ...] = QUERIES

    def json(self):
        return asdict(self)


BASELINE = Plan("previous_static")
NATIVE = Plan("native", scope="none")


class Runtime:
    def __init__(self, actor, base, adapters):
        self.actor = actor
        self.base = base
        self.ad = adapters
        self.group = {s: k for k, slots in adapters["groups"].items() for s in slots}
        self.shifted = adapters["shifted"]

    def template(self, plan, bank):
        upstream = ("sender", "transit")
        scope = plan.scope
        terms = {}
        for s, group in self.group.items():
            use = (scope in ("full", "multi_full") or scope == group or
                   (scope in ("receiver_relay", "multi") and group not in upstream) or
                   (scope == "upstream" and group in upstream))
            if not use:
                continue
            positions = (plan.positions if scope.startswith("multi") and group not in upstream else (s[-1],))
            for p in positions:
                key = *s[:2], p
                if bank in ("direct", "recipient") or plan.mapping == "old" or group in upstream:
                    names = {"circuit": "static", "random": "random_static", "recipient": "recipient", "direct": "direct"}
                    terms[key] = self.base[names[bank]][s]
                else:
                    terms[key] = Operator(*self.ad["banks"][plan.mapping][key][bank])
        return terms

    def old_slot(self, slot):
        return self.shifted.get(slot, slot)

    def role(self, slot):
        return self.group[self.old_slot(slot)]

    def reference(self, tokens, multi):
        direct = self.base["direct"]
        if multi:
            direct = direct | {s: direct[r] for s, r in self.shifted.items()}
        logits, budgets = apply(self.actor, tokens, direct, .10)
        return logits, budgets

    def routed(self, inputs, tokens, local, blocked):
        def features(key):
            return torch.cat([at_token(inputs[s[:2]][0], tokens, s[-1]) @ self.base["static"][s].v.T
                              for s in self.ad["groups"][key]], dim=-1)

        spec = self.ad["routed"]
        a = probabilities(spec["sender"], features("sender"))
        b = probabilities(spec["transit"], features("transit"))
        if blocked == "sender":
            a = torch.zeros_like(a)
        elif blocked == "transit":
            b = torch.zeros_like(b)
        return probabilities(spec["bridge"], route_features(a, b, local))

    def gates(self, tokens, plan, native_inputs, oracle=None, blocked=None):
        values = {}
        for p in (plan.positions if plan.scope.startswith("multi") else (12,)):
            gate = plan.gate
            if gate == "always":
                values[p] = torch.ones((len(tokens), 1))
                continue
            if gate == "oracle":
                if oracle is None:
                    raise ValueError("Oracle support was requested without diagnostic labels")
                values[p] = oracle[:, p-12:p-11]
                continue
            x = at_token(native_inputs[RECEIVER][0], tokens, p)
            g = self.ad["gates"][p]
            local = probabilities(g["recipient"], x)
            distilled = ((x @ g["donor_w"].T + 1.)/2.).clamp(0., 1.)
            if gate == "recipient":
                score = local
            elif gate == "donor":
                score = distilled
            elif gate == "joint":
                score = (local+distilled)/2.
            elif gate == "archived":
                score = probabilities(g["archived"], x)
            elif gate == "routed":
                score = self.routed(native_inputs, tokens, local, blocked) if p == 12 else local
            else:
                raise ValueError(gate)
            on = (score >= plan.threshold).float()
            if plan.scaling == "confidence":
                on *= (score-plan.threshold).clamp_min(0.)/(1.-plan.threshold)
            elif plan.scaling == "probability":
                on = score
            values[p] = on
        return values

    @torch.no_grad()
    def inject(self, tokens, plan, bank, budgets, values, *, omit=None, replay=None,
               parent_control=None, control_budget=None, record=False):
        terms = self.template(plan, bank)
        if parent_control:
            sham = self.template(plan, "random")
            terms.update({s: op for s, op in sham.items() if self.role(s) == parent_control})
        if omit:
            terms = {s: op for s, op in terms.items() if self.role(s) != omit}
        by = by_matrix(terms)
        writes = {}

        def edit(matrix, x, y):
            if matrix not in by:
                return None
            changed = y.clone()
            for p, factor in by[matrix]:
                key = *matrix, p
                role = self.role(key)
                z = factor.write(x[:, p])
                size = z.norm(dim=-1, keepdim=True)
                scale = plan.strength * (plan.relay if role == "relay" else 1.)
                if role in ("receiver", "relay"):
                    scale = scale*values.get((p, role), values[p])
                if control_budget is not None and parent_control == role:
                    wanted = control_budget[key].norm(dim=-1, keepdim=True)
                else:
                    wanted = budgets[key][:, None]*scale
                delta = z * torch.where(size > 1e-10, wanted/size.clamp_min(1e-10), 0.)
                if replay and key in replay:
                    delta = replay[key]
                changed[:, p] = (y[:, p].float() + delta).to(y.dtype)
                if record:
                    writes[key] = changed[:, p].float() - y[:, p].float()
            return changed

        logits = self.actor.run(tokens, edit=edit)[0]
        return logits, writes

    def score(self, tokens, plan, bank="circuit", *, oracle=None, omit=None, record=False):
        clean, _, xy = self.actor.run(tokens, want_xy=True)
        if plan.scope == "none":
            return clean, {}
        if plan.name == "direct_m4":
            return self.reference(tokens, False)[0], {}
        _, budget = self.reference(tokens, plan.scope.startswith("multi"))
        values = self.gates(tokens, plan, xy, oracle)
        return self.inject(tokens, plan, bank, budget, values, omit=omit, record=record)

    def batch(self, case, entries, oracle=None):
        all_out = {}
        for start in range(0, len(case["tokens"]), BATCH):
            x = case["tokens"][start:start+BATCH]
            truth_carry = oracle[start:start+len(x)] if oracle is not None else None
            clean, _, xy = self.actor.run(x, want_xy=True)
            direct, ref = self.reference(x, False)
            multi_ref = None
            for name, (plan, bank) in entries.items():
                if plan.scope == "none":
                    logits = clean
                elif plan.name == "direct_m4":
                    logits = direct
                else:
                    multi = plan.scope.startswith("multi")
                    if multi and multi_ref is None:
                        _, multi_ref = self.reference(x, True)
                    one = self.gates(x, plan, xy, truth_carry)
                    logits, _ = self.inject(x, plan, bank, multi_ref if multi else ref, one)
                all_out.setdefault(name, []).append((predict(logits), logits[:, 12].numpy()))
        shape = case["truth"].shape[:-1]
        return {name: {field: np.concatenate([x[i] for x in rows]).reshape(*shape, -1)
                       for i, field in enumerate(("digits", "overflow"))} for name,rows in all_out.items()}

    def prefix(self, case, plan, bank, mode):
        output = []
        for start in range(0, len(case["tokens"]), BATCH):
            base = case["tokens"][start:start+BATCH].clone()
            labels = torch.from_numpy(case["truth"][start:start+len(base)]).long()
            digits = []
            for i in range(6):
                pred = self.score(base, plan, bank)[0][:, 12+i].argmax(-1)
                digits.append(pred)
                base[:, 12+i] = labels[:, i] if mode == "teacher" else pred
            output.append(torch.stack(digits, 1).byte().numpy())
        return np.concatenate(output)
