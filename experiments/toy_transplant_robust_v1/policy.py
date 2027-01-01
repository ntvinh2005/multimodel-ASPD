"""Recipient-only state and confidence policies for the sealed rank-one writes."""
from dataclasses import asdict, dataclass

import torch

from experiments.toy_donor_guided_v1.adapters import logistic
from experiments.toy_donor_guided_v1.fit import at_token
from experiments.toy_transplant_ceiling_v1.engine import BATCH, Runtime
from experiments.toy_transplant_ceiling_v1.fit import QUERIES, RECEIVER, probabilities

NAMES = ("kill", "propagate", "generate", "incoming", "carry", "transmitted", "long_here", "mixed", "long_any")
RECEIVER_ROLE, RELAY_ROLE = "receiver", "relay"
ROLES = (RECEIVER_ROLE, RELAY_ROLE)
ACTIONS = ((1., 1.), (0., 0.), (.55, .55), (1., 0.), (0., 1.), (1.35, .70))
ACTION_NAMES = ("incumbent", "off", "half", "receiver", "relay", "receiver_strong")


@dataclass(frozen=True)
class Policy:
    name: str
    kind: str = "incumbent"
    cutoff: float = .5
    ramp: float = .2
    generate: float = .4
    mix_guard: float = 0.
    cap: float = 1.
    dose: str = "identity"
    blend: float = 1.


INCUMBENT = Policy("incumbent")


def design(family):
    if family == "confidence":
        return [Policy("confidence_broad", "confidence", .43, .23),
                Policy("confidence_protected", "confidence", .51, .18),
                Policy("confidence_boost", "confidence", .46, .20, cap=1.18),
                Policy("confidence_floor", "confidence", .40, .35)]
    if family == "state":
        return [Policy("state_propagate", "state", .55, .2, .15),
                Policy("state_recall", "state", .45, .22, .45),
                Policy("state_kill_guard", "conditional", .51, .22, .55, .15),
                Policy("state_chain", "chain", .46, .22, .30, .35),
                Policy("state_generate_protect", "conditional", .48, .18, 0.),
                Policy("state_mixed_protect", "chain", .46, .22, .50, .65)]
    return [Policy("positions_pooled", dose="pooled"),
            Policy("positions_context", dose="context"),
            Policy("positions_shrunk", dose="context", blend=.55),
            Policy("positions_protect", dose="protect"),
            Policy("overflow_guard_with_positions", "overflow_guard", .50, .16, dose="pooled"),
            Policy("state_with_positions", "state", .44, .16, .40, dose="pooled", blend=.75),
            Policy("chain_with_positions", "chain", .43, .20, .35, .40, dose="context", blend=.7),
            Policy("target_precision_with_positions", "overflow_guard", .52, .14, .20, .35, 1.14,
                   dose="protect", blend=.7)]


def annotated(data, case):
    d,e = torch.from_numpy(case["operands"]).long().reshape(-1,5,2).unbind(-1)
    v = data.variables(d,e)
    c = v["c"]
    total = d+e
    mixed = ((total < 9) & c[:,1:6].bool()).any(1)
    long_any = ((v["lam"][:,2:7] >= 2) & c[:,2:7].bool()).any(1)
    outputs = {}
    for q in QUERIES:
        k = 18-q
        prev = total[:,k-2]
        earlier = c[:,k-1].bool()
        outgoing = c[:,k].bool()
        outputs[q] = torch.stack((prev<9, prev==9, prev>9, earlier, outgoing,
                                  (prev==9) & earlier, outgoing & (v["lam"][:,k]>=2), mixed, long_any), 1)
    return outputs


def joint(runtime, x, q):
    gate = runtime.ad["gates"][q]
    recipient = probabilities(gate["recipient"], x)
    donor = ((x @ gate["donor_w"].T + 1.)/2.).clamp(0., 1.)
    return (recipient+donor)/2.


def posterior(runtime, tokens, inputs, model):
    values = {}
    for q in QUERIES:
        x = at_token(inputs[RECEIVER][0], tokens, q)
        j = joint(runtime, x, q)
        if not model:
            values[q] = {"joint": j}
            continue
        w = model[q]
        values[q] = {"joint": j, "confidence": probabilities(w["confidence"], j),
                     "states": probabilities(w["states"], x)}
    return values


@torch.no_grad()
def fit_probes(runtime, data, case):
    x = {q: [] for q in QUERIES}
    for tokens in case["tokens"].split(BATCH):
        _, _, inputs = runtime.actor.run(tokens, want_xy=True)
        for q in QUERIES:
            x[q].append(at_token(inputs[RECEIVER][0], tokens, q))
    flags = annotated(data, case)
    model = {}
    for q in QUERIES:
        live = torch.cat(x[q])
        model[q] = {"states": logistic(live, flags[q]), "confidence": logistic(joint(runtime,live,q), flags[q][:,4:5])}
    return model


def context(estimated):
    s = estimated["states"]
    return s[:,:3].argmax(1)*4 + (s[:,8] >= .5).long()*2 + (s[:,7]>=.42).long()


def choose_gate(estimated, policy):
    j = estimated["joint"]
    if policy.kind == "incumbent":
        return (j >= .50).float()
    if policy.kind == "confidence":
        score = estimated["confidence"]
        amp = ((score-policy.cutoff)/policy.ramp).clamp(0,1)
        # Delay low-confidence interventions, while keeping a narrow path to rescue marginal incumbent misses.
        return amp*policy.cap*(j>=.37)
    s = estimated["states"]
    kill, propagate, generate, incoming, carry, transmitted, long_here, mixed, long_any = s.split(1, dim=1)
    confidence = .50*j+.50*carry
    if policy.kind == "conditional":
        conditional = (generate + .5*(propagate*incoming + transmitted)).clamp(0,1)
        confidence = .60*confidence+.40*conditional
    confidence += .075*transmitted-.10*kill
    amp = ((confidence-policy.cutoff)/policy.ramp).clamp(0,1)
    # Generations already handled by the weak model receive less external carry drive.
    weight = (1-generate*(1.-policy.generate)).clamp(0,1) * (1-policy.mix_guard*mixed)
    if policy.kind == "chain":
        weight *= (.55 + .35*propagate + .40*torch.maximum(long_here,long_any)).clamp(max=1.2)
    return (amp*weight*policy.cap).clamp(0,1.4)


class RobustRuntime(Runtime):
    def __init__(self, actor, base, adapters, incumbent, model=None, dose=None, policy=INCUMBENT):
        super().__init__(actor, base, adapters)
        self.incumbent = incumbent
        self.model = model
        self.dose = dose
        self.policy = policy

    def gates(self, tokens, plan, native_inputs, oracle=None, blocked=None):
        if plan != self.incumbent:
            return super().gates(tokens, plan, native_inputs, oracle=oracle, blocked=blocked)
        return self.scales(posterior(self, tokens, native_inputs, self.model), self.policy)

    def scales(self, estimated, rule):
        if rule.kind == "overflow_guard":
            gate = {q: (estimated[q]["joint"]>=.5).float() for q in QUERIES}
            x = estimated[12]
            s = x["states"]
            conditional = (s[:,2:3] + .5*(s[:,1:2]*s[:,3:4]+s[:,5:6])).clamp(0,1)
            score = .38*x["joint"]+.34*x["confidence"]+.28*conditional
            gate[12] = ((score-rule.cutoff)/rule.ramp).clamp(0,1)*rule.cap
        else:
            gate = {q: choose_gate(estimated[q], rule) for q in QUERIES}
        scales = dict(gate)
        if rule.dose != "identity":
            key = rule.dose
            for q in QUERIES:
                actionvec = self.dose[q][key]
                if key in ("context","protect"):
                    actionvec = actionvec[context(estimated[q])]
                for i, role in enumerate(ROLES):
                    weight = (1-rule.blend)+rule.blend*actionvec[..., i]
                    if weight.ndim:
                        weight = weight[:,None]
                    scales[q, role] = gate[q]*weight
        return scales


def calibration_state_metrics(values, targets):
    result = {}
    for q, values_by_type in values.items():
        rows = {}
        for label, prediction in (("states", values_by_type["states"]), ("joint", values_by_type["joint"]),
                                  ("confidence", values_by_type["confidence"])):
            names = NAMES if label == "states" else ("carry",)
            y = targets[q] if label == "states" else targets[q][:,4:5]
            correct = prediction >= .5
            rows[label] = {n: {"accuracy": float((correct[:,i] == y[:,i]).float().mean()),
                               "false_positive_n": int((correct[:,i] & ~y[:,i]).sum()),
                               "false_negative_n": int((~correct[:,i] & y[:,i]).sum()),
                               "positive_n": int(y[:,i].sum()), "n": len(y)}
                           for i,n in enumerate(names)}
        result[str(q)] = rows
    return result


def save_policy(policy):
    return asdict(policy)
