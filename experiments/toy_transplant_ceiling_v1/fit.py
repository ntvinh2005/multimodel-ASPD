"""Calibrate lightweight carry signals and new output interfaces from paired rows."""
from collections import defaultdict

import numpy as np
import torch

from experiments.toy_completion_v1.audit import sha256
from experiments.toy_completion_v1.core import legacy_modules
from experiments.toy_donor_guided_v1.adapters import logistic, procrustes, ridge
from experiments.toy_donor_guided_v1.fit import at_token
from experiments.toy_m4_circuit_v1.common import write
from experiments.toy_recipient_adaptation_v1.verify import arrays
from experiments.toy_transplant_v1.edit import Operator, physical_slots
from experiments.toy_transplant_v1.run import weights_signature

from .study import PREVIOUS, labels

QUERIES = tuple(range(12, 17))
RECEIVER = (1, "o_proj")
MAPPINGS = ("orthogonal", "ridge", "contrast")


def probabilities(probe, x):
    w, b = probe
    return torch.sigmoid(x.float() @ w.T + b)


def gate_fit(x, target):
    if target.ndim == 1:
        target = target[:, None]
    return logistic(x, target)


def route_features(a, b, c=None):
    pieces = (a, b, a*b) if c is None else (a, b, a*b, c, b*c)
    return torch.cat(pieces, dim=-1)


def block_axes(y, flags):
    vectors = []
    for a, b in flags:
        diff = y[a].mean(0) - y[b].mean(0)
        vectors.append(diff / diff.norm().clamp_min(1e-8))
    return torch.stack(vectors)


def write_maps(dy, ry, carry, context):
    rotate, dm, rm = procrustes(dy, ry)
    reg = ridge(dy-dm, ry-rm).T
    carry_masks = (carry == 1, carry == 0)
    p_masks = (context == 9, context != 9)
    source = block_axes(dy, (carry_masks, p_masks))
    target = block_axes(ry, (carry_masks, p_masks))
    gram = source @ source.T + .05*torch.eye(2)
    contrast = rotate + source.T @ torch.linalg.solve(gram, target-source @ rotate)
    return dict(zip(MAPPINGS, (rotate, reg, contrast), strict=True))


def metrics(v, target, threshold=.5):
    truth = target.reshape_as(v).bool()
    pred = v >= threshold
    correct = (pred == truth).float().mean()
    pos, neg = truth, ~truth
    return {"accuracy": float(correct), "true_positive": float(pred[pos].float().mean()),
            "false_positive": float(pred[neg].float().mean()), "n": len(target)}


def donor_tap(archive):
    model, _ = legacy_modules(archive / "code")
    root = archive / "runs/nat_v1"
    return model.Tap(4, str(root), torch.device("cpu"), model.M.population(root)[4],
                     site_mode="four_site_out")


@torch.no_grad()
def gather(actor, tokens, slots):
    cache = defaultdict(list)
    for batch in tokens.split(128):
        _, _, xy = actor.run(batch, want_xy=True)
        for layer, matrix, pos in slots:
            x, y = xy[layer, matrix]
            cache[(layer, matrix, pos, "x")].append(at_token(x, batch, pos))
            cache[(layer, matrix, pos, "y")].append(at_token(y, batch, pos))
    return {k: torch.cat(v) for k,v in cache.items()}


def group_features(cache, slots, bank):
    return torch.cat([cache[(*s, "x")] @ bank[s].v.T for s in slots], dim=1)


def refit_controls(donor, weak, treatment, random, cut):
    """Rebuild the old donor alignment and an equal-rank native-output control."""
    static, sham, recipient = {}, {}, {}
    rotations = {}
    for site, op in treatment.items():
        matrix = site[:2]
        if matrix not in rotations:
            locations = [s for s in treatment if s[:2] == matrix]
            old = torch.cat([donor[(*s, "y")][:cut] for s in locations])
            new = torch.cat([weak[(*s, "y")][:cut] for s in locations])
            rotations[matrix] = procrustes(old, new)[0]
        rotate = rotations[matrix]
        x, y = (weak[(*site, tag)][:cut] for tag in ("x", "y"))
        d = donor[(*site, "x")][:cut]
        static[site] = Operator(ridge(x, d @ op.v.T), op.u @ rotate)
        other = random[site]
        sham[site] = Operator(ridge(x, d @ other.v.T), other.u @ rotate)
        covariance = (y-y.mean(0)).T @ (y-y.mean(0))
        _, directions = torch.linalg.eigh(covariance)
        u = directions[:, -len(op.u):].T.flip(0)
        recipient[site] = Operator(ridge(x, y @ u.T), u)
    return static, sham, recipient


def fit(archive, data, actor, banks, old, out, smoke, *, reuse_recipient=True):
    source = arrays(PREVIOUS / "calibration_inputs.npz")
    all_rows = source["operands"]
    cut = int((~source["split"]).sum())
    index = np.arange(len(all_rows))
    if smoke:
        index = np.r_[np.concatenate([np.flatnonzero((source["context"] == c) & ~source["split"])[:12]
                                      for c in range(7)]),
                      np.concatenate([np.flatnonzero((source["context"] == c) & source["split"])[:8]
                                      for c in range(7)])]
        cut = 84
    ary = all_rows[index]
    rows = torch.from_numpy(ary).long()
    tok = data.tokens(*rows.unbind(-1))
    states = labels(data, {"operands": ary})
    groups = {g: tuple(physical_slots(ns)) for g, ns in old["weak"]["groups"].items()}
    upstream = groups["sender"] + groups["transit"]
    query_sites = groups["receiver"] + groups["relay"]
    shifted = {(s[0], s[1], p): s for s in query_sites for p in QUERIES}
    donor_path = archive / "runs/nat_v1/model_04.pt"
    assert sha256(donor_path) == old["lineage"]["archive"][str(donor_path)]
    donor = donor_tap(archive)
    before = weights_signature(donor)
    new_slots = [s for s in shifted if s[-1] != 12]
    dr = gather(donor, tok, new_slots)
    rc = gather(actor, tok, new_slots if reuse_recipient else (*upstream, *query_sites, *new_slots))
    assert before == weights_signature(donor)
    cache_path = PREVIOUS / "calibration_activations.npz"
    pos_in = {tuple(s): i for i, s in enumerate(old["slots"])}
    with np.load(cache_path, allow_pickle=False) as cached:
        for key in (*upstream, *query_sites):
            i = pos_in[key]
            for role_cache, short in ((dr,"d"), (rc,"r")):
                if short == "r" and not reuse_recipient:
                    continue
                for field in ("x", "y"):
                    role_cache[(*key, field)] = torch.from_numpy(cached[f"{i}_{short}{field}"][index])
        orig_bits = torch.from_numpy(cached[f"{pos_in[(*RECEIVER, 12)]}_circuit_gate"][index])
    # The old adapted-random factors use the same frozen donor IDs.
    from experiments.toy_transplant_verification_v1.run import BASE as DIRECT_BASE
    source_random = torch.load(DIRECT_BASE / "operators.pt", weights_only=True)["random_connected"]
    original_random = {s: Operator(*source_random[s]) for s in banks["direct"]}
    variants = {kind: {} for kind in MAPPINGS}
    gates = {}
    quality = {}
    for p in QUERIES:
        x_d, x_r = (c[(*RECEIVER, p, "x")] for c in (dr, rc))
        carry = states["carry"][:, p-12:p-11]
        teacher = gate_fit(x_d[:cut], carry[:cut])
        distilled = ridge(x_r[:cut], 2*probabilities(teacher, x_d[:cut])-1)
        # Linear distillation preserves gradients near the gate threshold.
        recipient = gate_fit(x_r[:cut], carry[:cut])
        gates[p] = {"donor_w": distilled, "recipient": recipient}
        quality[str(p)] = {
            "teacher": metrics(probabilities(teacher, x_d[cut:]), carry[cut:]),
            "donor_distilled": metrics((x_r[cut:] @ distilled.T + 1)/2, carry[cut:]),
            "recipient": metrics(probabilities(recipient, x_r[cut:]), carry[cut:]),
        }
        if p == 12:
            teacher_gate = (orig_bits.float().mean(1) >= .5).float()
            gates[p]["archived"] = gate_fit(x_r[:cut], teacher_gate[:cut])
            quality[str(p)]["archived_against_carry"] = metrics(
                probabilities(gates[p]["archived"], x_r[cut:]), carry[cut:])
    if not reuse_recipient:
        banks["static"], banks["random_static"], banks["recipient"] = refit_controls(
            dr, rc, banks["direct"], original_random, cut)
    sx, tx = (group_features(rc, groups[g], banks["static"]) for g in ("sender", "transit"))
    # The sender target is the units carry. The second slot models digit-five's propagate condition.
    sender = gate_fit(sx[:cut], states["sender"][:cut])
    transit = gate_fit(tx[:cut], states["propagate"][:cut])
    a, b = (probabilities(probe, x) for probe,x in ((sender,sx), (transit,tx)))
    local = probabilities(gates[12]["recipient"], rc[(*RECEIVER, 12, "x")])
    bridge = gate_fit(route_features(a, b, local)[:cut], states["carry"][:cut, 0])
    quality["paths"] = {
        "sender": metrics(a[cut:], states["sender"][cut:]),
        "propagate": metrics(b[cut:], states["propagate"][cut:]),
        "joint": metrics(probabilities(bridge, route_features(a, b, local)[cut:]), states["carry"][cut:, 0])}
    for site, orig in shifted.items():
        p = site[-1]
        role_digit = min(p-12, 4)
        mask = states["carry"][:cut, p-12]
        context = states["local_sums"][:cut, role_digit]
        if min(int(mask.sum()), int((mask == 0).sum()), int((context == 9).sum())) < 2:
            # Smoke-only small cells can lack a state. Preserve a well-defined map.
            if not smoke:
                raise ValueError("Calibration missing carry or propagate states")
            context = torch.where(torch.arange(cut) % 2 == 0, 9, 8)
            mask = (torch.arange(cut) % 2).float()
        xd, xr = (c[(*site, "x")][:cut] for c in (dr, rc))
        yd, yr = (c[(*site, "y")][:cut] for c in (dr, rc))
        maps = write_maps(yd, yr, mask, context)
        for kind, transform in maps.items():
            variants[kind][site] = {}
            for name, source_bank in (("circuit", banks["direct"]), ("random", original_random)):
                op = source_bank[orig]
                variants[kind][site][name] = (ridge(xr, xd @ op.v.T), op.u @ transform)
    blob = {"banks": variants, "gates": gates, "groups": groups, "shifted": shifted,
            "routed": {"sender": sender, "transit": transit, "bridge": bridge}}
    if not reuse_recipient:
        blob["replication_controls"] = {name: {s: (op.v, op.u) for s,op in banks[name].items()}
                                        for name in ("static", "random_static", "recipient")}
    torch.save(blob, out / "adapters.pt")
    write(out / "calibration_metrics.json", quality)
    return blob
