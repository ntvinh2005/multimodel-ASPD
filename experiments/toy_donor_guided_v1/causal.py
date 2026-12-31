"""Bounded same-recipient omissions and replay of downstream injected writes."""
import numpy as np
import torch

from experiments.toy_amplify_v1.run import BATCH, predict, save_arrays
from experiments.toy_mechanism_v1.stats import draws, summary
from experiments.toy_transplant_v1.edit import apply, physical_slots
from experiments.toy_transplant_verification_v1.run import interactions

EDGES = (("sender", "receiver"), ("transit", "receiver"), ("receiver", "relay"))


def outcome(case, digits, full):
    yes = (digits == case["truth"]).all(-1)
    full_yes = (full == case["truth"]).all(-1)
    carry = case["category"] > 0
    return {"exact_carry": float(yes[carry].mean()),
            "full_only_carry": int((carry & full_yes & ~yes).sum()),
            "omitted_only_carry": int((carry & yes & ~full_yes).sum())}


def batch_budgets(full, key, slots, start, length):
    x = full[f"{key}_norms"].reshape(-1, len(slots))[start:start+length]
    return dict(zip(slots, torch.from_numpy(x).T, strict=True))


def change_norm(before, after):
    return torch.stack([(before[k]-value).square().sum(-1)
                        for k, value in after.items()]).sum(0).sqrt()


def audit(actor, general, factorial, banks, groups, mode, choice, raw_g, raw_f, out, hashes):
    arm, strength = choice["treatment"], choice["lambda"]
    terms, random = banks[arm], banks[f"random_{arm}"]
    slots = list(banks["direct"])
    parts = {key: tuple(physical_slots(nodes)) for key, nodes in groups.items()}
    holdouts, trace = {}, {}
    for part, case, full in (("general", general, raw_g), ("matched", factorial, raw_f)):
        pieces = {}
        for start in range(0, len(case["tokens"]), BATCH):
            ids = case["tokens"][start:start+BATCH]

            physical = batch_budgets(full, "direct", slots, start, len(ids)) if mode == "matched" else None
            selected_budget = batch_budgets(full, arm, slots, start, len(ids))
            for group, positions in parts.items():
                less = {k:v for k,v in terms.items() if k not in positions}
                removed, _ = apply(actor, ids, less, strength, physical)
                pieces.setdefault(f"without_{group}_digits", []).append(predict(removed))
                pieces.setdefault(f"without_{group}_margin", []).append((removed[:, 12, 1] - removed[:, 12, 0]).numpy())
            if part != "matched":
                continue
            full_write = dict.fromkeys(slots)
            restored, _ = apply(actor, ids, terms, strength, physical, capture=full_write)
            expected = full[f"{arm}_overflow"].reshape(-1, restored.shape[-1])[start:start+len(ids)]
            assert np.array_equal(restored[:, 12].numpy(), expected)
            for parent, child in EDGES:
                tag = f"{parent}_to_{child}"
                omit = {k:v for k,v in terms.items() if k not in parts[parent]}
                after = dict.fromkeys(parts[child])
                lost, _ = apply(actor, ids, omit, strength, physical, capture=after)
                sham = {k: random[k] if k in parts[parent] else v for k,v in terms.items()}
                # With native recipient model and current candidate fixed, replace just the
                # parent with an independently adapted random direction at its actual budget.
                sham_scope = dict(physical or {})
                sham_scope.update({k: selected_budget[k] for k in parts[parent]})
                # In raw mode freeze only the substitute's budget. Other terms remain raw.
                if physical is None:
                    for k in sham:
                        if k not in parts[parent]:
                            sham_scope[k] = None
                after_sham = dict.fromkeys(parts[child])
                apply(actor, ids, sham, strength, sham_scope, capture=after_sham)
                replay = {k: full_write[k] for k in parts[child]}
                aided, _ = apply(actor, ids, omit, strength, physical, replay=replay)
                measurements = {"child_write_change": change_norm(full_write, after),
                                "random_child_write_change": change_norm(after, after_sham),
                                "child_replay_margin": aided[:, 12, 1] - aided[:, 12, 0] - lost[:, 12, 1] + lost[:, 12, 0]}
                for label, value in measurements.items():
                    pieces.setdefault(f"{tag}_{label}", []).append(value.numpy())
        shape = case["truth"].shape[:-1]
        data = {k: np.concatenate(v).reshape(*shape, -1) for k,v in pieces.items()}
        filename = f"{mode}_{part}_causal.npz"
        hashes[filename] = save_arrays(out / filename, data)
        if part == "general":
            holdouts = {k: outcome(case, data[f"without_{k}_digits"], full[f"{arm}_digits"]) for k in groups}
        else:
            trace = data
    boot = draws(factorial["orientation"], seed=101409)
    truth = factorial["truth"][:, 4, 0]
    full_margin = raw_f[f"{arm}_overflow"][..., 1] - raw_f[f"{arm}_overflow"][..., 0]
    for k in groups:
        diff = (raw_f[f"{arm}_digits"][:, 4, 0] == truth).astype(float) - (trace[f"without_{k}_digits"][:, 4, 0] == truth)
        holdouts[k]["full_minus_omitted_target"] = summary(diff, boot)
        holdouts[k]["full_minus_omitted_interaction"] = {o: summary(v, boot) for o,v in
            interactions(full_margin - trace[f"without_{k}_margin"][..., 0]).items()}
    dependencies = {}
    for parent, child in EDGES:
        tag = f"{parent}_to_{child}"
        d = trace[f"{tag}_child_write_change"][:, 4, 0] - trace[f"{tag}_random_child_write_change"][:, 4, 0]
        dependencies[tag] = {"child_write_change_minus_random": summary(d, boot),
            "replay_interaction": {o: summary(v, boot) for o,v in interactions(trace[f"{tag}_child_replay_margin"][..., 0]).items()}}
    return {"group_omissions": holdouts, "dependencies": dependencies,
            "full_restoration_bit_exact_overflow_logits": True}
