"""Paired bootstrap estimates for structural and role-specific decisions."""
from __future__ import annotations

import numpy as np


def summary(x, draw):
    return dict(mean=float(np.mean(x)), ci95=np.quantile(np.asarray(x)[draw].mean(1), [.025, .975]).tolist())


def draws(mode, seed=61110):
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.choice(idx, (4000, len(idx))) for v in np.unique(mode)
                           if len(idx := np.flatnonzero(mode == v))], 1)


def statistics(source, variants, case, natural):
    distribution = case["source_changed_d"].numpy()
    bootstrap = draws(distribution)
    src = {bit: {k: summary(v, bootstrap) for k, v in raw.items()} for bit, raw in source.items()}
    a_gates = {}
    for bit, m in source.items():
        score = m["transfer"]
        checks = {"native_scale":score-.10*m["native"], "blocked_fraction":m["mediated"]-.20*score, "replay":m["replay"]}
        for nuisance in ("identity", "sum", "gate_only"):
            checks[nuisance] = .25*score-np.abs(m[nuisance])
        for off in (8, 10):
            checks[f"off{off}_leakage"] = .25*m[f"matched_on{off}"]-np.abs(m[f"off{off}"])
            for family in ("irrelevant", "random", "norm"):
                checks[f"off{off}_{family}"] = variants[off][int(bit)][f"source_vs_{family}"]
        a_gates[bit] = {k: summary(v, bootstrap) for k, v in checks.items()}
    a_split = {bit: {str(i): summary(m["transfer"][fix], draws(distribution[fix]))
                     for i in (0, 1) if (fix := (distribution == i)).sum() >= 12} for bit, m in source.items()}
    a_pass = (all(s["ci95"][0]>0 for d in a_gates.values() for s in d.values())
              and all(len(d)==2 and all(s["ci95"][0]>0 for s in d.values()) for d in a_split.values()))
    grouped = {}
    for off, pair in variants.items():
        bit = int(off == 8)
        p, q = pair[bit], pair[1-bit]  # only this carry bit makes the transit change relevant
        b_criteria = {
            "native_scale":p["transit"]-.10*p["native_transit"], "reverse":p["rev_transit"],
            "identity_sham":.25*p["transit"]-np.abs(p["transit_sham"]),
            "gate_sham":.25*p["transit"]-np.abs(p["transit_gate"]),
            "irrelevant":p["transit_vs_irrelevant"], "random":p["transit_vs_random"], "norm":p["transit_vs_norm"],
            "nonchanging":.25*p["transit"]-np.abs(q["transit"]),
        }
        tested_mode = case["transit_edit_mode"][:, int(off == 10)].numpy().reshape(-1)
        b_split = {str(i):summary(p["transit"][fix], draws(distribution[fix])) for i in (0, 1)
                   if (fix := tested_mode == i).sum() >= 12}
        passes_c, passes_mid, passes_attention, passes_relay = [], [], [], []
        summary_c, summary_mid, summary_att, summary_relay = [], [], [], []
        for raw in pair:
            z = raw["intersection"]
            c = dict(transfer=z-.10*raw["native_intersection"], block=raw["receiver_block"]-.20*z,
                     replay=raw["receiver_replay"], replay_control=raw["receiver_replay"]-raw["receiver_replay_control"],
                     off_leak=.25*raw["source"]-np.abs(raw["off_source"]),
                     irrelevant=raw["interaction_vs_irrelevant"], learned=raw["interaction_vs_random"],
                     random=raw["interaction_vs_norm"])
            m = (dict(block=raw["mid_block"]-.20*z, replay=raw["mid_replay"],
                      control=raw["mid_replay"]-raw["mid_control"]) if "mid_block" in raw else {})
            r = (dict(block=raw["relay_block"]-.20*raw["receiver_replay"], replay=raw["relay_replay"],
                      control=raw["relay_replay"]-raw["relay_control"]) if "relay_block" in raw else {})
            att = (dict(effect=raw["attention_output_intersection"]-.10*raw["native_intersection"],
                        block=raw["attention_receiver_block"]-.20*raw["attention_output_intersection"],
                        read=raw["attention_read_interaction_norm"], control=raw["attention_control"]) if "attention_output_intersection" in raw else {})
            for metrics, collection, flags in ((c, summary_c, passes_c), (m, summary_mid, passes_mid),
                                                (att, summary_att, passes_attention), (r, summary_relay, passes_relay)):
                stats = {k: summary(v, bootstrap) for k,v in metrics.items()}
                collection.append(stats)
                flags.append(bool(stats) and all(s["ci95"][0]>0 for s in stats.values()))
        b_stats = {k: summary(x, bootstrap) for k,x in b_criteria.items()}
        by_cell = []
        for raw in pair:
            s = {k: summary(v, bootstrap) for k,v in raw.items()
                 if not k.startswith(("raw_cell", "expected"))}
            s["exact_factorial_accuracy"] = {
                k: summary(((raw[f"raw_cell{k}"]>0) == raw[f"expected{k}"]).astype(float), bootstrap)
                for k in ("0","_a","_b","_ab")}
            by_cell.append(s)
        native = natural.get(off, {})
        native_metrics = {k: summary(x,bootstrap) for k,x in native.items()}
        native_criteria = dict(block=native["natural_receiver_block"]-.20*native["natural_interaction"],
                               replay=native["natural_receiver_replay"],
                               control=native["natural_receiver_replay"]-native["natural_replay_control"]) if native else {}
        native_checks = {k:summary(x,bootstrap) for k,x in native_criteria.items()}
        grouped[str(off)] = dict(
            carry_detection=a_pass,
            transit_detection=all(v["ci95"][0]>0 for v in b_stats.values())
            and len(b_split)==2 and all(v["ci95"][0]>0 for v in b_split.values()),
            native_receiver=bool(native_checks) and all(x["ci95"][0]>0 for x in native_checks.values()),
            native_metrics=native_metrics, native_criteria=native_checks,
            receiver_combination=all(passes_c), intermediate=all(passes_mid),
            attention_localization=all(passes_attention), relay_combination=all(passes_relay),
            carry_criteria=a_gates, carry_by_operand=a_split, transit_criteria=b_stats, transit_by_operand=b_split,
            combination_criteria=summary_c, intermediate_criteria=summary_mid, attention_criteria=summary_att,
            relay_criteria=summary_relay, carry_effects=src, cells=by_cell,
        )
    return grouped
