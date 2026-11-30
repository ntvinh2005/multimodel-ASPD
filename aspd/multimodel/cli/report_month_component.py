"""Summarize Experiment B at independent family level and audit cached native evidence."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from aspd.multimodel.cli.evaluate_temporal_format import jsonl, seal, sealed
from aspd.multimodel.posthoc.artifacts import sha256_file, write_json
from aspd.multimodel.v3.temporal_format import paired_ci


def by_family(values):
    out = defaultdict(list)
    for family, value in values:
        if value is not None:
            out[family].append(value)
    return paired_ci([float(np.mean(x)) for x in out.values()])


def profile_summary(rows):
    out = []
    markers = ("gemma.L14.mlp_gate/7417", "gemma.L14.mlp_up/27", "gemma.L14.mlp_down/27")
    keys = {(r["format"], r["role"]) for r in rows}
    for fmt, role in sorted(keys):
        cases = [r for r in rows if (r["format"], r["role"]) == (fmt, role)]
        for component in markers:
            vals = [(r["group"], r["profile"][component]) for r in cases]
            linked = [(f, v) for f, v in vals if v["active"]]
            out.append(
                {
                    "format": fmt,
                    "role": role,
                    "component": component,
                    "cases": len(cases),
                    "active_cases": len(linked),
                    "gate_rate": by_family((f, float(v["active"])) for f, v in vals),
                    "continuous": by_family((f, v["gate_score"]) for f, v in vals),
                    "ungated": by_family((f, v["projection"]) for f, v in vals),
                    "signed_write": by_family((f, v["signed_write"]) for f, v in vals),
                    "abs_write": by_family((f, abs(v["signed_write"])) for f, v in vals),
                    "active_signed_write": by_family((f, v["signed_write"]) for f, v in linked),
                }
            )
    return out


def role_pair_summary(rows):
    index = {(r["group"], r["format"], r["label"], r["role"]): r for r in rows}
    output = {}
    for fmt in ("day_first", "iso"):
        pairs = []
        for r in rows:
            if r["format"] != fmt or r["role"] != "date":
                continue
            control = index.get((r["group"], fmt, r["label"], "role_code"))
            if control is None:
                continue
            if r["source_ids"] != control["source_ids"] or (
                r["positions"]["month_end"] != control["positions"]["month_end"]
            ):
                raise ValueError("the source-identical role comparison changed native tokens")
            pairs.append((r, control))
        if not pairs:
            continue
        output[fmt] = {}
        for component in (
            "gemma.L14.mlp_gate/7417",
            "gemma.L14.mlp_up/27",
            "gemma.L14.mlp_down/27",
        ):
            values = [
                (r["group"], r["profile"][component], c["profile"][component]) for r, c in pairs
            ]
            output[fmt][component] = {
                key: by_family((group, a[key] - b[key]) for group, a, b in values)
                for key in ("active", "gate_score", "projection", "signed_write")
            }
    return output


def effect_summary(profiles, rows):
    prepared = {r["id"]: r for r in profiles}
    out = []
    keys = {(r["format"], r["role"]) for r in rows}
    for fmt, role in sorted(keys):
        cases = [r for r in rows if (r["format"], r["role"]) == (fmt, role)]
        for part, feature in (("gate", 7417), ("up", 27)):
            key = f"gemma.L14.mlp_{part}/{feature}"
            linked = [
                r
                for r in cases
                if all(
                    prepared[r["id"]]["profile"][c]["active"]
                    for c in (key, "gemma.L14.mlp_down/27")
                )
            ]

            def edge(r, arm, part=part):
                measured = r["effects"][part][arm]
                if measured is not None:
                    return measured["delta"] * r["scale"]
                return None

            deltas = [(r["group"], edge(r, "target")) for r in linked]
            controls = {}
            for arm in ("learned", "norm"):
                control = [
                    (r["group"], abs(edge(r, "target")) - abs(edge(r, arm)))
                    for r in linked
                    if edge(r, arm) is not None
                ]
                controls[arm] = {"paired_advantage": by_family(control), "cases": len(control)}
            out.append(
                {
                    "format": fmt,
                    "role": role,
                    "source": key,
                    "receiver": "gemma.L14.mlp_down/27",
                    "cases": len(cases),
                    "joint_cases": len(linked),
                    "signature": by_family(deltas),
                    "magnitude": by_family((g, abs(v)) for g, v in deltas),
                    "unconditional_magnitude": by_family(
                        (r["group"], abs(edge(r, "target") or 0.0)) for r in cases
                    ),
                    "max_clean_coefficient_error": max(r["effects"]["floor"] for r in cases),
                    "controls": controls,
                }
            )
    return out


def corridor_summary(rows):
    output = {}
    for fmt in ("day_first", "iso"):
        observed = [r for r in rows if r["format"] == fmt]
        active = [r for r in observed if r["active"]]
        names = sorted({a for r in observed for a in r["arms"]})
        output[fmt] = {"cases": len(observed), "active_cases": len(active), "effects": {}}
        for name in names:
            conditions = [r for r in active if name in r["arms"]]
            substantive = by_family(
                (r["group"], float(r["arms"][name]["message_l2"] > 10 * r["message_floor_l2"]))
                for r in conditions
            )
            arms = {"cases": len(conditions), "fraction_resolved_above_10x_floor": substantive}
            for key in ("message_fraction", "mlp_fraction", "message_l2", "mlp_l2", "write_l2"):
                arms[key] = by_family((r["group"], r["arms"][name][key]) for r in conditions)
            if name.startswith("restore_") or name in (
                "half_remove",
                "active_learned_remove",
                "norm_matched_remove",
            ):
                reference = "remove"
            else:
                reference = "month_same_format"
            if name != reference:
                for key in ("message_fraction", "mlp_fraction"):
                    pairs = [
                        (r["group"], r["arms"][reference][key] - r["arms"][name][key])
                        for r in conditions
                        if reference in r["arms"]
                        and all(r["arms"][a][key] is not None for a in (reference, name))
                    ]
                    arms[f"{reference}_minus_{key}"] = by_family(pairs)
            output[fmt]["effects"][name] = arms
        output[fmt]["worst_value_capture_floor"] = max(
            (r["value_backend_floor_max_abs"] for r in observed), default=0
        )
        out = [r for r in active if r["exploratory_l15_down_7417"]["gate_active"]]
        output[fmt]["l15_down_7417_total_corridor_response"] = by_family(
            (r["group"], r["exploratory_l15_down_7417"]["remove_e_change"]) for r in out
        )
    written = [
        r
        for r in rows
        if r["format"] == "day_first"
        and r["active"]
        and "restore_L19_mlp_norm_matched" in r["arms"]
    ]
    if written:
        output["written_L19_paired_mediation"] = paired_mediation(written)
    return output


def paired_mediation(rows):
    primary = ("remove", "restore_L19_mlp")
    alt = {
        "learned": ("active_learned", "restore_L19_mlp_active_learned"),
        "norm": ("norm_matched", "restore_L19_mlp_norm_matched"),
    }

    def attenuation(row, names, metric):
        vals = [row["arms"][name][metric] for name in names if name in row["arms"]]
        return vals[0] - vals[1] if len(vals) == 2 and None not in vals else None

    result = {}
    for metric in ("message_fraction", "mlp_fraction"):
        values = [(r["group"], attenuation(r, primary, metric)) for r in rows]
        result[metric] = {"target_attenuation": by_family(values)}
        for control, names in alt.items():
            paired = []
            for r, (group, primary_effect) in zip(rows, values, strict=True):
                secondary = attenuation(r, names, metric)
                if None not in (primary_effect, secondary):
                    paired.append((group, primary_effect - secondary))
            result[metric][f"target_minus_{control}_attenuation"] = by_family(paired)
    return result


def summarize_component(directory):
    manifest, digest = sealed(directory)
    profiles = list(jsonl(directory / "profiles.jsonl"))
    local = list(jsonl(directory / "local.jsonl"))
    corridor = list(jsonl(directory / "corridor.jsonl"))
    return {
        "sha": digest,
        "manifest": manifest,
        "profiles": profile_summary(profiles),
        "matched_roles": role_pair_summary(profiles),
        "local": effect_summary(profiles, local),
        "corridor": corridor_summary(corridor),
        "plan": json.loads((directory / "plan.json").read_text()),
    }


def native_contrast(natural, case_index, group, key):
    """Semantic month direction after removing the control span from both formats."""
    roles = ("code", "day_number")
    bases, controls = [], []
    records = [r for r in case_index if r["group"] == group]
    labels = sorted({r["label"] for r in records if r["role"] == "date"})
    a, b = labels
    for f in ("day_first", "iso"):
        loc = {
            (r["role"], r["label"]): i
            for i, r in enumerate(case_index)
            if r["group"] == group and r["format"] == f
        }
        base = natural[loc["date", b]] - natural[loc["date", a]]
        control = []
        for role in roles:
            if (role, a) in loc and (role, b) in loc:
                control.append(natural[loc[role, b]] - natural[loc[role, a]])
        bases.append(base)
        controls.append(control)

    # Same-model within-format nuisance geometry. Rank-deficient controls are handled
    # independently at each site. The residualized cosine remains descriptive.
    def residual(value, vectors):
        remaining = []
        for j, b in enumerate(value):
            nuisance = np.stack([v[j] for v in vectors], axis=1)
            x, *_ = np.linalg.lstsq(nuisance, b, rcond=1e-5)
            remaining.append(b - nuisance @ x)
        return np.stack(remaining)

    first, second = [residual(x, c) for x, c in zip(bases, controls, strict=True)]

    def cosine(a, b):
        den = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
        return np.sum(a * b, axis=-1) / np.maximum(den, 1e-25)

    return {
        f"{key}_raw": cosine(*bases),
        f"{key}_after_code_and_day_projection": cosine(first, second),
        f"{key}_kept_day_first": np.linalg.norm(first, axis=-1)
        / np.maximum(np.linalg.norm(bases[0], axis=-1), 1e-25),
        f"{key}_kept_iso": np.linalg.norm(second, axis=-1)
        / np.maximum(np.linalg.norm(bases[1], axis=-1), 1e-25),
    }


def native_archive(prepared, archive):
    prep, prep_sha = sealed(prepared)
    archive_manifest, digest = sealed(archive)
    if archive_manifest["preparedSha"] != prep_sha:
        raise ValueError("native archive does not match prepared anchors")
    examples = list(jsonl(prepared / f"{archive_manifest['split']}.jsonl"))
    vectors = np.load(archive / "vectors.npz")
    rec = {r["id"]: r for r in examples}
    by_index = [rec[i] for i in vectors["examples"]]
    groups = sorted({r["group"] for r in examples})
    native_depth = vectors["states"].shape[1]
    diagnostic = {}
    for position, slab in (
        ("last_source", vectors["states"][:, :, 0]),
        ("span_mean", vectors["states"][:, :, 1]),
        ("late_message", vectors["message"][:, None, :]),
    ):
        observed = [native_contrast(slab, by_index, group, position) for group in groups]
        points = native_depth if position != "late_message" else 1
        diagnostic[position] = {
            key: [paired_ci([float(o[key][j]) for o in observed]) for j in range(points)]
            for key in observed[0]
        }
    return {
        "sha": digest,
        "prepared_sha": prep_sha,
        "manifest": archive_manifest,
        "analysis": diagnostic,
    }


def native_causal(directory):
    manifest, digest = sealed(directory)
    rows = list(jsonl(directory / "native-preparation.jsonl"))
    formats = {}
    for fmt in ("day_first", "iso"):
        cases = [r for r in rows if r["format"] == fmt]
        arms = sorted({a for r in cases for a in r["arms"]})
        entries = {}
        for arm in arms:
            ref = "cross_changed"
            contrasts = {}
            for metric in ("message_fraction", "mlp_fraction", "message_l2", "mlp_l2"):
                series = []
                paired = []
                for row in cases:
                    if arm not in row["arms"]:
                        continue
                    value = row["arms"][arm][metric]
                    base = row["arms"][ref][metric]
                    series.append((row["group"], value))
                    if ref != arm and None not in (value, base):
                        paired.append((row["group"], base - value))
                contrasts[metric] = by_family(series)
                if arm != ref:
                    contrasts["cross_changed_minus_" + metric] = by_family(paired)
            contrasts["resolved_10x_message_floor"] = by_family(
                (row["group"], float(row["arms"][arm]["message_l2"] > 10 * row["message_floor_l2"]))
                for row in cases
                if arm in row["arms"]
            )
            entries[arm] = contrasts
        contrasts = {}
        for metric in ("message_fraction", "mlp_fraction"):
            a, b = "cross_content_residual", "cross_code_matched_norm"
            contrasts[metric] = by_family(
                (r["group"], r["arms"][a][metric] - r["arms"][b][metric])
                for r in cases
                if None not in (r["arms"][a][metric], r["arms"][b][metric])
            )
        formats[fmt] = {
            "cases": len(cases),
            "identity_max_l2": max(r["same_batch_identity_l2"] for r in cases),
            "max_clean_v_discrepancy": max(r["capture_value_max_abs_error"] for r in cases),
            "arms": entries,
            "matched_content_minus_code": contrasts,
        }
    selected = [
        r
        for r in rows
        if r["format"] == "day_first" and "restore_mlp_cross_content_residual" in r["arms"]
    ]
    if selected:
        formats["written_L32_mediation"] = native_granite_restoration(selected)
    return {"sha": digest, "manifest": manifest, "formats": formats}


def native_granite_restoration(rows):
    target = "cross_content_residual"
    control_names = ("cross_code_matched_norm", "matched_norm")

    def attenuation(row, arm, key):
        original = row["arms"][arm][key]
        restore = row["arms"][f"restore_mlp_{arm}"][key]
        return original - restore if None not in (original, restore) else None

    result = {}
    for key in ("message_fraction", "mlp_fraction"):
        values = [(r["group"], attenuation(r, target, key)) for r in rows]
        result[key] = {
            "target_attenuation": by_family(values),
            "target_minus_random_live": by_family(
                (r["group"], r["arms"][target][key] - r["arms"]["matched_norm"][key])
                for r in rows
                if None not in (r["arms"][target][key], r["arms"]["matched_norm"][key])
            ),
        }
        for control in control_names:
            paired = []
            for row, (group, target_value) in zip(rows, values, strict=True):
                baseline = attenuation(row, control, key)
                if None not in (target_value, baseline):
                    paired.append((group, target_value - baseline))
            result[key][f"target_minus_{control}_attenuation"] = by_family(paired)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--component", type=Path, nargs="*", default=[])
    parser.add_argument("--native-archive", type=Path, nargs="*", default=[])
    parser.add_argument("--native-prepared", type=Path)
    parser.add_argument("--native-causal", type=Path, nargs="*", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = {
        "component": {p.name: summarize_component(p) for p in args.component},
        "native": {p.name: native_archive(args.native_prepared, p) for p in args.native_archive},
        "native_causal": {p.name: native_causal(p) for p in args.native_causal},
    }
    args.output.mkdir()
    write_json(args.output / "summary.json", out)
    seal(args.output, {"driver_sha": sha256_file(Path(__file__))}, ["summary.json"])


if __name__ == "__main__":
    main()
