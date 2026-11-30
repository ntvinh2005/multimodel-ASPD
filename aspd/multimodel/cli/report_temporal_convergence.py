"""Export the sealed Experiment B convergence pilot and frozen statistical audit."""

from __future__ import annotations

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np

from aspd.multimodel.cli.cluster_temporal_format import SUPPORT, THRESHOLD, distributions
from aspd.multimodel.cli.evaluate_temporal_convergence import (
    HEADS,
    MIN_INTERNAL_FRACTION,
    MIN_WITNESS_FAMILIES,
)
from aspd.multimodel.cli.evaluate_temporal_format import jsonl, seal, sealed
from aspd.multimodel.cli.export_temporal_month import copy_gzip
from aspd.multimodel.cli.summarize_temporal_month import independent_summary
from aspd.multimodel.discovery.shared_reference_ot import (
    complete_partition,
    dissimilarities,
    unit_reference,
)
from aspd.multimodel.posthoc.artifacts import write_json

CONTROLS = (
    "identity",
    "within_same",
    "cross_same",
    "field",
    "lexical_or_numeric",
    "day_number",
    "matched_norm",
)


def probe(train, labels, test, tlabels, foils):
    """Discovery-fitted linear scores. Evaluate only classes observed in discovery."""
    classes = np.unique(labels)
    basis = (labels[:, None] == classes).astype(np.float64)
    center = train.mean(0)
    x = train - center
    scale = max(1e-10, float(np.linalg.norm(x, ord="fro") ** 2 / len(x)))
    coeff = np.linalg.solve(x @ x.T + 0.10 * scale * np.eye(len(x)), basis - basis.mean(0))
    predicted = (test - center) @ x.T @ coeff + basis.mean(0)
    index = {key: i for i, key in enumerate(classes)}
    return [
        int(row[index[y]] > row[index[f]]) if y in index and f in index else None
        for row, y, f in zip(predicted, tlabels, foils, strict=True)
    ]


def probe_scores(discovery, confirm, cases):
    """Frozen site views and explicitly separated answer-format challenge."""
    views = {
        "source_L0": (0, 1),
        "source_last_pre_head": None,
        "v_input": None,
        "value": None,
        "message": None,
        "query_after_head": None,
        "mlp_write": None,
    }
    model = discovery[0]["model"]
    head_layer, _ = HEADS[model]
    views["source_last_pre_head"] = (head_layer - 1, 1)
    views["query_after_head"] = (head_layer, 3)
    rows = []
    with (
        np.load(discovery[2] / "vectors.npz") as train,
        np.load(confirm[2] / "vectors.npz") as test,
    ):
        pre = list(train["examples"])
        post = list(test["examples"])
        train_states, test_states = train["states"], test["states"]
        for site, sub in views.items():
            key = "states" if sub is not None else site
            z, t = (train_states, test_states) if key == "states" else (train[key], test[key])
            if sub is not None:
                z, t = z[:, sub[0], sub[1]], t[:, sub[0], sub[1]]
            elif key in ("v_input", "value"):

                def pool(array, ids):
                    lengths = [len(cases[i]["models"][model]["source"]) for i in ids]
                    return np.stack([x[:n].mean(0) for x, n in zip(array, lengths, strict=True)])

                z, t = pool(z, pre), pool(t, post)
            for fmt in ("day_first", "iso"):
                tr = [
                    i
                    for i in range(len(pre))
                    if cases[pre[i]]["format"] == fmt and cases[pre[i]]["role"] == "date"
                ]
                labels = np.asarray([cases[pre[i]]["label"] for i in tr])
                for destination in ("day_first", "iso"):
                    for context in (
                        "date",
                        "numeric_answer",
                        "field",
                        "code",
                        "day_number",
                        "verb",
                    ):
                        ta = [
                            i
                            for i in range(len(post))
                            if cases[post[i]]["format"] == destination
                            and cases[post[i]]["role"] == context
                        ]
                        if not ta:
                            continue
                        source = [cases[post[i]] for i in ta]
                        ranking = probe(
                            z[tr].astype(float),
                            labels,
                            t[ta].astype(float),
                            [r["label"] for r in source],
                            [r["foil"] for r in source],
                        )
                        scores = independent_summary(
                            (r["group"], x)
                            for r, x in zip(source, ranking, strict=True)
                            if x is not None
                        )
                        rows.append(
                            {
                                "model": model,
                                "site": site,
                                "train_format": fmt,
                                "test_format": destination,
                                "test_context": context,
                                "available": len(ta),
                                "scored": sum(x is not None for x in ranking),
                                "trained_months": np.unique(labels).tolist(),
                                "pair_ranking": scores,
                            }
                        )
    return rows


def value_geometry(source, cases, model):
    """Compare matched geometry immediately before and after the fixed V projection."""
    with np.load(source / "vectors.npz") as z:
        data = {}
        ids = z["examples"]
        for name in ("v_input", "value", "message"):
            vals = z[name]
            groups = defaultdict(dict)
            for ident, value in zip(ids, vals, strict=True):
                r = cases[ident]
                if r["role"] == "date":
                    if name != "message":
                        n = len(r["models"][model]["source"])
                        value = value[:n].mean(0)
                    groups[r["group"]][r["format"], r["label"]] = value
            measures = {}
            for group, entries in groups.items():
                a, b = sorted(m for fmt, m in entries if fmt == "day_first")
                left = entries["day_first", b] - entries["day_first", a]
                right = entries["iso", b] - entries["iso", a]
                semantic = (np.linalg.norm(left) + np.linalg.norm(right)) / 2
                surface = (
                    sum(np.linalg.norm(entries["day_first", m] - entries["iso", m]) for m in (a, b))
                    / 2
                )
                measures[group] = (
                    float(left @ right / (np.linalg.norm(left) * np.linalg.norm(right) + 1e-12)),
                    float(surface / (semantic + 1e-12)),
                )
            data[name] = measures
    report = {}
    for target, baseline in (("value", "v_input"), ("message", "value")):
        report[f"{target}_minus_{baseline}"] = {
            stat: independent_summary(
                (group, data[target][group][j] - ref[j]) for group, ref in data[baseline].items()
            )
            for j, stat in enumerate(("month_direction_cos", "format_shift_over_month_separation"))
        }
    return report


def export_focus_vectors(source, cases, output):
    """Publish raw confirmation vectors on the preregistered causal sites."""
    layers = sorted({*json.loads((source / "plan.json").read_text())["layers"]})
    with np.load(source / "vectors.npz") as archive:
        ids = archive["examples"]
        core = [i for i, key in enumerate(ids) if cases[key]["role"] == "date"]
        # Separate source-site states from high-volume all-layer data.
        all_states = archive["states"]
        payload = {
            name: archive[name][core]
            for name in ("v_input", "value", "message", "attention_write", "mlp_input", "mlp_write")
        }
        np.savez_compressed(
            output,
            examples=ids[core],
            layers=np.asarray(layers),
            states=all_states[core][:, layers],
            **payload,
        )


def floors(rows):
    result = {}
    items = defaultdict(list)
    for r in rows:
        if r["arm"] == "cross_changed":
            items[r["source_layer"], r["mode"], r["format"]].append(r)
    for key, block in items.items():
        result[key] = {
            "message_above_floor_fraction": sum(
                r["message_norm"] > 160 * max(1e-7, r["capture_batch_v_difference"]) for r in block
            )
            / len(block),
            "restore_last": independent_summary(
                (r["group"], r["message_fraction"] - r["restored_last_message_fraction"])
                for r in block
                if r["message_fraction"] is not None
                and r["restored_last_message_fraction"] is not None
            ),
        }
    return result


def qualification(summary, noise):
    rows = []
    for r in summary:
        f = noise[r["source_layer"], r["mode"], r["format"]]
        reasons = []
        for label in ("message_fraction", "mlp_fraction"):
            stat = r["comparisons"][label]
            cross = stat["cross_changed"]
            if (
                cross["n"] < MIN_WITNESS_FAMILIES
                or not cross["ci95"]
                or cross["ci95"][0] <= MIN_INTERNAL_FRACTION
            ):
                reasons.append(label + ": signed effect or support")
            for control in CONTROLS:
                comparison = stat.get("cross_changed_minus_" + control, {})
                if not comparison.get("ci95") or comparison["ci95"][0] <= 0:
                    reasons.append(label + ": " + control)
            if (
                not stat["within_changed"]["ci95"]
                or stat["within_changed"]["ci95"][0] <= MIN_INTERNAL_FRACTION
            ):
                reasons.append(label + ": within-format reference")
        if r["max_identity_floor"] > 1e-5 or f["message_above_floor_fraction"] < 0.90:
            reasons.append("numerical reliability")
        rows.append(
            {
                **{k: r[k] for k in ("source_layer", "format", "mode")},
                **f,
                "meets_directional_rule": not reasons,
                "failed": reasons,
            }
        )
    return rows


def artifact(root, context):
    m, sha = sealed(root)
    if m.get("preparedSha", m.get("preparedSha256")) != context:
        raise ValueError(f"preparation mismatch under {root}")
    return m, sha, root


def ot_audit(discovery, heldout):
    """Screen roles on discovery before fitting OT. Held-out counts are an audit."""
    desc = list(jsonl(discovery / "components.jsonl"))
    rows = [list(jsonl(root / "cases.jsonl")) for root in (discovery, heldout)]
    plan = json.loads((discovery / "plan.json").read_text())
    evidence = json.loads((discovery / "summary.json").read_text())
    role_eligible = set()
    nomination_ids = sorted({r["id"] for r in plan})
    for row in evidence:
        summary = row["measures_absolute_minus_control"]
        score = [summary[key]["matched"] for key in ("message_fraction", "mlp_fraction")]
        if all(x["n"] >= 3 and x["ci95"][0] > 0 for x in score):
            role_eligible.add(row["id"])
    sets = []
    for root, anchors in zip((discovery, heldout), rows, strict=True):
        with np.load(root / "observations.npz") as z:
            if z["anchors"].tolist() != [r["anchors"]["month_end"] for r in anchors]:
                raise ValueError("component OT readout anchors are out of order")
            # Use raw write magnitude for probability masses and count each family once.
            sets.append(
                (distributions(desc, anchors, z["coefficient"]), unit_reference(z["reference"]))
            )
    d, v = sets[0]
    c, w = sets[1]
    order = sorted(i for i in role_eligible if d[i][1] >= SUPPORT)
    D = dissimilarities([d[i][0] for i in order], v)
    partition = complete_partition(D, THRESHOLD)[1] if len(order) > 1 else [[0]] if order else []
    seen = [c[i][1] for i in order]
    groups = []
    for g in partition:
        ids = [order[i] for i in g]
        valid = all(c[i][1] >= 10 for i in ids)
        h = dissimilarities([c[i][0] for i in ids], w) if valid else None
        groups.append(
            {
                "components": ids,
                "discovery_diameter": float(D[np.ix_(g, g)].max()),
                "confirmation_diameter": float(h.max()) if h is not None else None,
            }
        )
    return {
        "support": SUPPORT,
        "threshold": THRESHOLD,
        "discovery_matched_role_candidates": sorted(role_eligible),
        "pilot_partition": groups,
        "order": order,
        "distance": D.tolist(),
        "independent_nonzero_groups": {
            i: {"discovery": d[i][1], "confirmation": c[i][1]} for i in nomination_ids
        },
        "meets_catalog_coverage": bool(seen and min(seen) >= 10 and np.mean(seen) >= 20),
        "mean_heldout_count": float(np.mean(seen)) if seen else None,
        "interpretation": "Distance and contribution support are exploratory even if a cluster meets coverage.",
    }


def native_bundle(prepared, prefix, output, sha, cases):
    for s in ("discovery", "heldout"):
        copy_gzip(prepared / f"{s}.jsonl", output / f"design-{s}.jsonl.gz")
    shutil.copyfile(prepared / "design.json", output / "design.json")
    checks = {}
    probes, quals = [], []
    geometry = {}
    for model in HEADS:
        ds = artifact(Path(f"{prefix}-discovery-{model}"), sha)
        hs = artifact(Path(f"{prefix}-confirmation-{model}"), sha)
        if hs[0]["discoverySha"] != ds[1] or ds[0]["model"] != model or hs[0]["model"] != model:
            raise ValueError("confirmation did not use the frozen model plan")
        probes.extend(probe_scores(ds, hs, cases))
        geometry[model] = value_geometry(hs[2], cases, model)
        for label, (manifest, digest, root) in zip(
            ("discovery", "confirmation"), (ds, hs), strict=True
        ):
            checks[root.name] = {
                "seal": digest,
                "manifest": manifest,
                "bytes": sum(f.stat().st_size for f in root.iterdir() if f.is_file()),
            }
            for name in ("profile", "summary", "plan"):
                shutil.copyfile(root / f"{name}.json", output / f"{model}-{label}-{name}.json")
            for name in ("interventions", "behavior"):
                copy_gzip(root / f"{name}.jsonl", output / f"{model}-{label}-{name}.jsonl.gz")
            if label == "confirmation":
                export_focus_vectors(root, cases, output / f"{model}-confirmation-raw-vectors.npz")
                s = json.loads((root / "summary.json").read_text())
                quals.extend(
                    {"model": model, **row}
                    for row in qualification(s, floors(jsonl(root / "interventions.jsonl")))
                )
    write_json(output / "frozen-probes.json", probes)
    write_json(output / "paired-value-geometry.json", geometry)
    write_json(output / "directional-qualification.json", quals)
    return checks


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for v in ("prepared", "prefix", "output", "aspd_discovery", "aspd_heldout", "native_snapshot"):
        p.add_argument("--" + v.replace("_", "-"), type=Path)
    a = p.parse_args()
    _, sha = sealed(a.prepared)
    cases = {
        r["id"]: r
        for split in ("discovery", "heldout")
        for r in jsonl(a.prepared / f"{split}.jsonl")
    }
    a.output.mkdir(exist_ok=False)
    if a.native_snapshot:
        snapshot, _, _ = artifact(a.native_snapshot, sha)
        if "native_vectors" not in snapshot:
            raise ValueError("not a standalone native analysis snapshot")
        for filename in snapshot["artifacts"]:
            if filename != "source-artifacts.json":
                shutil.copyfile(a.native_snapshot / filename, a.output / filename)
        checks = json.loads((a.native_snapshot / "source-artifacts.json").read_text())
    else:
        checks = native_bundle(a.prepared, a.prefix, a.output, sha, cases)
    for model in HEADS:
        hs = next(
            v["seal"]
            for v in checks.values()
            if (v["manifest"].get("model"), v["manifest"].get("split")) == (model, "heldout")
        )
        answer_root = Path(f"{a.prefix}-answers-{model}")
        if (answer_root / "COMPLETE").exists():
            am, ad, _ = artifact(answer_root, sha)
            if am["confirmationSha"] != hs or am["model"] != model:
                raise ValueError("answer-style control used another native cohort")
            checks[answer_root.name] = {
                "seal": ad,
                "manifest": am,
                "bytes": sum(f.stat().st_size for f in answer_root.iterdir() if f.is_file()),
            }
            copy_gzip(
                answer_root / "interventions.jsonl",
                a.output / f"{model}-answer-style-interventions.jsonl.gz",
            )
            shutil.copyfile(
                answer_root / "summary.json", a.output / f"{model}-answer-style-summary.json"
            )

    for label, root in (("discovery", a.aspd_discovery), ("confirmation", a.aspd_heldout)):
        if root is None:
            continue
        m, dig, _ = artifact(root, sha)
        checks[root.name] = {
            "seal": dig,
            "manifest": m,
            "bytes": sum(f.stat().st_size for f in root.iterdir() if f.is_file()),
        }
        for name in ("components", "cases", "interventions", "taylor"):
            copy_gzip(root / f"{name}.jsonl", a.output / f"aspd-{label}-{name}.jsonl.gz")
        for name in ("summary", "plan", "pools"):
            shutil.copyfile(root / f"{name}.json", a.output / f"aspd-{label}-{name}.json")
        shutil.copyfile(root / "observations.npz", a.output / f"aspd-{label}-observations.npz")
    if a.aspd_discovery and a.aspd_heldout:
        write_json(a.output / "aspd-ot-audit.json", ot_audit(a.aspd_discovery, a.aspd_heldout))
    write_json(a.output / "source-artifacts.json", checks)
    seal(
        a.output,
        {
            "dataset": "temporal-experiment-b-convergence-v1",
            "preparedSha256": sha,
            "native_vectors": True,
            "native_vector_policy": "Core raw vectors at causal sites and all per-case intervention and answer readouts published. Full all-layer tensors remain in sealed native runs.",
        },
        sorted(p.name for p in a.output.iterdir()),
    )


if __name__ == "__main__":
    main()
