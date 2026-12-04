"""Compare E0–E6 and export a versioned measured Workbench release."""

from __future__ import annotations

import argparse
import gzip
import heapq
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml
from scipy import sparse
from scipy.stats import spearmanr

from aspd.multimodel.discovery.open_ended_cache import seal, sha, write_json
from aspd.multimodel.discovery.open_ended_clustering import (
    EPS,
    MODELS,
    embedding,
    heldout_matching,
    infer_nmf,
    jaccard,
    membership,
    nmf,
    pattern_metrics,
    physical_columns,
    present,
    sparse_text,
    spherical,
    split_sign,
    unit,
)
from aspd.multimodel.discovery.open_ended_features import load_profiles, trace_rows

METHODS = {
    "E0": "Text embeddings", "E1": "Shared gate activation", "E2": "Physical contributions",
    "E3": "Signed prediction attribution", "E4": "Multi-view attribution",
    "E5": "Sparse attribution NMF", "E6": "Shared-private attribution NMF",
}


def write_context(path, value):
    payload = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    with path.open("xb") as handle, gzip.GzipFile(filename="", mode="wb", fileobj=handle, mtime=0, compresslevel=3) as zipped:
        zipped.write(payload)


def matrix_for_views(views):
    return sparse.hstack(list(views.values()), format="csr") if len(views) > 1 else next(iter(views.values()))


def run_fit(views, fit, rank, cfg, seed, code):
    if code in ("E5", "E6"):
        scores, bases, groups = nmf(views, fit, rank, cfg["iterations"], seed, cfg["nmf_l1"],
                                    shared_private=code == "E6", private_weight=cfg["private_weight"])
    else:
        scores, centers = spherical(matrix_for_views(views), fit, rank, cfg["iterations"], seed)
        bounds = np.cumsum([0] + [x.shape[1] for x in views.values()])
        bases = {m: centers[:, bounds[i]:bounds[i+1]] for i, m in enumerate(views)}
        groups = [tuple(views)] * rank
    valid = np.logical_or.reduce([present(x) for x in views.values()])
    assignments, thresholds = membership(scores, fit, valid, overlapping=code in ("E5", "E6"),
                                         quantile=cfg["association_quantile"])
    return scores, bases, groups, assignments, thresholds


def class_quality(score, base, assignment, rows, views, code):
    if code in ("E5", "E6"):
        def error(x, w, h):
            gram = w @ w.T
            inner = np.sum((x @ w.T) * h)
            return float(x.multiply(x).sum() - 2 * inner + np.sum((h @ gram) * h))
        energy = sum(float(x[rows].multiply(x[rows]).sum()) for x in views.values())
        return float(1 - sum(error(x[rows], base[m], score[rows]) for m, x in views.items()) / max(energy, EPS))
    valid = rows[np.any(assignment[rows], axis=1)]
    return float(score[valid].max(axis=1).mean()) if len(valid) else 0.


def find_best(views, fit, dev, cfg, seed, code):
    trials = []
    best, best_key = None, None
    for rank in cfg["ranks"]:
        candidates = [run_fit(views, fit, rank, cfg, seed + i, code) for i in range(cfg["repeats"])]
        for i, current in enumerate(candidates):
            score, base, _, member, _ = current
            overlaps = [heldout_matching(member, other[3], fit, dev)
                        for j, other in enumerate(candidates) if j != i]
            stability = np.mean(overlaps, axis=0) if overlaps else np.zeros(rank)
            active = int(member[dev].any(axis=0).sum())
            quality = class_quality(score, base, member, dev, views, code)
            # Require broad occupancy and prefer reproducibility before reconstruction.
            key = (active / rank >= .75, float(stability.mean()), quality, -rank)
            trials.append({"rank": rank, "restart": i, "stability": key[1], "quality": quality,
                           "occupied_patterns": active})
            if best_key is None or key > best_key:
                best, best_key = (current, stability), key
    return best, trials


def nominal_view_masks(scores, bases, groups, memberships, thresholds, views, fit, dev, cfg, seed, code):
    view_masks, agreement, independent = {}, {}, {}
    for m, x in views.items():
        if code == "E6":
            inferred = infer_nmf({m: x}, {m: bases[m]}, cfg["iterations"], cfg["nmf_l1"], groups)
            view_masks[m] = (inferred >= thresholds) & (inferred > EPS) & present(x)[:, None]
        else:
            view_masks[m], _ = membership(np.asarray(x @ bases[m].T), fit, present(x),
                                          overlapping=False, quantile=0.)
        agreement[m] = np.diag(jaccard(memberships[dev], view_masks[m][dev]))
        independent_fit = run_fit({m: x}, fit, scores.shape[1], cfg, seed + 83, "E5" if code == "E6" else "E3")
        independent[m] = heldout_matching(memberships, independent_fit[3], fit, dev)
    return view_masks, agreement, independent


def representative(scores, member, dev, lexical, disagreement):
    own, rest = dev[member[dev]], dev[~member[dev]]
    ascending = own[np.argsort(scores[own], kind="stable")]
    contrast = rest[np.argsort(scores[rest], kind="stable")]
    diverse = []
    if len(ascending):
        todo = ascending[::-1][:100]
        diverse = [int(todo[0])]
        while len(diverse) < min(4, len(todo)):
            distances = (lexical[todo] @ lexical[diverse].T).toarray().max(axis=1)
            distances[np.isin(todo, diverse)] = np.inf
            diverse.append(int(todo[int(np.argmin(distances))]))
    return {"strong": ascending[-4:][::-1].tolist(), "weak": ascending[:4].tolist(),
            "negative": contrast[:4].tolist(), "diverse": diverse,
            "disagreement": sorted([i for i in dev if disagreement[i] > 0],
                                   key=lambda i: (-disagreement[i], -scores[i]))[:4]}


def as_columns(x, fit, cap):
    x, keep, energy = physical_columns(x, fit, cap)
    return unit(x), keep, energy


def patterns(code, label, views, names, fit, dev, cfg, seed, lexical, sources, confidence, contexts):
    ((scores, bases, groups, member, thresholds), stability), trials = find_best(views, fit, dev, cfg, seed, code)
    view_member, agreement, independent = ({}, {}, {})
    if code in ("E4", "E6"):
        view_member, agreement, independent = nominal_view_masks(
            scores, bases, groups, member, thresholds, views, fit, dev, cfg, seed, code)
    plot_input = sparse.csr_matrix(scores) if code in ("E5", "E6") else matrix_for_views(views)
    points, _ = embedding(plot_input, fit, 2, seed)
    if points.shape[1] == 1:
        points = np.column_stack([points[:, 0], np.zeros(len(points))])
    def identity(i):
        return contexts[i]["example"]["example_id"]
    pattern_rows, characteristics = [], set()
    component_specificity = []
    for j, group in enumerate(groups):
        by_view = {}
        mass = []
        for m in group:
            b = bases[m][j]
            top = np.argsort(-np.abs(b), kind="stable")[:8]
            by_view[m] = [{"id": names[m][idx], "weight": float(b[idx])} for idx in top if b[idx] != 0.]
            denom = float(np.abs(b).sum())
            if denom > 0:
                mass.append(float(np.abs(b[top]).sum() / denom))
            if code not in ("E0", "E1"):
                characteristics.update(item["id"].removesuffix("+").removesuffix("-") for item in by_view[m])
        component_specificity.append(float(np.mean(mass)) if mass else None)
        disagreement = (sum((v[:, j] != member[:, j]).astype(int) for v in view_member.values())
                        if view_member else np.zeros(len(scores), dtype=int))
        examples = representative(scores[:, j], member[:, j], dev, lexical, disagreement)
        pattern_rows.append({
            "id": f"{code}/{label}/{j+1:02}", "ordinal": j, "views": list(group),
            "stability": float(stability[j]),
            "recovery": {m: float(values[j]) for m, values in independent.items() if m in group},
            "agreement": {m: float(values[j]) for m, values in agreement.items() if m in group},
            "pairwiseAgreement": {m + "/" + n: float(jaccard(view_member[m][dev, j:j+1], view_member[n][dev, j:j+1])[0, 0])
                                  for i, m in enumerate(group) for n in group[i+1:] if m in view_member and n in view_member},
            "components": by_view, "examples": {key: [identity(i) for i in rows] for key, rows in examples.items()},
            "confidenceScoreSpearman": None,
        })
        if np.ptp(confidence[dev]) > 0 and np.ptp(scores[dev, j]) > 0:
            pattern_rows[-1]["confidenceScoreSpearman"] = float(spearmanr(confidence[dev], scores[dev, j]).statistic)
    metrics = pattern_metrics(member, scores, dev, lexical, confidence, component_specificity, sources)
    for row, metric in zip(pattern_rows, metrics, strict=True):
        row.update(metric)
    samples = [{"id": identity(i), "x": float(points[i, 0]), "y": float(points[i, 1]),
                "split": contexts[i]["example"]["split"], "scores": scores[i].round(7).tolist(),
                "memberships": np.flatnonzero(member[i]).tolist(),
                "viewMemberships": {m: np.flatnonzero(mask[i]).tolist() for m, mask in view_member.items()}}
               for i in range(len(contexts))]
    run = {"id": f"{code}/{label}", "method": code, "name": METHODS[code], "view": label,
           "rank": scores.shape[1], "patterns": pattern_rows, "samples": samples,
           "trials": trials, "developmentUnassigned": int((~member[dev].any(axis=1)).sum()),
           "developmentOverlaps": int((member[dev].sum(axis=1) > 1).sum()),
           "developmentQuality": class_quality(scores, bases, member, dev, views, code)}
    return run, characteristics, bases


def main():
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--profile", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--output-budget-bytes", type=int, required=True)
    parser.add_argument("--pilot-split", action="store_true", help="diagnostic subdivision of measured canary only")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    cfg = config["clustering"]
    summaries = [json.loads((path / "summary.json").read_text()) for path in args.profile]
    seed = config["seed"]
    contexts, lookup, vectors, names, provenance, registry, norms = load_profiles(args.profile)
    split = np.array([r["example"]["split"] for r in contexts])
    if args.pilot_split and set(split) == {"canary"}:
        order = np.random.default_rng(seed).permutation(len(contexts))
        fit, dev = np.sort(order[:192]), np.sort(order[192:])
        cfg = {**cfg, "ranks": [4, 8]}
    elif not args.pilot_split and set(split) == {"discovery", "development"}:
        fit, dev = np.flatnonzero(split == "discovery"), np.flatnonzero(split == "development")
    else:
        raise ValueError("expected discovery plus development, or an explicitly labeled canary diagnostic")
    if any(v["manifest"]["config_sha256"] != sha(args.config) for v in provenance.values()):
        raise ValueError("clustering and measurement configurations do not match")
    corpus = [r["example"]["prompt"] for r in contexts]
    sources = [r["document"]["source"] for r in contexts]
    confidence = {m: np.array([r["confidence"][m] for r in contexts]) for m in MODELS}
    avg_conf = np.mean(list(confidence.values()), axis=0)
    lexical, vocab = sparse_text(corpus, fit, 8192)
    text_embed, text_basis = embedding(lexical, fit, cfg["text_dimensions"], seed)
    output = args.output
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    (output / "contexts").mkdir()
    (output / "runs").mkdir()
    prefix = {
        "E0": {"text": ("text", {"text": sparse.csr_matrix(unit(text_embed))}, {"text": [f"svd/{j}" for j in range(text_embed.shape[1])]})},
        "E1": {"shared": ("gate", {}, {})},
        "E2": {m: ("contribution", {}, {}) for m in MODELS},
        "E3": {m: ("attribution", {}, {}) for m in MODELS},
        "E4": {"joint": ("attribution", {}, {})},
        "E5": {m: ("attribution", {}, {}) for m in MODELS},
        "E6": {"joint": ("attribution", {}, {})},
    }
    files, run_index, physical = [], [], defaultdict(set)
    np.savez_compressed(output / "text-basis.npz", basis=text_basis, terms=vocab)
    files.append("text-basis.npz")
    limited = {}
    for kind, by_view in vectors.items():
        for m, x in by_view.items():
            limit = 16384 if kind == "gate" else cfg["feature_columns_per_view"]
            xx, columns, energy = as_columns(x, fit, limit)
            limited[kind, m] = (xx, [names[kind][m][i] for i in columns], energy)
    del vectors
    lexical_membership = None
    for code, lanes in prefix.items():
        for lane, (kind, views, labels) in lanes.items():
            retained_energy = {}
            if kind != "text":
                keys = tuple(limited_key[1] for limited_key in limited if limited_key[0] == kind) if lane == "joint" else (lane,)
                for view in keys:
                    x, desc, fraction = limited[kind, view]
                    views[view] = split_sign(x) if code in ("E5", "E6") else x
                    labels[view] = ([name + "+" for name in desc] + [name + "-" for name in desc]
                                    if code in ("E5", "E6") else desc)
                    retained_energy[view] = fraction
            run, characteristic, bases = patterns(
                code, lane, views, labels, fit, dev, cfg, seed, lexical, sources,
                confidence.get(lane, avg_conf), contexts)
            base = f"runs/{code}-{lane}"
            rel, weight_path = base + ".json", base + ".npz"
            run["retainedDiscoveryEnergy"] = retained_energy
            matched = np.zeros((len(contexts), run["rank"]), dtype=bool)
            for i, record in enumerate(run["samples"]):
                matched[i, record["memberships"]] = True
            if code == "E0":
                lexical_membership = matched
            if lexical_membership is not None:
                observed = jaccard(matched[dev], lexical_membership[dev]).max(axis=1)
                rng = np.random.default_rng(seed + 103)
                baseline = np.mean([jaccard(matched[dev], lexical_membership[rng.permutation(dev)]).max(axis=1)
                                    for _ in range(32)], axis=0)
                for row, obs, null in zip(run["patterns"], observed, baseline, strict=True):
                    row["lexicalBaselineJaccard"] = float(obs)
                    row["lexicalShuffledJaccard"] = float(null)
            write_json(output / rel, run)
            np.savez_compressed(output / weight_path, **{m + "_bases": b for m, b in bases.items()},
                                **{m + "_features": names for m, names in labels.items()})
            files.extend([rel, weight_path])
            run_index.append({"id": run["id"], "method": code, "name": METHODS[code], "view": lane,
                              "path": rel, "sha256": sha(output / rel), "rank": run["rank"], "overlaps": run["developmentOverlaps"],
                              "unassigned": run["developmentUnassigned"], "quality": run["developmentQuality"],
                              "medianStability": float(np.median([r["stability"] for r in run["patterns"]]))})
            for component in characteristic:
                physical[component.split(".", 1)[0]].add(component)
            print(f"{code}/{lane}: {run['rank']} patterns, {run['developmentOverlaps']} overlapping held-out rows", flush=True)
    # Export only actual traces for the catalog's characteristic physical components.
    # The raw NPZ profiles retain every active component, including unexported ones.
    trace_index = defaultdict(list)
    characteristic = sorted(set().union(*physical.values()))
    for ident, (idx, path, rownum) in lookup.items():
        trace_index[path].append((ident, idx, rownum))
    context_hashes, top_examples = {}, defaultdict(list)
    export_bytes = sum((output / name).stat().st_size for name in files)
    for path, items in trace_index.items():
        with np.load(path) as array:
            codes = {component.rsplit("/", 1)[0] for component in characteristic}
            # Materialize a compressed matrix once instead of decompressing it for each trace.
            raw = {name: array[name] for name in array.files if "__" not in name or name.split("__", 1)[0] in codes}
            for ident, idx, rownum in items:
                row = contexts[idx]
                first, stop = raw["anchor_offsets"][rownum:rownum+2]
                gates = {}
                for site in ("pre", "mid"):
                    offsets = raw[site + "_offsets"][first:stop+1]
                    gates[site] = [[[int(g), float(a)] for g, a in zip(raw[site + "_ids"][left:right],
                                                                      raw[site + "_activation"][left:right], strict=True)]
                                   for left, right in zip(offsets[:-1], offsets[1:], strict=True)]
                traces = trace_rows(row, rownum, raw, characteristic, registry, norms)
                for component, hits in traces.items():
                    if hits:
                        best = max(hits, key=lambda hit: abs(hit[4]))
                        item = (abs(best[4]), ident, best[0], best[4])
                        heap = top_examples[component]
                        if len(heap) < 8:
                            heapq.heappush(heap, item)
                        else:
                            heapq.heappushpop(heap, item)
                rel = f"contexts/{ident}.json.gz"
                write_context(output / rel, {**row, "gates": gates, "traces": traces})
                export_bytes += (output / rel).stat().st_size
                if export_bytes > args.output_budget_bytes:
                    raise RuntimeError("Workbench release exceeds its storage budget")
                context_hashes[ident] = sha(output / rel)
                files.append(rel)
    metadata = {
        "schemaVersion": 1, "experiment": config["experiment_id"], "pilot": args.pilot_split,
        "attributionQualified": (all(s["canary_qualified"] for s in summaries) if args.pilot_split
                                 else all(v["manifest"]["canary_sha256"] for v in provenance.values())),
        "projectionPrecision": sorted({s.get("projection_precision", "native-bfloat16") for s in summaries}),
        "sampleCount": len(contexts), "fitCount": len(fit), "developmentCount": len(dev),
        "checkpoint": next(iter(provenance.values()))["manifest"]["checkpoint_sha256"],
        "runs": run_index, "contextCatalog": {r["example"]["example_id"]: r["example"]["prompt"][:140] for r in contexts},
        "profiles": {k: v["sha256"] for k, v in provenance.items()},
        "contextHashes": context_hashes, "contextFileSuffix": ".json.gz",
        "componentExamples": {component: [{"context": context, "anchorIndex": anchor_idx, "attribution": attr}
                                         for _, context, anchor_idx, attr in sorted(heap, reverse=True)]
                              for component, heap in top_examples.items()},
        "clusteringSeconds": time.monotonic() - started,
        "releaseBytesBeforeIndex": export_bytes,
        "scales": {"activation": 1.0, "contribution": 0.05, "attribution": 0.002},
    }
    write_json(output / "index.json", metadata)
    files.append("index.json")
    seal(output, {"stage": "automatic-behavior-discovery-candidates", "config_sha256": sha(args.config),
                  "profiles": metadata["profiles"], "pilot": args.pilot_split,
                  "source_sha256": sha(Path(__file__))}, files)


if __name__ == "__main__":
    main()
