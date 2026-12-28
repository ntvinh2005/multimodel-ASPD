"""Original Q1 native component removal, with discovery-frozen functional labels."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .attribute import margin
from .audit import git_sha, sha256, write_json
from .cases import case_id, excluded_input_ids
from .core import frozen_gates, legacy_modules
from .discover import norm_state_sha, tensor_state_sha


def margin_digits(logits, winner, query):
    q = logits[:, query, :10].float()
    top = q.gather(-1, winner).squeeze(-1)
    other = q.masked_fill(torch.zeros_like(q, dtype=torch.bool).scatter_(-1, winner, True), float("-inf")).max(-1).values
    return top - other


def sample_inputs(task, n, split, seed, excluded=()):
    """Canonical CPU sampling of the existing task; no new dataset/task recipe."""
    gen = torch.Generator().manual_seed(seed)
    excluded = set(excluded)
    kept, seen = [], set()
    while len(kept) < n:
        sample = task.sample(n, split, gen, torch.device("cpu"))
        tokens = task.tokens(sample)
        for row in tokens:
            identity = case_id(row[:5].flip(0), row[6:11].flip(0))
            if identity not in excluded and identity not in seen:
                kept.append(row)
                seen.add(identity)
                if len(kept) == n:
                    break
    return torch.stack(kept)


def input_record(tokens, split, seed):
    return dict(input_ids=tokens.tolist(), split=split, seed=seed,
                independent_input_rows=len(tokens), distinct_input_sequences=len(torch.unique(tokens, dim=0)))


@torch.no_grad()
def all_gates(world, enc, S0, tokens, pool=512):
    parts = {p: [] for p in world.sites}
    for start in range(0, len(tokens), pool):
        g = frozen_gates(world, enc, S0, tokens[start:start + pool].to(world.dev))
        for site in world.sites:
            parts[site].append(g[site])
    return {site: torch.cat(values) for site, values in parts.items()}


@torch.no_grad()
def frozen_labels(task, tokens, gates):
    """The archived maximum binary AUROC label and >=.90 threshold, on discovery."""
    D, E = tokens[:, :5].flip(1), tokens[:, 6:11].flip(1)
    names, fams, pos, neg = task.cells(dict(D=D, E=E))
    labels = []
    for site, gate in gates.items():
        dev = gate.device
        positive, negative = pos.to(dev), neg.to(dev)
        flat = gate.flatten(0, 1).float()
        auc = (.5 * (1 + positive.T @ flat / positive.sum(0).clamp_min(1)[:, None]
                     - negative.T @ flat / negative.sum(0).clamp_min(1)[:, None])).T
        best_auc, cell = auc.max(-1)
        for feature in (best_auc >= .9).nonzero().flatten().tolist():
            c = int(cell[feature])
            labels.append(dict(site=site, feature=feature, cell_index=c, cell=names[c], family=fams[c],
                               discovery_auroc=float(best_auc[feature]),
                               discovery_firing_inputs=int(gate[..., feature].any(1).sum())))
    return dict(names=names, families=fams, labels=labels, label_split="discovery",
                label_threshold=.90, status="FUNCTIONAL_ASSOCIATION_CANDIDATES_NOT_MEMBERSHIP")


def paired_statistics(values):
    values = np.asarray(values, dtype=np.float64)
    n = len(values)
    if n < 2:
        return dict(n=n, mean=float(values.mean()) if n else None, std=None, normal95=None, normal99_lower=None)
    mean, sd = float(values.mean()), float(values.std(ddof=1))
    se = sd / n ** .5
    return dict(n=n, mean=mean, std=sd, normal95=[mean - 1.96 * se, mean + 1.96 * se], normal99_lower=mean - 2.58 * se)


@torch.no_grad()
def feature_effects(world, comps, model, tokens, gates, labels, tested, random_vectors):
    """Exact archived e_feat/e_learn/e_rand edits and original global-margin endpoint."""
    tap = world.taps[model]
    clean = tap.run(tokens)[0]
    winner = clean[:, world.task.QUERY, world.task.ANS].argmax(-1, keepdim=True)
    m0 = margin(clean, winner, world.task.QUERY)
    repeated = tap.run(tokens, edit=lambda j, inp, out: out - 0.0 * out)[0]
    floor = float((margin_digits(repeated, winner, world.task.QUERY) - margin_digits(clean, winner, world.task.QUERY)).abs().max())
    clean_margin = float(m0.mean())
    rows, raw = [], {}
    for label in labels:
        site, feature = label["site"], label["feature"]
        if feature not in tested[site]:
            continue
        g = gates[site][..., feature]
        sel = g.any(1)
        rates = gates[site].float().mean((0, 1))
        others = [i for i in tested[site] if i != feature]
        control = min(others, key=lambda i: (abs(float(rates[i] - rates[feature])), i)) if others else feature
        delta = {}
        for mode in ("feature", "learned", "random"):
            def edit(matrix, x, output, mode=mode, site=site, feature=feature, control=control, g=g):
                if world.site_of[matrix[1]] != site:
                    return None
                key = f"{model}|{matrix[0]}|{matrix[1]}"
                selected = control if mode == "learned" else feature
                coefficient = g * (x.float() @ comps.V[key][selected])
                unit = random_vectors[matrix] if mode == "random" else comps.unit_u(key)[selected]
                if mode == "random":
                    coefficient = coefficient.abs()
                return output - (coefficient[..., None] * unit).to(output.dtype)
            edited = tap.run(tokens, edit=edit)[0]
            delta[mode] = (m0 - margin(edited, winner, world.task.QUERY))[sel].cpu().numpy()
        stats = {name: paired_statistics(values) for name, values in delta.items()}
        against = {name: paired_statistics(delta["feature"] - delta[name]) for name in ("learned", "random")}
        used = (against["learned"]["normal99_lower"] is not None and against["learned"]["normal99_lower"] > 0
                and against["random"]["normal99_lower"] > 0 and stats["feature"]["mean"] >= 10 * max(1e-6, floor))
        row = dict(**label, model=model, control_feature=control, firing_inputs=int(sel.sum()),
                   kappa=stats["feature"]["mean"], kappa_relative=stats["feature"]["mean"] / clean_margin,
                   clean_margin=clean_margin, numerical_floor=floor, used=bool(used),
                   effects=stats, paired_effects=against,
                   intervention="native parameter contribution subtraction, recipient gates frozen, whole context")
        rows.append(row)
        raw[f"{site}:{feature}"] = dict(input_indices=sel.cpu(), **{name: torch.from_numpy(values) for name, values in delta.items()})
    return rows, raw


def two_class_auc(positive, negative):
    if not len(positive) or not len(negative):
        return None
    p, n = np.asarray(positive), np.asarray(negative)
    return float((p[:, None] > n).mean() + .5 * (p[:, None] == n).mean())


def q1_summary(rows, task, specs, stage0):
    """Unchanged Q1 thresholds; separate literal historical and qualified references."""
    for row in rows:
        row["historical_gamma"] = task.gamma(row["family"], specs[row["model"]], stage0.get(str(row["model"])))
        # The native test does not independently establish absence of nine_below;
        # weak native propagation effects also prevent strict absence labels.
        row["qualified_gamma"] = None if row["historical_gamma"] == 0 else row["historical_gamma"]
    token = [r for r in rows if r["family"] == "token" and r["site"] == "PRE"]
    found = len({r["cell"] for r in token})
    qa = sum(r["used"] for r in token) / len(token) if token else None
    keys = sorted({(r["site"], r["feature"]) for r in rows if r["family"] in task.planted_families})
    within, negative_pairs = [], 0
    for key in keys:
        records = [r for r in rows if (r["site"], r["feature"]) == key]
        positives = [r["kappa_relative"] for r in records if r["historical_gamma"] == 1]
        negatives = [r["kappa_relative"] for r in records if r["historical_gamma"] == 0]
        auc = two_class_auc(positives, negatives)
        if auc is not None:
            within.append(dict(site=key[0], feature=key[1], family=records[0]["family"], auroc=auc,
                               positive_models=len(positives), presumed_negative_models=len(negatives)))
            negative_pairs += len(negatives)
    negatives = [r for r in rows if r["historical_gamma"] == 0]
    qb = float(np.mean([r["auroc"] for r in within])) if within else None
    qc = sum(r["used"] for r in negatives) / len(negatives) if negatives else None
    return dict(Q1a=dict(positive_entries=len(token), covered_token_cells=found, required_cells=13,
                         positive_control_share=qa, threshold=.95, passed=bool(found == 13 and qa is not None and qa >= .95)),
                Q1b_historical_reference=dict(within_feature_auroc=qb, threshold=.90, qualifying_features=len(within),
                    negative_feature_model_pairs=negative_pairs, distinct_presumed_negative_models=len({r["model"] for r in negatives}),
                    minimum_features=5, minimum_negative_pairs=20, per_feature=within,
                    passed=bool(len(within) >= 5 and negative_pairs >= 20 and qb is not None and qb >= .90)),
                Q1c_historical_reference=dict(false_positive_rate=qc, threshold=.05, negative_pairs=len(negatives),
                    false_positive_count=sum(r["used"] for r in negatives),
                    passed=bool(len(negatives) >= 20 and qc is not None and qc <= .05)),
                Q1b_qualified_reference=dict(status="INSUFFICIENTLY_POWERED", verified_negative_models=0,
                    reason="M7/M8 show partial native effects; nine_below lacks an independent absence reference"),
                Q1c_qualified_reference=dict(status="INSUFFICIENTLY_POWERED", verified_negative_pairs=0),
                Q1d=dict(status="NOT_ESTABLISHED", independent_dictionary_seeds=1, required_seeds=3, threshold=.80),
                uncertainty="Per-feature effects use original input-level 99% normal lower bounds; correlated features and two presumed negative networks do not establish population-wide precision.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive-root", type=Path, required=True)
    p.add_argument("--code-root", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--checkpoint-sha256", required=True)
    p.add_argument("--stage", choices=["discovery", "confirmation"], required=True)
    p.add_argument("--labels", type=Path)
    p.add_argument("--labels-sha256")
    p.add_argument("--exclude-inputs", action="append", type=Path, default=[])
    p.add_argument("--n-inputs", type=int, default=4096)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], required=True)
    a = p.parse_args()
    torch.set_num_threads(2)
    if a.out.exists():
        raise SystemExit(f"refusing to overwrite {a.out}")
    assert sha256(a.checkpoint) == a.checkpoint_sha256
    if a.device == "cuda" and (not torch.cuda.is_available() or torch.cuda.device_count() != 1):
        raise SystemExit("exactly one allocated GPU must be visible")
    _, EV = legacy_modules(a.code_root)
    st, world, enc, _, comps = EV.load_state(str(a.archive_root / "runs/nat_v1"), str(a.checkpoint), torch.device(a.device))
    excluded = set()
    for path in a.exclude_inputs:
        excluded.update(excluded_input_ids(json.loads(path.read_text())))
    seed = 2026122902 if a.stage == "discovery" else 2026122903
    tokens = sample_inputs(world.task, a.n_inputs, a.stage, seed, excluded)
    gates = all_gates(world, enc, st["S0"], tokens, st["args"]["B"])
    a.out.mkdir(parents=True)
    write_json(a.out / "inputs.json", input_record(tokens, a.stage, seed))
    provenance = dict(analysis_git_commit=git_sha(), checkpoint=str(a.checkpoint), checkpoint_sha256=a.checkpoint_sha256,
                      encoder_sha256=tensor_state_sha(st["enc"]), normalization_sha256=norm_state_sha(st["norm"]),
                      pipeline_sha256=sha256(a.code_root / "pipeline.py"), tokenizer_sha256=sha256(a.code_root / "data.py"),
                      input_sha256=sha256(a.out / "inputs.json"), split=a.stage, seed=seed, inputs=len(tokens))
    if a.stage == "discovery":
        labels = frozen_labels(world.task, tokens, gates)
        write_json(a.out / "labels.json", dict(**provenance, **labels, membership_labels_read=False))
        print(f"SEALED discovery labels: {len(labels['labels'])}, SHA {sha256(a.out / 'labels.json')}", flush=True)
        return
    assert a.labels and a.labels_sha256 and sha256(a.labels) == a.labels_sha256
    sealed = json.loads(a.labels.read_text())
    for key in ("encoder_sha256", "normalization_sha256", "pipeline_sha256", "tokenizer_sha256"):
        assert sealed[key] == provenance[key]
    assert sealed["label_split"] == "discovery"
    if not excluded:
        raise SystemExit("confirmation requires known-input exclusions")
    # Restrict expensive interventions to families entering Q1a/b/c; the control
    # pool still contains every sufficiently firing feature, labelled or not.
    labels = [r for r in sealed["labels"] if r["family"] == "token" or r["family"] in world.task.planted_families]
    tested = {site: (gate.any(1).sum(0) >= 20).nonzero().flatten().tolist() for site, gate in gates.items()}
    rg = torch.Generator(device=world.dev).manual_seed(31)
    all_rows = []
    for model in world.models:
        random = {}
        for matrix in world.taps[model].mats:
            key = f"{model}|{matrix[0]}|{matrix[1]}"
            random[matrix] = F.normalize(torch.randn(comps.U[key].shape[1], device=world.dev, generator=rg), dim=0)
        rows, raw = feature_effects(world, comps, model, tokens.to(world.dev), gates, labels, tested, random)
        all_rows.extend(rows)
        # Compact float32 input-level data, retained on server with checksum.
        torch.save(raw, a.out / f"raw_model_{model:02d}.pt")
        write_json(a.out / f"model_{model:02d}.json", rows)
        print(f"COMPLETE Q1 M{model}: {len(rows)} features", flush=True)
    stage0 = json.loads((a.archive_root / "runs/nat_v1/stage0_report.json").read_text())
    summary = q1_summary(all_rows, world.task, world.pop, stage0)
    write_json(a.out / "q1.json", dict(**provenance, labels_sha256=a.labels_sha256, summary=summary, rows=all_rows,
        raw_artifacts={str(path): sha256(path) for path in sorted(a.out.glob('raw_model_*.pt'))},
        tested_features=tested, excluded_inputs=len(excluded),
        scope="original Q1 margin, support, controls and thresholds; discovery-frozen labels; nat_v1 seed0"))
    with (a.out / "attribution.csv").open("w", newline="") as f:
        fields = ["model", "site", "feature", "family", "cell", "firing_inputs", "kappa", "kappa_relative", "used", "historical_gamma", "qualified_gamma"]
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_rows)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
