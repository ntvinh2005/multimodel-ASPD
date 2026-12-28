"""Model-specific native effects of sealed function-selected component groups."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .audit import git_sha, sha256, write_json
from .cases import matched_cases
from .core import coefficient_change_parts, frozen_gates, group_edit, legacy_modules
from .discover import norm_state_sha, tensor_state_sha


def describe(values):
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(2804)
    samples = values[rng.integers(len(values), size=(2000, len(values)))].mean(1)
    return dict(mean=float(values.mean()), ci95=np.quantile(samples, [.025, .975]).tolist(),
                normal99_lower=float(values.mean() - 2.58 * values.std(ddof=1) / len(values) ** .5), n=len(values))


def controls_for(candidate, mechanism, sites, C):
    selected = {p: sorted({r["feature"] for r in candidate["candidates"][mechanism] if r["site"] == p}) for p in sites}
    excluded = {p: {r["feature"] for rows in candidate["candidates"].values() for r in rows if r["site"] == p} for p in sites}
    controls = {}
    for p in sites:
        scores = candidate["gate_function_associations"][mechanism][p]
        pool = sorted((i for i in range(C) if i not in excluded[p]), key=lambda i: (scores[i], i))
        if len(pool) < len(selected[p]):
            raise RuntimeError("insufficient disjoint low-association parameter controls")
        controls[p] = pool[:len(selected[p])]
    return selected, controls


def margin(logits, original, query):
    q = logits[:, query, :10].float()
    score = q.gather(-1, original).squeeze(-1)
    alternatives = q.masked_fill(torch.zeros_like(q, dtype=torch.bool).scatter_(-1, original, True), float("-inf"))
    return (score - alternatives.max(-1).values).mean(1)


@torch.no_grad()
def parameter_contributions(tap, comps, gates, selected, xy, batch, target_token):
    """Exact conditional beta and unconditional q/rho, never a mechanism label."""
    rows = []
    for matrix in tap.mats:
        site = tap.site_of[matrix[1]]
        indices = selected.get(site, [])
        if not indices:
            continue
        key = f"{tap.n}|{matrix[0]}|{matrix[1]}"
        X, Y = xy[matrix]
        gate = gates[site].reshape(len(X), -1)
        coefficient = (X.float() @ comps.V[key].T) * gate
        squared = coefficient.square() * comps.unit_u(key).square().sum(-1)
        q_all = squared.mean(0).sqrt()
        sigma = float((Y.float() - Y.float().mean(0)).square().sum(1).mean().sqrt())
        output_rms = float(Y.float().square().sum(1).mean().sqrt())
        for feature in indices:
            active = gate[:, feature].bool()
            conditional = float(squared[active, feature].mean().sqrt()) if active.any() else None
            query_coeff = coefficient[:, feature].view(batch, -1)[:, target_token]
            rows.append(dict(model=tap.n, layer=matrix[0], matrix=matrix[1], site=site, feature=feature,
                             gate_firing_share=float(active.float().mean()),
                             conditional_component_rms=conditional, unconditional_q=float(q_all[feature]),
                             centered_matrix_output_rms=sigma, matrix_output_rms=output_rms,
                             beta=conditional / sigma if conditional is not None and sigma > 1e-12 else None,
                             rho=float(q_all[feature] / q_all.sum()) if q_all.sum() > 0 else None,
                             target_token_coefficient_rms=float(query_coeff.square().mean().sqrt()),
                             distribution="matched arithmetic contexts, all sequence tokens",
                             interpretation="parameter contribution, not causal membership"))
    return rows


@torch.no_grad()
def group_effects(world, comps, model, cases, gates, selected, controls):
    """Recipient-group necessity and matched changed/same-computation clamping."""
    tap = world.taps[model]
    dev = world.dev
    D = cases["D"]
    tokens = {name: world.task.tokens(dict(D=D.to(dev), E=cases[name].to(dev))) for name in ("ER", "EC", "ES")}
    logits, xy = {}, {}
    for name, x in tokens.items():
        logits[name], _, xy[name] = tap.run(x, want_xy=True)
    # The same mathematical task variables are used for every model. No model
    # membership labels or source-group assumptions enter effect computation.
    import data
    digit = cases["digit"]
    q = data.qpos(digit)
    yr = data.labels(D, cases["ER"], "sum")[:, digit].to(dev)
    yc = data.labels(D, cases["EC"], "sum")[:, digit].to(dev)
    arange = torch.arange(len(D), device=dev)
    clean = logits["ER"]
    winner = clean[:, world.task.QUERY, :10].argmax(-1, keepdim=True)
    clean_margin = margin(clean, winner, world.task.QUERY)

    def preference(lg):
        return lg[arange, q, yr] - lg[arange, q, yc]

    clean_preference = preference(clean)
    contributions = parameter_contributions(tap, comps, gates["ER"], selected, xy["ER"], len(D), q)
    donor = {}
    donor_read = {}
    for name in ("EC", "ES"):
        donor[name] = {}
        donor_read[name] = {}
        for matrix in tap.mats:
            p = world.site_of[matrix[1]]
            indices = selected[p]
            if not indices:
                continue
            key = f"{model}|{matrix[0]}|{matrix[1]}"
            x = xy[name][matrix][0].view(len(D), tokens[name].shape[1], -1)
            native_read = x.float() @ comps.V[key][indices].T
            donor[name][matrix] = native_read * gates[name][p][..., indices]
            donor_read[name][matrix] = native_read * gates["ER"][p][..., indices]
    for row in contributions:
        matrix = (row["layer"], row["matrix"])
        feature = row["feature"]
        key = f"{model}|{matrix[0]}|{matrix[1]}"
        readings = {name: (xy[name][matrix][0].view(len(D), tokens[name].shape[1], -1)[:, q].float()
                           @ comps.V[key][feature]) for name in ("ER", "EC", "ES")}
        parts = coefficient_change_parts(readings["ER"], readings["EC"],
                  gates["ER"][row["site"]][:, q, feature], gates["EC"][row["site"]][:, q, feature])
        row["coefficient_change_rms"] = {k: float(v.square().mean().sqrt()) for k, v in parts.items()}
        read_control = gates["ER"][row["site"]][:, q, feature] * (readings["ES"] - readings["ER"])
        row["same_carry_native_read_change_rms"] = float(read_control.square().mean().sqrt())
    random_vectors = {}
    for index, matrix in enumerate(tap.mats):
        key = f"{model}|{matrix[0]}|{matrix[1]}"
        z = torch.randn(comps.U[key].shape[1], generator=torch.Generator().manual_seed(31 + model * 100 + index)).to(dev)
        random_vectors[matrix] = z / z.norm().clamp_min(1e-12)
    effects = {}
    raw = {}
    for mode in ("ablate", "learned_control", "norm_control", "random_control", "changed_donor", "same_donor",
                 "read_changed_donor", "read_same_donor"):
        if mode.endswith("donor"):
            donor_table = donor_read if mode.startswith("read_") else donor
            callback = group_edit(comps, model, world.site_of, gates["ER"], selected, mode="clamp",
                                  donor_coefficients=donor_table["EC" if "changed" in mode else "ES"])
        else:
            callback = group_edit(comps, model, world.site_of, gates["ER"], selected, mode=mode,
                                  control_features=controls, random_vectors=random_vectors)
        edited = tap.run(tokens["ER"], edit=callback)[0]
        raw[mode] = dict(margin_drop=(clean_margin - margin(edited, winner, world.task.QUERY)).cpu().tolist(),
                         target_preference_drop=(clean_preference - preference(edited)).cpu().tolist(),
                         target_preference=preference(edited).cpu().tolist(),
                         target_accuracy=(edited[:, q].argmax(-1) == yr).float().cpu().tolist())
        effects[mode] = dict(margin_drop=describe(raw[mode]["margin_drop"]),
                             target_preference_drop=describe(raw[mode]["target_preference_drop"]),
                             target_accuracy=describe(raw[mode]["target_accuracy"]))
    evidence = {}
    for control in ("learned_control", "norm_control", "random_control"):
        evidence[f"ablation_minus_{control}"] = describe(np.asarray(raw["ablate"]["margin_drop"]) - raw[control]["margin_drop"])
        evidence[f"target_ablation_minus_{control}"] = describe(np.asarray(raw["ablate"]["target_preference_drop"]) - raw[control]["target_preference_drop"])
    evidence["changed_minus_same_donor_contrast"] = describe(
        np.asarray(raw["same_donor"]["target_preference"]) - raw["changed_donor"]["target_preference"])
    evidence["frozen_gate_native_read_counterfactual_contrast"] = describe(
        np.asarray(raw["read_same_donor"]["target_preference"]) - raw["read_changed_donor"]["target_preference"])
    return dict(model=model, digit=digit, chain_length=cases["chain_length"], inputs=len(D),
                clean_target_accuracy=describe((clean[:, q].argmax(-1) == yr).float().cpu().tolist()),
                clean_target_preference=describe(clean_preference.cpu().tolist()),
                clean_winning_margin=describe(clean_margin.cpu().tolist()),
                component_counts={p: len(indices) for p, indices in selected.items()},
                selected_features=selected, control_features=controls,
                random_control_seed_scheme="31 + 100*model + physical_matrix_order",
                parameter_contributions=contributions,
                effects=effects, paired_evidence=evidence, raw=raw,
                model_membership="NOT_INFERRED_FROM_A_SHARED_GATE_OR_CONTRIBUTION_NORM")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive-root", type=Path, required=True)
    p.add_argument("--code-root", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--checkpoint-sha256", required=True)
    p.add_argument("--candidates", type=Path, required=True)
    p.add_argument("--candidates-sha256", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split", choices=["validation", "confirmation"], default="validation")
    p.add_argument("--seed", type=int, default=2026122804)
    p.add_argument("--per-digit", type=int, default=128)
    p.add_argument("--models", default="1,2,3,4,5,6,7,8,9,10")
    p.add_argument("--device", choices=["cpu", "cuda"], required=True)
    a = p.parse_args()
    torch.set_num_threads(2)
    if a.out.exists():
        raise SystemExit(f"refusing to overwrite {a.out}")
    assert sha256(a.checkpoint) == a.checkpoint_sha256
    assert sha256(a.candidates) == a.candidates_sha256
    candidate = json.loads(a.candidates.read_text())
    assert sha256(a.code_root / "pipeline.py") == candidate["code_sha256"]
    assert sha256(a.code_root / "data.py") == candidate["tokenizer_code_sha256"]
    if candidate["candidate_status"] == "TECHNICAL_SMOKE":
        raise SystemExit("technical-smoke candidates are not an analysis candidate release")
    a.out.mkdir(parents=True)
    if a.device == "cuda" and (not torch.cuda.is_available() or torch.cuda.device_count() != 1):
        raise SystemExit("exactly one allocated GPU must be visible")
    _, EV = legacy_modules(a.code_root)
    import data
    population = Path(candidate['source_checkpoint']).parent.parent
    expected = {e['path']: e for e in json.loads((a.archive_root / 'ARCHIVE_MANIFEST.json').read_text())['entries']}
    source_models = {str(path): sha256(path) for path in sorted(population.glob('model_*.pt'))}
    assert len(source_models) == 10
    for path, digest in source_models.items():
        assert digest == expected[Path(path).relative_to(a.archive_root).as_posix()]['sha256']
    st, world, enc, _, comps = EV.load_state(str(population), str(a.checkpoint), torch.device(a.device))
    assert tensor_state_sha(st["enc"]) == candidate["encoder_sha256"]
    assert norm_state_sha(st["norm"]) == candidate["normalization_sha256"]
    C = st["args"]["C"]
    rows = []
    input_records = []
    for mechanism, chain, digits in (("one_step_carry", 0, range(2, 7)), ("carry_propagation", 1, range(3, 7))):
        selected, controls = controls_for(candidate, mechanism, world.sites, C)
        if not any(selected.values()):
            print(f"NO_CANDIDATES: {mechanism}", flush=True)
            continue
        for digit in digits:
            cases = matched_cases(a.code_root, data, a.per_digit, digit, chain, a.split, a.seed + 100 * chain + digit)
            input_records.append(dict(mechanism=mechanism, **{k: v.tolist() if isinstance(v, torch.Tensor) else v for k, v in cases.items()}))
            gates = {name: frozen_gates(world, enc, st["S0"], data.tokens(cases["D"], cases[name]).to(world.dev)) for name in ("ER", "EC", "ES")}
            for model in map(int, a.models.split(",")):
                row = group_effects(world, comps, model, cases, gates, selected, controls)
                row["mechanism"] = mechanism
                rows.append(row)
                write_json(a.out / f"{mechanism}_k{digit}_m{model:02d}.json", row)
            print(f"COMPLETE: {mechanism} digit {digit}", flush=True)
    write_json(a.out / "input_cases.json", input_records)
    write_json(a.out / "group_effects.json", dict(analysis_git_commit=git_sha(), checkpoint=str(a.checkpoint),
               checkpoint_sha256=a.checkpoint_sha256, candidates_sha256=a.candidates_sha256,
               source_models_sha256=source_models, population=population.name,
               input_cases_sha256=sha256(a.out / "input_cases.json"), split=a.split, seed=a.seed,
               membership_labels_read=False, causal_status="GROUP_EVIDENCE_NOT_YET_A_VALIDATED_CIRCUIT",
               Q1_status="ORIGINAL_SINGLE_FEATURE_Q1_AND_REPLICATION_REMAIN_SEPARATE", rows=rows))
    print("COMPLETE: model-specific component-group effects; no membership-label fitting", flush=True)


if __name__ == "__main__":
    main()
