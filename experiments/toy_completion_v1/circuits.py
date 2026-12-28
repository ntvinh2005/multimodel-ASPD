"""Bounded component-path diagnostics using the archived contextual causal edge."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .attribute import controls_for, describe, margin
from .audit import git_sha, sha256, write_json
from .cases import excluded_input_ids, matched_cases
from .core import context_parents, frozen_gates, legacy_modules, node_edit, sequence_edge
from .discover import norm_state_sha, tensor_state_sha


def select_roots(group_results, *, budget=3):
    """Archived beta representatives, prioritized by native-read specificity.

    Keep k_rep=3, beta>0.17 per gate. The budget limits the number of roots
    investigated, not the definition of a representative or a scientific pass.
    Neither model reference membership nor confirmation evidence is read.
    """
    entries = defaultdict(list)
    for row in group_results["rows"]:
        for z in row["parameter_contributions"]:
            key = (row["mechanism"], row["model"], z["site"], z["feature"], z["layer"], z["matrix"])
            entries[key].append(z)
    representatives = defaultdict(list)
    for (mechanism, model, site, feature, layer, matrix), values in entries.items():
        beta = float(np.mean([z["beta"] or 0 for z in values]))
        specificity = float(np.mean([
            (z["coefficient_change_rms"]["native_read_only"] - z["same_carry_native_read_change_rms"])
            / max(z["centered_matrix_output_rms"], 1e-12) for z in values]))
        if beta > .17:
            representatives[mechanism, model, site, feature].append(dict(
                matrix=[layer, matrix], feature=feature, site=site, beta=beta,
                native_read_screening_score=specificity))
    by_model = defaultdict(list)
    for (mechanism, model, _site, _feature), values in representatives.items():
        keep = sorted(values, key=lambda r: (-r["beta"], r["matrix"][0], r["matrix"][1]))[:3]
        by_model[mechanism, model].extend(keep)
    return {f"{mechanism}:{model}": sorted(values, key=lambda r: (
        -r["native_read_screening_score"], r["site"], r["feature"], r["matrix"]))[:budget]
        for (mechanism, model), values in by_model.items()}


def parent_summary(scores, *, k=10, tau=0.):
    """Per-input TopK(|sum_token E|), then strict tau, before aggregation.

    The operator is the contextual node. Token contributions and cancellation
    remain separately visible rather than being counted as independent parents.
    """
    matrices = list(scores)
    if not matrices:
        return []
    C = scores[matrices[0]].shape[-1]
    context = torch.cat([scores[j].sum(1) for j in matrices], -1).cpu()
    counts = torch.zeros(context.shape[1], dtype=torch.int64)
    # Stable argsort gives deterministic physical-matrix/feature tie breaking.
    for row in context:
        indices = torch.argsort(row.abs(), descending=True, stable=True)[:k]
        counts[indices[row[indices].abs() > tau]] += 1
    rows = []
    for index in counts.nonzero().flatten().tolist():
        mi, feature = divmod(index, C)
        token = scores[matrices[mi]][..., feature].cpu()
        rows.append(dict(matrix=list(matrices[mi]), feature=feature,
                         top10_input_count=int(counts[index]), inputs=len(context),
                         signed_context_mean=float(context[:, index].mean()),
                         mean_absolute_context_edge=float(context[:, index].abs().mean()),
                         mean_absolute_token_edge=token.abs().mean(0).tolist(),
                         signed_token_edge_mean=token.mean(0).tolist()))
    return sorted(rows, key=lambda r: (-r["top10_input_count"], -r["mean_absolute_context_edge"], r["matrix"], r["feature"]))


@torch.no_grad()
def path_effects(world, comps, model, cases, gates, root, parent, control_feature):
    """Single-node necessity, native-read clamping, and one-edge restoration.

    A restoration is a finite controlled intervention; it is not automatically
    a complete circuit or a mediation fraction of the original computation.
    """
    import data
    tap, dev = world.taps[model], world.dev
    tokens = {name: data.tokens(cases["D"], cases[name]).to(dev) for name in ("ER", "EC", "ES")}
    clean, xy = {}, {}
    for name, x in tokens.items():
        clean[name], _, xy[name] = tap.run(x, want_xy=True)
    matrix_a, feature_a = tuple(root["matrix"]), root["feature"]
    key_a = f"{model}|{matrix_a[0]}|{matrix_a[1]}"
    p = world.site_of[matrix_a[1]]
    gr = gates["ER"][p][..., feature_a]

    def coefficient(name, matrix, feature, gate):
        key = f"{model}|{matrix[0]}|{matrix[1]}"
        X = xy[name][matrix][0].view(len(cases["D"]), data.T, -1)
        return (X.float() @ comps.V[key][feature]) * gate

    ea = coefficient("ER", matrix_a, feature_a, gr)
    read_changed = coefficient("EC", matrix_a, feature_a, gr)
    read_same = coefficient("ES", matrix_a, feature_a, gr)
    # Norm-matched irrelevant parameter direction at the same matrix/support.
    unit_control = comps.unit_u(key_a)[control_feature]
    generator = torch.Generator().manual_seed(2900 + model * 100 + feature_a)
    unit_random = torch.randn(len(unit_control), generator=generator).to(dev)
    unit_random /= unit_random.norm().clamp_min(1e-12)
    q = data.qpos(cases["digit"])
    yr = data.labels(cases["D"], cases["ER"], "sum")[:, cases["digit"]].to(dev)
    yc = data.labels(cases["D"], cases["EC"], "sum")[:, cases["digit"]].to(dev)
    idx = torch.arange(len(yr), device=dev)
    winner = clean["ER"][:, world.task.QUERY, :10].argmax(-1, keepdim=True)
    clean_margin = margin(clean["ER"], winner, world.task.QUERY)

    def preference(logits):
        return logits[idx, q, yr] - logits[idx, q, yc]

    clean_pref = preference(clean["ER"])
    modes = {
        "root_ablate": [(matrix_a, feature_a, "ablate", None)],
        "read_changed": [(matrix_a, feature_a, "clamp", read_changed)],
        "read_same": [(matrix_a, feature_a, "clamp", read_same)],
    }
    if parent is not None:
        matrix_b, feature_b = tuple(parent["matrix"]), parent["feature"]
        upstream = (matrix_b, feature_b, "ablate", None)
        modes.update(parent_ablate=[upstream],
                     parent_ablate_restore_root=[upstream, (matrix_a, feature_a, "clamp", ea)],
                     parent_ablate_restore_random=[upstream, (matrix_a, feature_a, "restore_random", (ea, unit_random))])
    raw = {}
    for name, nodes in modes.items():
        edited = tap.run(tokens["ER"], edit=node_edit(comps, model, world.site_of, gates["ER"], nodes))[0]
        raw[name] = dict(preference=preference(edited).cpu().tolist(),
                         margin_drop=(clean_margin - margin(edited, winner, world.task.QUERY)).cpu().tolist(),
                         accuracy=(edited[:, q].argmax(-1) == yr).float().cpu().tolist())
    # Two damage controls have exactly the removed component's norm at each token.
    for name, unit in (("norm_parameter_control", unit_control), ("norm_random_control", unit_random)):
        def edit(matrix, x, output, unit=unit):
            if matrix != matrix_a:
                return None
            coeff = (x.float() @ comps.V[key_a][feature_a]) * gr
            return output - coeff.abs()[..., None] * unit
        edited = tap.run(tokens["ER"], edit=edit)[0]
        raw[name] = dict(preference=preference(edited).cpu().tolist(),
                         margin_drop=(clean_margin - margin(edited, winner, world.task.QUERY)).cpu().tolist(),
                         accuracy=(edited[:, q].argmax(-1) == yr).float().cpu().tolist())
    evidence = {"native_read_changed_minus_same": describe(np.asarray(raw["read_same"]["preference"]) - raw["read_changed"]["preference"])}
    for control in ("norm_parameter_control", "norm_random_control"):
        evidence[f"necessity_minus_{control}"] = describe(np.asarray(raw["root_ablate"]["margin_drop"]) - raw[control]["margin_drop"])
    if parent is not None:
        evidence["restoration_of_task_preference"] = describe(np.asarray(raw["parent_ablate_restore_root"]["preference"]) - raw["parent_ablate"]["preference"])
        evidence["restoration_minus_random"] = describe(np.asarray(raw["parent_ablate_restore_root"]["preference"]) - raw["parent_ablate_restore_random"]["preference"])
    return dict(root=root, parent=parent, control_feature=control_feature,
                clean_preference=describe(clean_pref.cpu().tolist()),
                clean_accuracy=describe((clean["ER"][:, q].argmax(-1) == yr).float().cpu().tolist()),
                effects={name: {metric: describe(values) for metric, values in measurements.items()} for name, measurements in raw.items()},
                paired_evidence=evidence, raw=raw,
                status="CANDIDATE_PATH_DIAGNOSTIC; NOT_A_COMPLETE_VALIDATED_CIRCUIT")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive-root", type=Path, required=True)
    p.add_argument("--code-root", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--checkpoint-sha256", required=True)
    p.add_argument("--candidates", type=Path, required=True)
    p.add_argument("--candidates-sha256", required=True)
    p.add_argument("--stage", choices=["validation", "confirmation"], required=True)
    p.add_argument("--group-results", type=Path)
    p.add_argument("--graphs", type=Path)
    p.add_argument("--graphs-sha256")
    p.add_argument("--root-manifest", type=Path)
    p.add_argument("--root-manifest-sha256")
    p.add_argument("--confirmation-seed", type=int, default=2026122901)
    p.add_argument("--exclude-inputs", action="append", type=Path, default=[])
    p.add_argument("--per-context", type=int, default=128)
    p.add_argument("--models", default="1,2,3,4,5,6,7,8,9,10")
    p.add_argument("--out", type=Path, required=True)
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
    if a.device == "cuda" and (not torch.cuda.is_available() or torch.cuda.device_count() != 1):
        raise SystemExit("exactly one allocated GPU must be visible")
    _, EV = legacy_modules(a.code_root)
    import data
    st, world, enc, _, comps = EV.load_state(str(a.archive_root / "runs/nat_v1"), str(a.checkpoint), torch.device(a.device))
    assert tensor_state_sha(st["enc"]) == candidate["encoder_sha256"]
    assert norm_state_sha(st["norm"]) == candidate["normalization_sha256"]
    if a.stage == "validation":
        assert a.group_results is not None
        group_results = json.loads(a.group_results.read_text())
        assert group_results["split"] == "validation"
        assert group_results["checkpoint_sha256"] == a.checkpoint_sha256
        if a.root_manifest:
            assert a.root_manifest_sha256 and sha256(a.root_manifest) == a.root_manifest_sha256
            root_manifest = json.loads(a.root_manifest.read_text())
            assert root_manifest['split'] == 'validation'
            assert root_manifest['checkpoint_sha256'] == a.checkpoint_sha256
            assert root_manifest['candidates_sha256'] == a.candidates_sha256
            roots = root_manifest['roots']
        else:
            roots = select_roots(group_results)
        graphs = {}
    else:
        assert a.graphs and a.graphs_sha256 and sha256(a.graphs) == a.graphs_sha256
        sealed = json.loads(a.graphs.read_text())
        assert sealed["checkpoint_sha256"] == a.checkpoint_sha256
        assert sealed["candidates_sha256"] == a.candidates_sha256
        roots, graphs = sealed["roots"], sealed["graphs"]
    a.out.mkdir(parents=True)
    rows, input_records = [], []
    excluded = set()
    for path in a.exclude_inputs:
        excluded.update(excluded_input_ids(json.loads(path.read_text())))
    if a.stage == "confirmation" and not excluded:
        raise SystemExit("confirmation requires explicit known-input exclusions")
    # Edges are selected only on the original validation r=0/1 contexts at k=4.
    # Confirmation predeclares k=6 with r=0..4, and all original r=0/1 digits.
    for mechanism in ("one_step_carry", "carry_propagation"):
        _, controls = controls_for(candidate, mechanism, world.sites, st["args"]["C"])
        if a.stage == "validation":
            contexts = [(4, 0 if mechanism == "one_step_carry" else 1)]
        elif mechanism == "one_step_carry":
            contexts = [(digit, 0) for digit in range(2, 7)]
        else:
            contexts = [(digit, 1) for digit in range(3, 7)] + [(6, r) for r in (0, 2, 3, 4)]
        for digit, chain in contexts:
            seed = (2026122804 if a.stage == "validation" else a.confirmation_seed) + 100 * chain + digit
            cases = matched_cases(a.code_root, data, a.per_context, digit, chain, a.stage, seed, excluded_ids=excluded)
            input_records.append(dict(mechanism=mechanism, **{k: v.tolist() if isinstance(v, torch.Tensor) else v for k, v in cases.items()}))
            gates = {name: frozen_gates(world, enc, st["S0"], data.tokens(cases["D"], cases[name]).to(world.dev)) for name in ("ER", "EC", "ES")}
            for model in map(int, a.models.split(",")):
                tap = world.taps[model]
                for ri, root in enumerate(roots.get(f"{mechanism}:{model}", [])):
                    graph_key = f"{mechanism}:M{model}:root{ri}"
                    if a.stage == "validation":
                        matrix = tuple(root["matrix"])
                        active = gates["ER"][root["site"]][:, data.qpos(digit), root["feature"]].nonzero().flatten()[:20]
                        if len(active):
                            x = data.tokens(cases["D"], cases["ER"]).to(world.dev)[active]
                            g = {site: gate[active] for site, gate in gates["ER"].items()}
                            scores = context_parents(tap, comps, g, matrix, root["feature"], x, data.qpos(digit))
                            parents = parent_summary(scores)
                        else:
                            parents = []
                        graphs[graph_key] = dict(root=root, parents=parents, active_edge_inputs=len(active),
                            selected_parent=parents[0] if parents else None, context_tokens=data.T,
                            edge_rule="per input Top10 absolute contextual E, strict tau=0; aggregate inclusion frequency",
                            coverage="one-hop candidate graph; only highest-frequency parent receives finite mediation tests",
                            status="CANDIDATE; NOT_CAUSALLY_VALIDATED")
                    parent = graphs[graph_key]["selected_parent"]
                    result = path_effects(world, comps, model, cases, gates, root, parent, controls[root["site"]][0])
                    if parent is not None:
                        edge = sequence_edge(tap, comps, gates["ER"], tuple(parent["matrix"]), tuple(root["matrix"]),
                                             parent["feature"], root["feature"], data.tokens(cases["D"], cases["ER"]).to(world.dev), data.qpos(digit))
                        result["edge"] = {key: value.cpu().tolist() if isinstance(value, torch.Tensor) else value for key, value in edge.items()}
                    result.update(model=model, mechanism=mechanism, digit=digit, chain_length=chain, inputs=len(cases["D"]), graph_key=graph_key)
                    rows.append(result)
                print(f"COMPLETE {a.stage}: {mechanism} k={digit} chain={chain} M{model}", flush=True)
    write_json(a.out / "input_cases.json", input_records)
    metadata = dict(analysis_git_commit=git_sha(), checkpoint=str(a.checkpoint), checkpoint_sha256=a.checkpoint_sha256,
                    candidates_sha256=a.candidates_sha256, roots=roots, graphs=graphs,
                    gate_policy="frozen clean recipient; downstream native activations recomputed",
                    root_manifest_sha256=a.root_manifest_sha256 if a.stage == 'validation' else sealed.get('root_manifest_sha256'),
                    confirmation_seed=a.confirmation_seed,
                    model_membership_labels_read=False, split=a.stage,
                    input_cases_sha256=sha256(a.out / "input_cases.json"),
                    known_input_exclusions=dict(count=len(excluded), sources={str(path): sha256(path) for path in a.exclude_inputs}),
                    root_rule=dict(k_rep=3, tau_rep=.17, metric="beta", roots_per_model_mechanism_budget=3),
                    parent_rule=dict(k_par=10, tau=0., max_active_edge_inputs=20),
                    candidate_graph_status="BOUNDED_ONE_HOP_DIAGNOSTIC_NOT_A_COMPLETE_VALIDATED_CIRCUIT")
    if a.stage == "validation":
        metadata["validation_groups_sha256"] = sha256(a.group_results)
        write_json(a.out / "graphs.json", metadata)
        (a.out / "GRAPHS.sha256").write_text(f"{sha256(a.out / 'graphs.json')}  graphs.json\n")
    else:
        metadata["sealed_graphs_sha256"] = a.graphs_sha256
    write_json(a.out / "path_effects.json", dict(**metadata, rows=rows))


if __name__ == "__main__":
    main()
