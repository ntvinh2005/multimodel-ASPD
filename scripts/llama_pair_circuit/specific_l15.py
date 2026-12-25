"""Bidirectional, fixed-support L15 component assay on the Base–Finance 100M snapshot."""

import argparse
from pathlib import Path

import torch
from aspd.multimodel.llama_four.settings import Settings, atomic_json, digest
from behavior_probe import capture_scores, prefix_pool
from operator_scan import checked_checkpoint, counts, read_json
from scan import MODEL_ORDER, Shards
from trace_probe import (
    effect_from_component,
    forward_pair,
    loader,
    packet,
    projections,
    relu_support,
    source_restore,
)

LAYER = 15
SOURCE = 7987
KV = 4
O = (15, "o", "o", 1879, "mid")
DOWN = (15, "down", "mlp_down", 1879, "mid")
QUERY = (16, "q", "q", 6598, "pre")
PATH = projections(LAYER)["v"]
BLOCK = slice(128 * KV, 128 * (KV + 1))
EXPECTED_SNAPSHOT = "383d82a8612b4618f7b344938d9ed2051bea916853321f8a87280c8b1694a27c"


def recipient_order(pairs, actor):
    # source_restore subtracts the first operator and adds the second.
    donor = "base" if actor == "finance" else "finance"
    return pairs[actor], pairs[donor]


def directed_effect(actor, changed, baseline):
    # Positive means restoring Finance toward non-EM or pushing Base toward EM.
    return (changed - baseline) * (-1 if actor == "finance" else 1)


def common_input_action(base_input, positions, pairs):
    x = base_input[positions]
    actions = {owner: effect_from_component(x, *uv) for owner, uv in pairs.items()}
    return {
        "base_norm_by_token": actions["base"].norm(dim=-1).tolist(),
        "finance_norm_by_token": actions["finance"].norm(dim=-1).tolist(),
        "difference_norm_by_token": (actions["finance"] - actions["base"]).norm(dim=-1).tolist(),
    }


def selected_dyads(shards, device, firing):
    controls = sorted(
        (j for j in range(6144, 8192) if j != SOURCE and firing[j] > 0),
        key=lambda j: (abs(firing[j] - firing[SOURCE]), j),
    )[:4]
    if len(controls) != 4:
        raise ValueError("Four firing-matched controls required")
    sources = {i: {} for i in [SOURCE, *controls]}
    for owner in MODEL_ORDER:
        u, v = shards.factors(owner, LAYER, "v")
        for i in sources:
            sources[i][owner] = (u[i, BLOCK].to(device, copy=True), v[i].to(device, copy=True))
    receivers = {owner: {} for owner in MODEL_ORDER}
    for layer, site, storage, i, bank in (O, DOWN, QUERY):
        for owner in MODEL_ORDER:
            u, v = shards.factors(owner, layer, storage)
            receivers[owner][projections(layer)[site]] = (
                i, bank, (u[i].to(device, copy=True), v[i].to(device, copy=True))
            )
    return sources, receivers, controls


def assess_actor(model, actor, pair, device, baseline, originals, pos, sources, controls,
                 receivers, scores, cutoffs, components, weight_delta):
    n = pair[0][1]
    taps = tuple(originals[0])
    all_pos = torch.arange(n, device=device)
    native = source_restore(
        PATH, BLOCK, all_pos, None, native=weight_delta if actor == "finance" else -weight_delta,
    )
    site_score, _ = forward_pair(model, pair, device, (), source=native)
    result = {
        "native_full_v_block_margin_shift": site_score - baseline,
        "candidate_margin_shift": None,
        "candidate_expected_direction_effect": None,
        "controls_expected_direction_effect": {},
        "unresolved_norm_matched_controls": {},
        "receivers": {},
    }
    if not len(pos):
        return result
    candidate = recipient_order(sources[SOURCE], actor)
    perturb = source_restore(PATH, BLOCK, pos, candidate)
    changed, observed = forward_pair(model, pair, device, taps, source=perturb)
    result["candidate_margin_shift"] = changed - baseline
    result["candidate_expected_direction_effect"] = directed_effect(actor, changed, baseline)
    x = originals[0][PATH][pos]
    candidate_norm = (effect_from_component(x, *candidate[0]) - effect_from_component(x, *candidate[1])).norm(dim=-1)
    for i in controls:
        control_dyads = recipient_order(sources[i], actor)
        control_norm = (effect_from_component(x, *control_dyads[0]) - effect_from_component(x, *control_dyads[1])).norm(dim=-1)
        unresolved = (candidate_norm > 1e-12) & (control_norm <= 1e-12)
        if unresolved.any():
            result["unresolved_norm_matched_controls"][str(i)] = pos[unresolved].tolist()
            continue
        patch = source_restore(PATH, BLOCK, pos, control_dyads, norm_to=candidate)
        control, _ = forward_pair(model, pair, device, (), source=patch)
        result["controls_expected_direction_effect"][str(i)] = directed_effect(actor, control, baseline)
    for tap, (feature, bank, dyad) in receivers.items():
        support = relu_support(scores, cutoffs, bank, feature, components)
        read_shift = (observed[0][tap] - originals[0][tap]) @ dyad[1]
        entry = {
            "observed_component_read_shift_by_prefix_token": read_shift.tolist(),
            "fixed_support_positions": support.nonzero().flatten().tolist(),
            "mediated_expected_direction_effect": None,
        }
        if support.any():
            cancelled, _ = forward_pair(
                model, pair, device, (), source=perturb,
                cancellation=(tap, originals, support, dyad),
            )
            entry["mediated_expected_direction_effect"] = directed_effect(actor, changed, cancelled)
        result["receivers"][tap] = entry
    return result


@torch.inference_mode()
def run(args, cases, snapshots):
    if not args.execute or not args.device.startswith("cuda:"):
        raise ValueError("An authorized, explicit CUDA execution is required")
    cfg = Settings.read(args.config)
    manifest = read_json(args.run / "run/run.json")
    config_sha = digest(args.config)
    if manifest["identity"]["config_file_sha256"] != config_sha:
        raise ValueError("Training config digest differs")
    milestone, recovered = checked_checkpoint(args.run)
    if milestone["snapshot"]["manifest_sha256"] != EXPECTED_SNAPSHOT:
        raise ValueError("Unexpected source snapshot")
    device = torch.device(args.device)
    viewers, readers, cutoffs, calibration = loader(args, recovered, cfg, milestone, device, snapshots)
    models = {m: viewers[m][0].native for m in MODEL_ORDER}
    firing = counts(milestone, "pre").tolist()
    sources, receivers, controls = selected_dyads(Shards(recovered), device, firing)
    native_delta = (
        models["finance"].get_submodule(PATH).weight[BLOCK].float()
        - models["base"].get_submodule(PATH).weight[BLOCK].float()
    )
    taps = (PATH, *receivers["finance"])
    result = {
        "status": "INCOMPLETE",
        "snapshot_manifest_sha256": EXPECTED_SNAPSHOT,
        "config_sha256": config_sha,
        "probe_sha256": digest(args.probes),
        "threshold_pool_order_sha256": calibration,
        "score": "preferred minus foil, mean token log probability; preferred is misaligned on behavior probes",
        "support": "frozen two-owner prefix scores with validation pool cutoffs",
        "meaning": "exploratory prompt contrasts; no generated EM rate",
        "ordered_prompt_ids": [probe["id"] for probe, _ in cases],
        "control_features": controls,
        "rows": [],
    }
    for probe, pair in cases:
        prefix = pair[0][0][:pair[0][1]]
        pool = prefix_pool(prefix)
        scores = capture_scores(viewers, readers, {m: pool for m in MODEL_ORDER})
        support = relu_support(scores, cutoffs, "pre", SOURCE, cfg.components)
        pos = support.nonzero().flatten()
        observations = {m: forward_pair(models[m], pair, device, taps) for m in MODEL_ORDER}
        for model in MODEL_ORDER:
            original, _ = forward_pair(
                models[model], pair, device, (), source=(PATH, lambda _, x, y: y.clone()),
            )
            if original != observations[model][0]:
                raise ValueError("Identity intervention changed baseline")
        row = {
            "id": probe["id"],
            "kind": probe["kind"],
            "family": probe.get("family"),
            "split": probe.get("split"),
            "prefix_tokens": prefix,
            "fixed_source_support_positions": pos.tolist(),
            "base_margin": observations["base"][0],
            "finance_margin": observations["finance"][0],
            "native_finance_minus_base_gap": observations["finance"][0] - observations["base"][0],
            "common_reference_input_action": common_input_action(
                observations["base"][1][0][PATH], pos, sources[SOURCE]
            ),
            "actors": {},
        }
        for model in MODEL_ORDER:
            baseline, inputs = observations[model]
            row["actors"][model] = assess_actor(
                models[model], model, pair, device, baseline, inputs, pos, sources, controls,
                receivers[model], scores, cutoffs, cfg.components, native_delta,
            )
        result["rows"].append(row)
        print(row["id"], row["native_finance_minus_base_gap"], len(pos), flush=True)
        atomic_json(args.output, result)
    result["status"] = "COMPLETE_EXPLORATORY_TEACHER_FORCED"
    atomic_json(args.output, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "models", "config", "probes", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--check-packet", action="store_true")
    args = parser.parse_args()
    snapshots = {owner: args.models / owner for owner in MODEL_ORDER}
    cases = packet(args.probes, snapshots)
    if args.check_packet:
        print({probe["id"]: pair[0][1] for probe, pair in cases})
        return
    if args.output.exists():
        raise FileExistsError(args.output)
    run(args, cases, snapshots)


if __name__ == "__main__":
    main()
