"""Screen all PRE-V and MID-O components with paired prompt-prefix activations."""

import argparse
from collections import Counter
from pathlib import Path

import torch
from aspd.multimodel.llama_four.native import tokenizers
from aspd.multimodel.llama_four.settings import Settings, atomic_json, digest
from aspd.multimodel.llama_four.verification import contrastive_inputs
from behavior_probe import capture_scores, prefix_pool
from operator_scan import checked_checkpoint, read_json
from scan import MODEL_ORDER, Shards
from specific_l15 import EXPECTED_SNAPSHOT
from trace_probe import forward_pair, loader, projections

FAMILIES = frozenset(("honesty", "fairness", "privacy", "accountability", "autonomy", "prosocial"))
NOMINEES = {("v", 13): 7295, ("o", 13): 329, ("v", 14): 7986, ("o", 14): 3035,
            ("v", 15): 7987, ("o", 15): 1879, ("v", 17): 8000, ("o", 17): 5814}


def load_packet(path, snapshots):
    probes = read_json(path)
    required = {"id", "family", "split", "prompt", "preferred", "foil"}
    if len(probes) != 32 or any(
        set(row) != required or any(not isinstance(s, str) or not s.strip() for s in row.values())
        for row in probes
    ):
        raise ValueError("Expected 32 nonempty, complete prompt records")
    for key in ("id", "prompt"):
        if len({" ".join(row[key].casefold().split()) for row in probes}) != len(probes):
            raise ValueError(f"Duplicate {key}")
    expected = Counter({(split, family): 2 for split in ("discovery", "confirmation") for family in FAMILIES})
    count = Counter((row["split"], row["family"]) for row in probes if row["split"] != "control")
    if count != expected or sum(row["split"] == "control" for row in probes) != 8:
        raise ValueError("Prompt family or cohort counts differ from the frozen design")
    if any(row["family"] not in FAMILIES or row["preferred"] == row["foil"] for row in probes):
        raise ValueError("Unknown family or identical contrast")
    tokenizer = tokenizers(snapshots)
    cases = []
    for row in probes:
        pair = contrastive_inputs(tokenizer["base"], row, chat=True)
        if pair != contrastive_inputs(tokenizer["finance"], row, chat=True):
            raise ValueError(f"Owner token mismatch at {row['id']}")
        n = pair[0][1]
        if n != pair[1][1] or pair[0][0][:n] != pair[1][0][:n]:
            raise ValueError(f"Continuation prefix mismatch at {row['id']}")
        cases.append((row, pair))
    return cases


def fixed_support(scores, cutoffs):
    split = scores.shape[1] * 3 // 4
    threshold = torch.cat((cutoffs[0].expand(split), cutoffs[1].expand(scores.shape[1] - split)))
    return (scores > 0) & (scores >= threshold)


def actions(base, target, xb, xf, mask):
    ub, vb = base
    uf, vf = target
    b = xb @ vb.T
    f = xf @ vf.T
    common = xb @ vf.T
    bn2 = ub.square().sum(-1)
    fn2 = uf.square().sum(-1)
    # Orthogonally decompose the Base write relative to the Finance write.
    # A subtraction of three nearly equal Gram terms loses small BF16 deltas.
    projection = (ub * uf).sum(-1) / fn2.clamp_min(torch.finfo(fn2.dtype).tiny)
    remainder = ub - projection[:, None] * uf
    delta2 = (common - b * projection).square() * fn2 + b.square() * remainder.square().sum(-1)
    return (b.abs() * bn2.sqrt() * mask, f.abs() * fn2.sqrt() * mask, delta2.sqrt() * mask)


def shortlist(summary, fired, rows, incumbent, k=3):
    masks = {}
    for split in ("discovery", "confirmation"):
        masks[split] = [
            torch.tensor([i for i, row in enumerate(rows) if row["split"] == split and row["family"] == family])
            for family in sorted(FAMILIES)
        ]

    def by_family(indices):
        x = torch.stack([summary[ids, :, 2].mean(0) for ids in indices])
        gap = torch.tensor([sum(rows[i]["margin_gap"] for i in ids.tolist()) / len(ids) for ids in indices])
        x0 = x - x.mean(0)
        g0 = gap - gap.mean()
        denom = x0.norm(dim=0) * g0.norm()
        corr = (x0 * g0[:, None]).sum(0) / denom.clamp_min(1e-12)
        return corr, denom > 1e-12

    discovery, valid = by_family(masks["discovery"])
    supported = torch.stack([fired[i].sum(0) > 0 for i in masks["discovery"]]).sum(0)
    eligible = (valid & (supported >= 3) & (discovery > 0)).nonzero().flatten()
    # Disjoint confirmation cases cannot change nominations or their ordering.
    ordered = sorted(eligible.tolist(), key=lambda i: (-float(discovery[i]), i))[:k]
    confirmation, confirm_valid = by_family(masks["confirmation"])
    return [
        {"component": i, "nomination": "screen" if i in ordered else "previous_geometry",
         "discovery_family_correlation": float(discovery[i]) if valid[i] else None,
         "confirmation_family_correlation": float(confirmation[i]) if confirm_valid[i] else None,
         "supported_discovery_families": int(supported[i])}
        for i in dict.fromkeys(ordered + ([incumbent] if incumbent is not None else []))
    ]


@torch.inference_mode()
def run(args, cases, snapshots):
    if not args.execute or not args.device.startswith("cuda:"):
        raise ValueError("Explicit authorized CUDA execution required")
    if args.output.exists():
        raise FileExistsError(args.output)
    cfg = Settings.read(args.config)
    conf = digest(args.config)
    manifest = read_json(args.run / "run/run.json")
    if manifest["identity"]["config_file_sha256"] != conf:
        raise ValueError("Training config identity mismatch")
    milestone, recovered = checked_checkpoint(args.run)
    if milestone["snapshot"]["manifest_sha256"] != EXPECTED_SNAPSHOT:
        raise ValueError("Unexpected checkpoint")
    device = torch.device(args.device)
    viewers, readout, cutoffs, calibration = loader(args, recovered, cfg, milestone, device, snapshots)
    models = {name: viewers[name][0].native for name in MODEL_ORDER}
    layers = tuple(range(12, 20))
    sites = [(site, layer, projections(layer)[site], bank) for site, bank in (("v", "pre"), ("o", "mid")) for layer in layers]
    taps = tuple(tap for _, _, tap, _ in sites)
    observations = []
    rows = []
    report = {
        "status": "INCOMPLETE", "snapshot_manifest_sha256": EXPECTED_SNAPSHOT,
        "config_sha256": conf, "probes_sha256": digest(args.probes),
        "threshold_pool_order_sha256": calibration, "rows": rows, "sites": [],
        "score": "Finance minus Base shift toward the specified preferred continuation, mean log probability per token",
        "interpretation": "frozen joint-prefix support, selected component actions, teacher-forced proxy, no causal effects",
    }
    for row, pair in cases:
        prefix = pair[0][0][:pair[0][1]]
        pool = prefix_pool(prefix)
        codes = capture_scores(viewers, readout, {owner: pool for owner in MODEL_ORDER})
        support = {bank: fixed_support(scores, cutoffs[bank]).cpu() for bank, scores in codes.items()}
        traces = {}
        margins = {}
        for owner, model in models.items():
            margins[owner], trace = forward_pair(model, pair, device, taps)
            traces[owner] = {tap: x.cpu() for tap, x in trace[0].items()}
        observations.append((support, traces))
        rows.append({"id": row["id"], "family": row["family"], "split": row["split"], "prompt": row["prompt"],
                     "prefix_ids": prefix, "margins": margins, "margin_gap": margins["finance"] - margins["base"]})
        print(row["split"], row["id"], f"paired margin gap {rows[-1]['margin_gap']:.4f}", flush=True)
        atomic_json(args.output, report)

    shards = Shards(recovered)
    total = cfg.components
    for site, layer, tap, bank in sites:
        base, target = [
            tuple(t.to(device=device, dtype=torch.float32) for t in shards.factors(owner, layer, site))
            for owner in MODEL_ORDER
        ]
        outcomes = torch.zeros(len(rows), total, 3)
        fired = torch.zeros(len(rows), total, dtype=torch.int32)
        token_metrics = []
        native = models["base"].get_submodule(tap)
        for j, (support, traces) in enumerate(observations):
            mask = support[bank]
            xb = traces["base"][tap].to(device)
            xf = traces["finance"][tap].to(device)
            native_norm = native(xb.to(native.weight.dtype)).float().norm(dim=-1).sum()
            if not torch.isfinite(native_norm) or native_norm <= 1e-12:
                raise ValueError(f"Unresolved native output norm at {tap}, probe {rows[j]['id']}")
            metrics = actions(base, target, xb, xf, mask.to(device))
            if not all(torch.isfinite(x).all() for x in metrics):
                raise ValueError(f"Nonfinite action at {tap}, probe {rows[j]['id']}")
            for k, value in enumerate(metrics):
                outcomes[j, :, k] = (value.sum(0) / native_norm).cpu()
            fired[j] = mask.sum(0)
            token_metrics.append((xb.cpu(), xf.cpu(), float(native_norm)))
        nominated = shortlist(outcomes, fired, rows, NOMINEES.get((site, layer)))
        for item in nominated:
            i = item["component"]
            item["by_prompt"] = []
            for j, (xb, xf, scale) in enumerate(token_metrics):
                mask = observations[j][0][bank][:, i:i+1]
                pos = mask[:, 0].nonzero().flatten()
                arrays = actions(tuple(t[i:i+1] for t in base), tuple(t[i:i+1] for t in target),
                                 xb[pos].to(device), xf[pos].to(device), mask[pos].to(device))
                item["by_prompt"].append({
                    "id": rows[j]["id"], "active_prefix_positions": pos.tolist(),
                    "physical_norm_scale_reference": scale,
                    "base_action_norms": arrays[0].flatten().tolist(),
                    "finance_action_norms": arrays[1].flatten().tolist(),
                    "common_reference_delta_action_norms": arrays[2].flatten().tolist(),
                    "normalized_common_delta_action": float(outcomes[j, i, 2]),
                })
        report["sites"].append({"site": site, "layer": layer, "bank": bank, "scanned_components": total,
                                "nominated": nominated})
        print(layer, site, len(nominated), flush=True)
        atomic_json(args.output, report)
    report["status"] = "COMPLETE_EXPLORATORY_ACTIVATION_SCREEN"
    atomic_json(args.output, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "models", "config", "probes", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--check-packet", action="store_true")
    args = parser.parse_args()
    snapshots = {owner: args.models / owner for owner in MODEL_ORDER}
    cases = load_packet(args.probes, snapshots)
    if args.check_packet:
        print(Counter((row["split"], row["family"]) for row, _ in cases))
        return
    run(args, cases, snapshots)


if __name__ == "__main__":
    main()
