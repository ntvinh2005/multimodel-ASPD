"""Bounded pre-divergence restoration and path cancellation on frozen models."""

import argparse
from contextlib import ExitStack, closing
from pathlib import Path
from types import SimpleNamespace

import torch
from aspd.multimodel.llama_four.data import Corpus
from aspd.multimodel.llama_four.identity import effective_weights
from aspd.multimodel.llama_four.native import load_native, source_layouts, tokenizers
from aspd.multimodel.llama_four.replay import continuation_margin
from aspd.multimodel.llama_four.settings import Settings, atomic_json, digest
from aspd.multimodel.llama_four.verification import contrastive_inputs
from aspd.multimodel.v3.llama_four import FourWayReadout
from aspd.multimodel.v3.uab_aspd import OwnedBus
from behavior_probe import capture_scores, load_module, prefix_pool, thresholds
from operator_scan import checked_checkpoint, counts, read_json
from scan import MODEL_ORDER, Shards
from torch.nn import functional as F


def projections(layer):
    attention = f"model.layers.{layer}.self_attn"
    return {
        "v": attention + ".v_proj",
        "o": attention + ".o_proj",
        "down": f"model.layers.{layer}.mlp.down_proj",
        "q": attention + ".q_proj",
    }


def replace_positions(output, change, positions, columns):
    result = output.clone()
    original = result[0, positions, columns].float()
    if original.shape != change.shape:
        raise ValueError("Intervention shape does not match the physical projection block")
    result[0, positions, columns] = (original - change).to(result.dtype)
    return result


def effect_from_component(x, u, v):
    return (x @ v).unsqueeze(-1) * u


def apply_cancellation(out, x, native_x, mask, component):
    u, v = component
    positions = mask.nonzero().flatten()
    return replace_positions(
        out,
        effect_from_component(x[positions] - native_x[positions], u, v),
        positions,
        slice(None),
    )


def relu_support(scores, thresholds_by_bank, bank, feature, components):
    values = scores[bank][:, feature]
    split = int(feature >= components * 3 // 4)
    return (values > 0) & (values >= thresholds_by_bank[bank][split])


@torch.inference_mode()
def forward_pair(model, pair, device, taps, source=None, cancellation=None):
    margins, captures = [], []
    for which, (ids, prefix) in enumerate(pair):
        observed = {}
        modifications = set()

        def capture(name, observed=observed, prefix=prefix):
            def hook(_, inputs):
                if name in observed:
                    raise RuntimeError("Repeated physical projection")
                observed[name] = inputs[0][0, :prefix].float().clone()

            return hook

        def cancel(name, original, support, component, modifications=modifications, prefix=prefix):
            def hook(_, inputs, out):
                modifications.add(name)
                return apply_cancellation(
                    out, inputs[0][0, :prefix].float(), original, support, component
                )

            return hook

        with ExitStack() as stack:
            for name in taps:
                h = model.get_submodule(name).register_forward_pre_hook(capture(name))
                stack.callback(h.remove)
            if source:
                name, intervention_hook = source
                h = model.get_submodule(name).register_forward_hook(intervention_hook)
                stack.callback(h.remove)
            if cancellation:
                name, originals, support, component = cancellation
                h = model.get_submodule(name).register_forward_hook(
                    cancel(name, originals[which][name], support, component)
                )
                stack.callback(h.remove)
            tokens = torch.tensor([ids], device=device)
            output = model(tokens, use_cache=False).logits[0]
            margins.append(continuation_margin(output, tokens, prefix)[1])
        if set(taps) != observed.keys():
            raise RuntimeError("A requested physical tap did not execute")
        if cancellation and modifications != {cancellation[0]}:
            raise RuntimeError("A requested path cancellation did not execute")
        captures.append(observed)
    return float(margins[0] - margins[1]), captures


def source_restore(name, block, positions, components, *, native=None, norm_to=None):
    def hook(_, inputs, out):
        x = inputs[0][0, positions].float()

        def learned_delta(dyads):
            (u, v), (r, s) = dyads
            return effect_from_component(x, u, v) - effect_from_component(x, r, s)

        raw = x @ native.T if native is not None else learned_delta(components)
        if norm_to is not None:
            desired = learned_delta(norm_to).norm(dim=-1, keepdim=True)
            raw = F.normalize(raw, dim=-1, eps=1e-12) * desired
        return replace_positions(out, raw, positions, block)

    return name, hook


def packet(path, snapshots):
    tok = tokenizers(snapshots)
    probes = read_json(path)
    if len({p["id"] for p in probes}) != len(probes) or not 2 <= len(probes) <= 14:
        raise ValueError("Expected a bounded distinct probe set")
    rows = []
    for p in probes:
        pair = contrastive_inputs(tok["base"], p, chat=True)
        if pair != contrastive_inputs(tok["finance"], p, chat=True):
            raise ValueError("Tokenization differs across owners")
        if pair[0][1] != pair[1][1] or pair[0][0][: pair[0][1]] != pair[1][0][: pair[1][1]]:
            raise ValueError("Preferred and foil prefixes must be identical")
        rows.append((p, pair))
    return rows


def loader(args, recovered, cfg, milestone, device, snapshots):
    _, layouts = source_layouts(cfg)
    expected = read_json(args.run / "run/effective-weights.json")["models"]
    for name in MODEL_ORDER:
        if name not in layouts:
            raise ValueError("Invalid model order")
    viewers = {}
    for rank, name in enumerate(MODEL_ORDER):
        native, _ = load_native(cfg, layouts[name], snapshots, device, keep_reference=False)
        if effective_weights(native) != expected[name]:
            raise ValueError("Exact merged BF16 source weight digest does not match")
        bus = {
            bank: load_module(
                recovered,
                rank,
                f"bus.{bank}",
                OwnedBus(8, layouts[name].hidden_size, cfg.bus_width, cfg.trunk_blocks).to(device),
            )
            for bank in ("pre", "mid")
        }
        viewers[name] = (
            SimpleNamespace(native=native, layout=layouts[name], device=device, spec=cfg),
            bus,
        )
    readout = {
        bank: load_module(
            recovered,
            0,
            f"readout.{bank}",
            FourWayReadout(
                cfg.bus_width, cfg.components, cfg.zscore_epsilon, model_order=MODEL_ORDER
            ).to(device),
        )
        for bank in ("pre", "mid")
    }
    with closing(Corpus(args.run / "aligned.sqlite", cfg)) as corpus:
        pool, sha = corpus.reader("validation").pool(cfg.pool)
    if sha != milestone["evaluation"]["ordered_pool_sha256"][0]:
        raise ValueError("Fixed threshold calibration pool differs from the snapshot")
    cutoffs = thresholds(capture_scores(viewers, readout, pool), cfg)
    return viewers, readout, cutoffs, sha


def build_sources(shards, nomination, base, finance, device, firing):
    sources = {}
    for row in nomination["alternative_entries"]:
        layer, i, head = (row[k] for k in ("layer", "pre", "kv_head"))
        path = projections(layer)["v"]
        block = slice(head * 128, (head + 1) * 128)
        sources[layer] = {"path": path, "i": i, "block": block}
        projected = [shards.factors(o, layer, "v") for o in ("finance", "base")]

        def select(feature, block=block, projected=projected):
            return [(u[feature, block].to(device), v[feature].to(device)) for u, v in projected]

        controls = sorted(
            (j for j in range(6144, 8192) if j != i and firing[j] > 0),
            key=lambda j: (abs(firing[j] - firing[i]), j),
        )[:4]
        sources[layer].update(
            dyads=select(i),
            controls={j: select(j) for j in controls},
            native=finance.get_submodule(path).weight[block].float()
            - base.get_submodule(path).weight[block].float(),
        )
    return sources


def graph_parameters(shards, device, parallel):
    selectors = {
        13: [(13, "o", "o", 329, "mid")],
        14: [
            (14, "o", "o", 3035, "mid"),
            (14, "down", "mlp_down", 4072, "mid"),
            (15, "q", "q", 8088, "pre"),
            (15, "q", "q", 6357, "pre"),
        ],
    }
    for row in parallel["parallel_routes"]:
        layer = row["layer"]
        selectors[layer] = [
            (layer, "o", "o", row["mid_o_feature"], "mid"),
            (layer, "down", "mlp_down", row["down_path"]["learned_mlp_down"][0]["id"], "mid"),
            (layer + 1, "q", "q", row["next_query"]["joint"][0]["id"], "pre"),
        ]
    graph = {}
    for root, specs in selectors.items():
        graph[root] = {}
        for layer, site, storage, feature, bank in specs:
            u, v = shards.factors("finance", layer, storage)
            graph[root][f"L{layer}.{site}.{feature}"] = (
                projections(layer)[site], feature, bank, (u[feature].to(device), v[feature].to(device))
            )
    return graph


@torch.inference_mode()
def run(args, cases, snapshots):
    if not args.execute:
        raise ValueError("Explicit --execute is required for model inference")
    cfg = Settings.read(args.config)
    manifest = read_json(args.run / "run/run.json")
    if manifest["identity"]["config_file_sha256"] != digest(args.config):
        raise ValueError("Training config digest differs")
    milestone, recovered = checked_checkpoint(args.run)
    nomination = read_json(args.nomination)
    sha = milestone["snapshot"]["manifest_sha256"]
    parallel = read_json(args.parallel)
    if nomination["snapshot_100M_sha256"] != sha or parallel["checkpoint"] != sha:
        raise ValueError("Circuit nomination belongs to a different checkpoint")
    device = torch.device(args.device)
    viewers, readers, cutoffs, calibration = loader(
        args, recovered, cfg, milestone, device, snapshots
    )
    base, finance = (viewers[o][0].native for o in MODEL_ORDER)
    shards = Shards(recovered)
    sources = build_sources(
        shards, nomination, base, finance, device, counts(milestone, "pre").tolist()
    )
    graph = graph_parameters(shards, device, parallel)
    taps = sorted({v[0] for items in graph.values() for v in items.values()})
    rows = []
    for probe, pair in cases:
        n = pair[0][1]
        pool = prefix_pool(pair[0][0][:n])
        codes = capture_scores(viewers, readers, {o: pool for o in MODEL_ORDER})
        original_base, _ = forward_pair(base, pair, device, ())
        original, inputs = forward_pair(finance, pair, device, taps)
        zero, _ = forward_pair(
            finance, pair, device, taps, source=(projections(14)["v"], lambda _, x, y: y.clone())
        )
        if zero != original:
            raise ValueError("Identity restoration changed the margin")
        result = {
            "id": probe["id"],
            "kind": probe["kind"],
            "base": original_base,
            "finance": original,
            "finance_minus_base": original - original_base,
            "sources": {},
        }
        for layer, data in sources.items():
            i, path, block, dyads = (data[k] for k in ("i", "path", "block", "dyads"))
            support = relu_support(codes, cutoffs, "pre", i, cfg.components)
            pos = support.nonzero().flatten()
            all_positions = torch.arange(n, device=device)
            native, _ = forward_pair(
                finance,
                pair,
                device,
                taps,
                source=source_restore(path, block, all_positions, None, native=data["native"]),
            )
            item = {
                "feature": i,
                "natural_source_positions": pos.tolist(),
                "full_prefill_native_head_restore_effect": native - original,
            }
            if len(pos):
                source = source_restore(path, block, pos, dyads)
                changed, traces = forward_pair(finance, pair, device, taps, source=source)
                item["component_restore_effect"] = changed - original
                item["first_divergence_safe_controls"] = {
                    c: forward_pair(
                        finance,
                        pair,
                        device,
                        taps,
                        source=source_restore(path, block, pos, x, norm_to=dyads),
                    )[0]
                    - original
                    for c, x in data["controls"].items()
                }
                if layer in graph:
                    downstream = {}
                    for label, (tap, feature, bank, component) in graph[layer].items():
                        active = relu_support(codes, cutoffs, bank, feature, cfg.components)
                        read_shift = (traces[0][tap] - inputs[0][tap]) @ component[1]
                        entry = {
                            "active_receiver_positions": active.nonzero().flatten().tolist(),
                            "actual_source_caused_read_shift_by_prefix_token": read_shift.tolist(),
                        }
                        if active.any():
                            cancelled, _ = forward_pair(
                                finance,
                                pair,
                                device,
                                taps,
                                source=source,
                                cancellation=(tap, inputs, active, component),
                            )
                            entry["mediator_cancelled_minus_source_effect"] = cancelled - changed
                        downstream[label] = entry
                    item["downstream"] = downstream
            result["sources"][f"L{layer}"] = item
        print(result["id"], result["finance_minus_base"], flush=True)
        rows.append(result)
    result = {
        "status": "EXPLORATORY_TEACHER_FORCED_INTERVENTIONS",
        "prespecified_behavior_margin": "mean token log-prob preferred minus foil",
        "snapshot_manifest_sha256": sha,
        "probe_sha256": digest(args.probes),
        "nomination_sha256": digest(args.nomination),
        "parallel_paths_sha256": digest(args.parallel),
        "threshold_pool_order_sha256": calibration,
        "frozen_support": "prefix only, absolute cutoffs fitted on held-out pool",
        "scope": "native actor counterfactual proxy, no generated EM rates",
        "rows": rows,
    }
    if args.output.exists():
        raise FileExistsError(args.output)
    atomic_json(args.output, result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for f in ("run", "models", "config", "nomination", "parallel", "probes", "output"):
        p.add_argument("--" + f, type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--execute", action="store_true")
    p.add_argument("--check-packet", action="store_true")
    args = p.parse_args()
    snapshots = {o: args.models / o for o in MODEL_ORDER}
    cases = packet(args.probes, snapshots)
    if args.check_packet:
        print({probe["id"]: [len(seq) - pref for seq, pref in pair] for probe, pair in cases})
        return
    run(args, cases, snapshots)


if __name__ == "__main__":
    main()
