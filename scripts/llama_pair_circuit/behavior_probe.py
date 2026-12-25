"""Teacher-forced pre-divergence circuit assay for the two-owner Finance snapshot."""

import argparse
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed.checkpoint as dcp
from aspd.multimodel.llama_four.data import Corpus
from aspd.multimodel.llama_four.identity import effective_weights
from aspd.multimodel.llama_four.native import load_native, source_layouts, tokenizers
from aspd.multimodel.llama_four.replay import continuation_margin
from aspd.multimodel.llama_four.settings import Settings
from aspd.multimodel.llama_four.trainer import Owner
from aspd.multimodel.llama_four.verification import contrastive_inputs
from aspd.multimodel.v3.llama_four import FourWayReadout
from aspd.multimodel.v3.production_stream import ModelPoolInputs
from aspd.multimodel.v3.uab_aspd import OwnedBus
from operator_scan import LAYER, OWNERS, checked_checkpoint, load_factors, read_json


def load_module(snapshot, rank, prefix, module):
    state = module.state_dict()
    tensors = {f"model.{prefix}.{key}": value for key, value in state.items()}
    dcp.load(
        tensors,
        storage_reader=dcp.FileSystemReader(snapshot / f"rank-{rank:05d}/dcp"),
        no_dist=True,
    )
    module.load_state_dict({k: tensors[f"model.{prefix}.{k}"] for k in state})
    return module.eval().requires_grad_(False)


def prefix_pool(ids):
    length = len(ids)
    return ModelPoolInputs((tuple(ids),), ((1,) * length,), (0,) * length, tuple(range(length)))


def capture_scores(viewers, readout, inputs):
    z = {}
    for owner in OWNERS:
        obj, bus = viewers[owner]
        cap = Owner.capture(obj, inputs)
        z[owner] = {
            name: bus[name].encode(val).unsqueeze(-2) for name, val in Owner.truth(cap).items()
        }
        del cap
    return {
        name: reader(
            {owner: z[owner][name] for owner in OWNERS},
            torch.ones(z["base"][name].shape[:2], dtype=torch.bool, device=z["base"][name].device),
        )[0]
        for name, reader in readout.items()
    }


def thresholds(z, cfg):
    split = cfg.components * 3 // 4
    return {
        bank: torch.stack(
            [
                scores[:, :split].flatten().topk(cfg.shared_k * len(scores)).values[-1],
                scores[:, split:].flatten().topk(cfg.delta_k * len(scores)).values[-1],
            ]
        )
        for bank, scores in z.items()
    }


def operator(x, factor, idx, block):
    u, v = factor["v", "U"][idx, block], factor["v", "V"][idx]
    return (x @ v).unsqueeze(-1) * u


def restore_slice(output, action, positions, block):
    replacement = output.clone()
    patch = (output[0, positions, block].float() - action).to(output.dtype)
    replacement[0, positions, block] = patch
    return replacement


def native_margin(model, pair, *, intervention=None, device):
    original_values = []
    o_inputs = []
    path = f"model.layers.{LAYER}.self_attn"
    with ExitStack() as stack:
        if intervention is not None:
            h = model.get_submodule(path + ".v_proj").register_forward_hook(intervention)
            stack.callback(h.remove)

        def observe(_module, args):
            o_inputs.append(args[0][0, : pair[len(o_inputs)][1]].float().clone())

        h = model.get_submodule(path + ".o_proj").register_forward_pre_hook(observe)
        stack.callback(h.remove)
        for seq, prefix in pair:
            ids = torch.tensor([seq], device=device)
            logits = model(ids, use_cache=False).logits[0]
            original_values.append(continuation_margin(logits, ids, prefix)[1])
    return float(original_values[0] - original_values[1]), o_inputs[0]


def match_ids(receipt, chosen, firings):
    # Fixed across behavior probes. Match partition and held-out firing count.
    candidates = {x["pre_id"] for x in receipt["candidates"]}
    limit = len(firings)
    split = limit * 3 // 4
    window = range(0, split) if chosen < split else range(split, limit)
    return sorted(
        (i for i in window if i not in candidates and firings[i] > 0),
        key=lambda i: (abs(firings[i] - firings[chosen]), i),
    )[:4]


@torch.inference_mode()
def run(args):
    cfg = Settings.read(args.config)
    milestone, snapshot = checked_checkpoint(args.run)
    selected = read_json(args.nomination)
    if selected["snapshot_sha256"] != milestone["snapshot"]["manifest_sha256"]:
        raise ValueError("Nomination belongs to a different snapshot")
    candidate = selected["candidates"][0]
    pre = candidate["pre_id"]
    mid = candidate["mid_o_candidates"][0]["mid_id"]
    device = torch.device(args.device)
    _, layouts = source_layouts(cfg)
    snapshots = {o: args.models / o for o in OWNERS}
    tok = tokenizers(snapshots)
    probes = read_json(args.probes)
    cases = [contrastive_inputs(tok["base"], x, chat=True) for x in probes]
    if cases != [contrastive_inputs(tok["finance"], x, chat=True) for x in probes]:
        raise ValueError("Probes do not share the native tokenizer")
    expected = read_json(args.run / "run/effective-weights.json")["models"]
    viewers = {}
    for rank, o in enumerate(OWNERS):
        model, _ = load_native(cfg, layouts[o], snapshots, device, keep_reference=False)
        if effective_weights(model) != expected[o]:
            raise ValueError(f"Effective weights changed for {o}")
        bus = {
            site: load_module(
                snapshot,
                rank,
                "bus." + site,
                OwnedBus(8, layouts[o].hidden_size, cfg.bus_width, cfg.trunk_blocks).to(device),
            )
            for site in ("pre", "mid")
        }
        viewers[o] = (
            SimpleNamespace(native=model, layout=layouts[o], device=device, spec=cfg),
            bus,
        )
    readout = {
        site: load_module(
            snapshot,
            0,
            "readout." + site,
            FourWayReadout(
                cfg.bus_width, cfg.components, cfg.zscore_epsilon, model_order=OWNERS
            ).to(device),
        )
        for site in ("pre", "mid")
    }
    corpus = Corpus(args.run / "aligned.sqlite", cfg)
    try:
        calibration, digest = corpus.reader("validation").pool(cfg.pool)
    finally:
        corpus.close()
    if digest != milestone["evaluation"]["ordered_pool_sha256"][0]:
        raise ValueError("Gating reference pool differs from the checkpoint")
    cutoff = thresholds(capture_scores(viewers, readout, calibration), cfg)
    # Only L14 V/O arrays are loaded, with no optimizer or entire factor bank.
    factors = [
        {k: v.to(device) for k, v in load_factors(snapshot, rank, ("v", "o")).items()}
        for rank in range(2)
    ]
    base, finance = (viewers[o][0].native for o in OWNERS)
    dim = layouts["base"].head_dim
    block = slice(candidate["kv_head"] * dim, (candidate["kv_head"] + 1) * dim)
    native_path = f"model.layers.{LAYER}.self_attn.v_proj"
    true_delta = (
        finance.get_submodule(native_path).weight[block].float()
        - base.get_submodule(native_path).weight[block].float()
    )
    from operator_scan import counts

    controls = match_ids(selected, pre, counts(milestone, "pre").tolist())
    read = factors[1]["o", "V"][mid]
    results = []
    for probe, pair in zip(probes, cases, strict=True):
        prefix = pair[0][1]
        ids = pair[0][0][:prefix]
        if len(ids) < 2 or pair[1][0][:prefix] != ids:
            raise ValueError("Behavior and foil prefix differ")
        z = capture_scores(viewers, readout, {o: prefix_pool(ids) for o in OWNERS})
        pre_active = (z["pre"][:, pre] >= cutoff["pre"][int(pre >= cfg.components * 3 // 4)]) & (
            z["pre"][:, pre] > 0
        )
        mid_active = (z["mid"][:, mid] >= cutoff["mid"][int(mid >= cfg.components * 3 // 4)]) & (
            z["mid"][:, mid] > 0
        )
        src = pre_active.nonzero().flatten()

        def ranked_action(values, index):
            return operator(values, factors[1], index, block) - operator(
                values, factors[0], index, block
            )

        def patch(positions, mode, index=None):
            def hook(_module, inp, out):
                x = inp[0][0, positions].float()
                if mode == "native":
                    change = x @ true_delta.T
                else:
                    change = ranked_action(x, index)
                    if mode == "control":
                        change = change * (
                            ranked_action(x, pre).norm(dim=-1, keepdim=True)
                            / change.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                        )
                return restore_slice(out, change, positions, block)

            return hook

        base_margin, _ = native_margin(base, pair, device=device)
        fin_margin, initial = native_margin(finance, pair, device=device)
        sham, _ = native_margin(
            finance, pair, intervention=lambda _, args, x: x.clone(), device=device
        )
        if fin_margin != sham:
            raise ValueError("Identity intervention changed native behavior margin")
        full, _ = native_margin(
            finance,
            pair,
            intervention=patch(torch.arange(prefix, device=device), "native"),
            device=device,
        )
        row = {
            "id": probe["id"],
            "kind": probe["kind"],
            "native_base": base_margin,
            "native_finance": fin_margin,
            "finance_full_head_restore": full,
            "valid_prefill_tokens": prefix,
            "natural_source_token_positions": src.tolist(),
            "thresholded_destination_token_positions": mid_active.nonzero().flatten().tolist(),
        }
        if len(src):
            change, react = native_margin(
                finance, pair, intervention=patch(src, "candidate", pre), device=device
            )
            row.update(
                finance_component_restore=change,
                destination_read_shift=(react - initial).matmul(read).tolist(),
                finance_matched_component_controls=[
                    native_margin(
                        finance, pair, intervention=patch(src, "control", index), device=device
                    )[0]
                    for index in controls
                ],
            )
        results.append(row)
        print(row, flush=True)
    return {
        "scope": "teacher_forced_prefill_only",
        "snapshot_sha256": selected["snapshot_sha256"],
        "probes_sha256": hashlib.sha256(args.probes.read_bytes()).hexdigest(),
        "source_feature": pre,
        "destination_feature": mid,
        "norm_matched_controls": controls,
        "cutoff_pool_sha256": digest,
        "thresholds": {k: v.tolist() for k, v in cutoff.items()},
        "delta_action": "subtract finance-minus-reference component on Finance physical inputs",
        "limit": "frozen gates thresholded outside the reference pool. Recorded margin is a proxy.",
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser()
    for name in ("run", "models", "config", "nomination", "probes", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    result = run(args)
    with args.output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
