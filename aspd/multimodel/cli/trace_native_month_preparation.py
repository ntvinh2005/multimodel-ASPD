"""Trace bounded native source preparation in SmolLM2 and Granite."""

from __future__ import annotations

import argparse
import hashlib
import resource
import time
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import torch

from aspd.multimodel.cli.evaluate_temporal_convergence import HEADS, arm_donors, capture, fraction
from aspd.multimodel.cli.evaluate_temporal_format import hidden, jsonl, replace_hidden, seal, sealed
from aspd.multimodel.cli.prepare_aspd_v3_induction import _write_jsonl
from aspd.multimodel.cli.prepare_aspd_v3_negation import load_tokenizer_contract, read_contract
from aspd.multimodel.cli.trace_month_component import DATASET, matched_change
from aspd.multimodel.posthoc.artifacts import sha256_file
from aspd.multimodel.v3.models import load_frozen_v3_model
from aspd.multimodel.v3.temporal_receiver_paths import _BoundaryReached, replay_receiver_layer

# Prior independent source bounds, frozen before evaluating either fresh split.
SITES = {"smol": (15, 16, "span"), "granite": (31, 32, "last")}
NATIVE_ACTORS = ("attn", "mlp")
GRANITE_SCOPE = "granite-written-validation"


def source_clamp(out, scope, baseline=0):
    """Hold off-corridor native token states at the same-batch baseline."""
    x = out.clone()
    x[:, ~scope] = out[baseline, ~scope]
    return x


def restore_native_output(out, source):
    z = out.clone()
    z[:, source] = out[0, source]
    return z


@torch.no_grad()
def native_source_path(unit, rec, site, middle, native, head, edits, *, mode, restore=()):
    source, query = rec["source"], rec["positions"]["query"]
    if not site < middle < native or max(source) >= query or torch.count_nonzero(edits[0]):
        raise ValueError("invalid source or nonzero clean anchor edit")
    if mode not in ("last", "span") or set(restore) - set(NATIVE_ACTORS):
        raise ValueError("unknown native source mode or restoration")
    layers = unit.text_backbone.layers
    ids = torch.tensor([rec["ids"]], device=edits.device).expand(len(edits), -1).contiguous()
    scope = torch.zeros(ids.shape[-1], device=edits.device, dtype=torch.bool)
    scope[source] = True
    edit_pos = [source[-1]] if mode == "last" else source
    seen = {}

    def propagate(j):
        def hook(_m, _i, out):
            x = hidden(out)
            if j == site:
                if not torch.equal(x, x[0].expand_as(x)):
                    raise ValueError("clean rows differ before native operation test")
                x = x.clone()
                x[:, edit_pos] += edits[:, None].to(x.dtype)
            return replace_hidden(out, source_clamp(x, scope))

        return hook

    def operation(name):
        def hook(_m, _i, out):
            x = hidden(out)
            seen[f"{name}_source_write"] = x[:, source].cpu()
            if name in restore:
                x = restore_native_output(x, source)
                return replace_hidden(out, x)
            return out

        return hook

    def value(_m, _in, out):
        attn = layers[native].self_attn
        x = out.reshape(len(edits), ids.shape[-1], -1, attn.head_dim)
        kv = head // (attn.config.num_attention_heads // x.shape[-2])
        if float((x[:, ~scope] - x[0, ~scope]).abs().max()) > 1e-5:
            raise ValueError("late native V violates off-corridor boundary")
        seen["value"] = x[:, source, kv].cpu()
        raise _BoundaryReached

    with ExitStack() as stack:
        for j in range(site, native):
            stack.callback(layers[j].register_forward_hook(propagate(j)).remove)
        stack.callback(layers[middle].self_attn.register_forward_hook(operation("attn")).remove)
        stack.callback(layers[middle].mlp.register_forward_hook(operation("mlp")).remove)
        stack.callback(layers[native].self_attn.v_proj.register_forward_hook(value).remove)
        try:
            unit.forward_model(input_ids=ids, use_cache=False, logits_to_keep=1, return_dict=True)
        except _BoundaryReached:
            pass
        else:
            raise ValueError("native source replay missed the late V projection")
    return seen


def orthogonal_content(x, controls):
    """Remove the declared nuisance directions from one matched-family donor."""
    mat = torch.stack(controls, dim=1)
    coeff = torch.linalg.lstsq(mat, x[:, None], rcond=1e-5).solution
    return x - (mat @ coeff).squeeze(1)


def native_restoration_arms(scope, recipient_format):
    if scope == GRANITE_SCOPE:
        operations = (("mlp",),) if recipient_format == "day_first" else ()
        sources = (
            "cross_changed",
            "cross_content_residual",
            "cross_code_matched_norm",
            "matched_norm",
        )
        return operations, sources
    return (("attn",), ("mlp",), ("attn", "mlp")), ("cross_changed",)


def evaluate(unit, cases, measures, site, middle, mode, device, *, scope="full"):
    per_group = defaultdict(dict)
    for r in cases:
        per_group[r["group"]][r["role"], r["format"], r["label"]] = r
    for r in cases:
        if r["role"] != "date":
            continue
        idx = per_group[r["group"]]
        native, head = HEADS[unit.key]
        raw = r["models"][unit.key]
        base = measures[r["id"]]
        foil = measures[idx["date", r["format"], r["foil"]]["id"]]
        msg_axis = (
            foil["message"] * (base["mass"].sum() / foil["mass"].sum().clamp_min(1e-12))
            - base["message"]
        )
        mlp_axis = foil["mlp_write"] - base["mlp_write"]
        summary_index = 0 if mode == "last" else 1

        def get(example, summary_index=summary_index):
            return measures[example["id"]]["states"][site, summary_index]

        raw_arms = arm_donors(r, idx, get)
        crossed = raw_arms["cross_changed"]
        donor_fmt = "iso" if r["format"] == "day_first" else "day_first"
        m, b = r["label"], r["foil"]
        code = get(idx["code", donor_fmt, b]) - get(idx["code", donor_fmt, m])
        controls = [code]
        if donor_fmt == "iso":
            controls.append(
                get(idx["day_number", donor_fmt, b]) - get(idx["day_number", donor_fmt, m])
            )
        residual_content = orthogonal_content(crossed, controls)
        amplitude = float(crossed.norm())
        raw_arms["cross_content_residual"] = matched_change(residual_content, amplitude)
        raw_arms["cross_code_matched_norm"] = matched_change(code, amplitude)
        raw_arms["matched_norm"] = matched_change(
            torch.randn(
                crossed.shape,
                generator=torch.Generator().manual_seed(
                    int(hashlib.sha256(r["id"].encode()).hexdigest()[:12], 16)
                ),
            ),
            amplitude,
        )
        keys = list(raw_arms)
        live_edits = torch.stack(list(raw_arms.values())).to(device)
        live = native_source_path(unit, raw, site, middle, native, head, live_edits, mode=mode)
        arms = live["value"] - live["value"][0]
        # Equal kernel shapes keep the independent clean preflight from
        # conflating restoration with FP32 variation between batch kernels.
        edits = torch.zeros_like(live_edits)
        operations, sources = native_restoration_arms(scope, r["format"])
        for i, label in enumerate(sources, start=1):
            edits[i] = raw_arms[label].to(device)
        restoration = {}
        for actors in operations:
            shot = native_source_path(
                unit, raw, site, middle, native, head, edits, mode=mode, restore=actors
            )
            if float((shot["value"][0] - live["value"][0]).abs().max()) > 1e-5:
                raise ValueError("restoration changed clean native V")
            key = "restore_" + "_".join(actors)
            for i, label in enumerate(sources, start=1):
                suffix = "" if label == "cross_changed" else f"_{label}"
                restoration[key + suffix] = (shot["value"][i] - shot["value"][0]).unsqueeze(0)
        delta = torch.cat([arms, *restoration.values()])
        messages = delta.transpose(1, 2) @ base["mass"]
        output = replay_receiver_layer(
            unit,
            raw["ids"],
            native,
            head,
            raw["positions"]["query"],
            list(messages.to(device)),
            device=device,
            use_deltas=True,
        )
        response = (
            output["mlp_write_before"][1 : len(delta) + 1].cpu()
            - output["mlp_write_before"][0].cpu()
        )
        if float(messages[0].abs().max()) > 1e-5 or float(response[0].abs().max()) > 1e-5:
            raise ValueError("native identity did not reproduce the clean receiver")
        discrepancy = float((live["value"][0] - base["value"]).abs().max())
        message_noise = discrepancy * float(base["mass"].sum()) * messages.shape[-1] ** 0.5
        yield {
            "example": r["id"],
            "group": r["group"],
            "format": r["format"],
            "label": m,
            "anchors": r["anchors"],
            "source_positions": raw["source"],
            "source_ids": [raw["ids"][i] for i in raw["source"]],
            "query": raw["positions"]["query"],
            "site": site,
            "middle": middle,
            "mode": mode,
            "native_receiver": native,
            "native_head": head,
            "same_batch_identity_l2": float(response[0].norm()),
            "capture_value_max_abs_error": discrepancy,
            "message_floor_l2": message_noise,
            "matched_shift_norm": amplitude,
            "source_cross_residual_norm": float(residual_content.norm()),
            "native_operations": {
                key: float((live[key][keys.index("cross_changed")] - live[key][0]).norm())
                for key in ("attn_source_write", "mlp_source_write")
            },
            "arms": {
                key: {
                    "message_fraction": fraction(messages[i], msg_axis),
                    "mlp_fraction": fraction(response[i], mlp_axis),
                    "message_l2": float(messages[i].norm()),
                    "mlp_l2": float(response[i].norm()),
                }
                for i, key in enumerate([*keys, *restoration])
            },
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--prepared", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model", choices=SITES, required=True)
    p.add_argument("--split", choices=("discovery", "heldout"), default="discovery")
    p.add_argument("--plan", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--scope", choices=("full", GRANITE_SCOPE), default="full")
    args = p.parse_args()
    start = time.monotonic()
    _, ref = read_contract(args.config)
    prep, digest = sealed(args.prepared)
    if prep["dataset"] != DATASET or prep["checkpointSha256"] != ref["checkpoint_manifest_sha256"]:
        raise ValueError("native replay requires the new frozen matched-family preparation")
    previous = None
    if args.scope == GRANITE_SCOPE and (args.split != "heldout" or args.model != "granite"):
        raise ValueError("the Granite written-recipient scope requires the frozen Granite holdout")
    if args.split == "heldout":
        d, previous = sealed(args.plan)
        if (
            d["prepared_sha"] != digest
            or d["model"] != args.model
            or d["split"] != "discovery"
            or d.get("scope", "full") != args.scope
        ):
            raise ValueError("holdout requires same-model sealed discovery")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    registry, _ = load_tokenizer_contract(ref)
    unit = load_frozen_v3_model(registry[args.model], args.device, local_files_only=True)
    unit.forward_model.float().config._attn_implementation = "eager"
    site, middle, mode = SITES[args.model]
    cases = [
        r
        for r in jsonl(args.prepared / f"{args.split}.jsonl")
        if r["role"] in ("date", "same", "field", "code", "day_number")
    ]
    measures = {
        r["id"]: capture(unit, r["models"][args.model], *HEADS[args.model], args.device)[0]
        for r in cases
    }
    output = list(
        evaluate(unit, cases, measures, site, middle, mode, args.device, scope=args.scope)
    )
    args.output.mkdir()
    _write_jsonl(args.output / "native-preparation.jsonl", output)
    seal(
        args.output,
        {
            "dataset": DATASET,
            "model": args.model,
            "split": args.split,
            "scope": args.scope,
            "prepared_sha": digest,
            "discovery_sha": previous,
            "checkpoint_sha": prep["checkpointSha256"],
            "site": site,
            "restoration_layer": middle,
            "mode": mode,
            "records": len(output),
            "seconds": time.monotonic() - start,
            "gpu_reserved_bytes": torch.cuda.max_memory_reserved(),
            "rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "driver_sha": sha256_file(Path(__file__)),
        },
        ["native-preparation.jsonl"],
    )


if __name__ == "__main__":
    main()
