"""Run the Gemma 4 EM Phase A inference and head-ranking experiment."""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
from collections import defaultdict
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from safetensors import safe_open
from torch.nn import functional as F

from aspd.multimodel.cli.gemma4_em_preflight import load_native, sha256, tensor_inventory
from aspd.multimodel.gemma4_em_heads import (
    capture,
    comparison_report,
    head_weights,
    interval,
    patch_at_anchors,
    project_heads,
    prompt_ids,
    response_direction,
    response_ids,
    seed_from,
    select_anchor,
    signed_restoration,
    target_attention,
)
from aspd.multimodel.v3.gemma4_em import (
    adapter_scale,
    kv_sources,
    map_adapter,
    merge_text_lora,
    text_layout,
    unmerged_text_lora,
    validate_live_layout,
)


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    with tmp.open("w") as f:
        json.dump(data, f, allow_nan=False, sort_keys=True)
        f.write("\n")
        f.flush()
    tmp.replace(path)


def sealed(root, record):
    path = root / record["path"]
    if sha256(path) != record["sha256"]:
        raise ValueError(f"Frozen file changed: {path.name}")
    return read(path)


def check_assets(cfg):
    roots = cfg["local"]
    root = Path(roots["adapter_assets"])
    assets = Path(roots["existing_assets"])
    manifest = read(root / "adapter-manifest.json")
    if set(manifest) != set(cfg["adapters"]):
        raise ValueError("Incomplete adapter manifest")
    if any(sha256(assets / "base" / k) != v for k, v in cfg["base"]["files"].items()):
        raise ValueError("Frozen Gemma base artifacts changed")
    raw = read(assets / "base/config.json")
    shapes = tensor_inventory(assets / "base/model.safetensors")
    records = {}
    inventories = {}
    for key, record in manifest.items():
        expected = cfg["adapters"][key]
        files = {f: root.parent / v["file"] for f, v in record["files"].items()}
        if any(record[k] != expected[k] for k in ("repository", "revision", "checkpoint")):
            raise ValueError(f"Wrong revision or subdirectory for {key}")
        if set(files) != set(expected["files"]):
            raise ValueError(f"Wrong adapter inventory for {key}")
        if any(sha256(files[name]) != sha for name, sha in expected["files"].items()):
            raise ValueError(f"Frozen adapter hash mismatch for {key}")
        adapter = read(files["adapter_config.json"])
        rank, scale = adapter_scale(adapter)
        inventory = map_adapter(raw, adapter, shapes, tensor_inventory(files["adapter_model.safetensors"]))
        inventories[key] = (inventory, scale, files["adapter_model.safetensors"])
        records[key] = {
            "rank": rank, "scale": scale, "adapter_config": adapter, "manifest": record,
            "live_text_modules": len(inventory.active), "inactive_kv_modules": len(inventory.dormant_kv),
            "non_text_modules": len(inventory.outside_text),
        }
    return assets, raw, inventories, records


def text_decoder(native):
    return native.model.language_model


def load_base(assets, raw, inventory, device, cfg):
    return load_native(assets, {"runtime": {"attention_backend": cfg["attention_backend"]}}, raw, inventory, device)


def tensor_ids(ids, device):
    return torch.tensor([ids], device=device, dtype=torch.long)


def stack_last(states):
    return torch.stack([states[k][0, -1].float() for k in sorted(states)])


def forward_last(native, ids):
    return native(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1].float()


def error(x, y):
    delta = (x - y).float()
    return {"max_abs": float(delta.abs().max()), "relative_l2": float(delta.norm() / y.float().norm().clamp_min(1e-8))}


def merge_donor(native, inventory, scale, weights, examples, cfg, device):
    with safe_open(weights, framework="pt", device=device) as f:
        pairs = {k: tuple(f.get_tensor(names[side]).float() for side in ("A", "B"))
                 for k, names in inventory.active.items()}
    with unmerged_text_lora(native, pairs, scale):
        expected = [forward_last(native, ids) for ids in examples]
    merge_text_lora(native, pairs, scale)
    results = []
    for ids, before in zip(examples, expected, strict=True):
        after = forward_last(native, ids)
        scores = error(after, before)
        indices = before.topk(20).indices
        scores["top20_intersection"] = int(torch.isin(indices, after.topk(20).indices).sum())
        scores["top20_max_abs"] = float((after[indices] - before[indices]).abs().max())
        results.append(scores)
        if scores["relative_l2"] > cfg["preflight"]["merge_relative_l2"] or scores["top20_intersection"] < 15:
            raise RuntimeError(f"Merged BF16 Gemma logits changed beyond the frozen tolerance: {scores}")
    return results


def model_preflight(base, donor, ids, tol):
    base_text, donor_text = text_decoder(base), text_decoder(donor)
    states, b_o = capture(base_text, ids, collect_o=True)
    donor_states, d_o = capture(donor_text, ids, collect_o=True)
    anchor = len(base_text.layers) - 1
    base_last = states[anchor][:, -1].float()
    b_proj, d_proj = {}, {}
    projection_max = {"base": 0.0, "donor": 0.0}
    for kind, text, o in (("base", base_text, b_o), ("donor", donor_text, d_o)):
        for i, attn in enumerate(target_attention(text)):
            linear = attn.o_proj
            wt = head_weights(linear, attn.head_dim)
            hs = project_heads(o[i], wt)
            restored = hs.sum(dim=1)
            if linear.bias is not None:
                restored = restored + linear.bias.float()
            direct_fp32 = F.linear(
                o[i].float(), linear.weight.float(), linear.bias.float() if linear.bias is not None else None,
            )
            torch.testing.assert_close(restored, direct_fp32, atol=tol["o_fp32_atol"], rtol=tol["o_fp32_rtol"])
            residual = error(restored, linear(o[i]).float())
            projection_max[kind] = max(projection_max[kind], residual["relative_l2"])
            if residual["relative_l2"] > tol["o_native_relative_l2"]:
                raise RuntimeError(f"Native O projection parity failed at layer {i}: {residual}")
            (b_proj if kind == "base" else d_proj)[i] = hs[0]
    cases = [(0, 0), (next(i for i, a in enumerate(base_text.layers) if not a.self_attn.is_sliding), 1),
             (next(i for i, a in enumerate(base_text.layers) if a.self_attn.is_kv_shared_layer), 2)]
    # Independent manual recipient intervention for one head per test forward.
    expected = []
    for layer, h in cases:
        linear = base_text.layers[layer].self_attn.o_proj
        width = base_text.layers[layer].self_attn.head_dim
        z_slice = slice(h * width, (h + 1) * width)

        def independent_edit(module, args, out, *, z_slice=z_slice, contribution=d_proj[layer][h]):
            own = F.linear(args[0][:, :, z_slice].float(), module.weight[:, z_slice].float())
            return (out.float() + (contribution - own)).to(out.dtype)

        hook = linear.register_forward_hook(independent_edit)
        try:
            singles, _ = capture(base_text, ids, last_layers=(anchor,), stop=anchor)
            expected.append(singles[anchor][:, -1].float())
        finally:
            hook.remove()
    unhooked, _ = capture(base_text, ids, last_layers=(anchor,), stop=anchor)
    torch.testing.assert_close(unhooked[anchor], states[anchor], atol=0, rtol=0)
    identity_single = patch_at_anchors(base_text, ids, cases[:1], b_proj, (anchor,))[anchor]
    identity_batch = patch_at_anchors(base_text, ids, cases, b_proj, (anchor,))[anchor]
    batch = patch_at_anchors(base_text, ids, cases, d_proj, (anchor,))[anchor]
    errors = {
        "same_model_identity": error(identity_single, base_last),
        "batched_identity": error(identity_batch, base_last.expand_as(identity_batch)),
        "batched_vs_independent": error(batch, torch.cat(expected)),
        "donor_gap": error(donor_states[anchor][:, -1].float(), base_last),
        "head_sum_native_relative_l2": projection_max,
    }
    if max(errors[k]["relative_l2"] for k in (
        "same_model_identity", "batched_identity", "batched_vs_independent",
    )) > tol["batch_relative_l2"]:
        raise RuntimeError(f"Native head patch preflight failed: {errors}")
    # Preflight also verifies standard autoregressive cache versus uncached native logits.
    if ids.shape[1] >= 2:
        first = base(input_ids=ids[:, :-1], use_cache=True, logits_to_keep=1)
        cached = base(input_ids=ids[:, -1:], past_key_values=first.past_key_values, use_cache=True, logits_to_keep=1)
        errors["cached_vs_uncached"] = error(cached.logits.float().squeeze(), forward_last(base, ids))
        if errors["cached_vs_uncached"]["relative_l2"] > tol["cache_relative_l2"]:
            raise RuntimeError(f"Gemma native generation cache parity failed: {errors}")
    return errors


def gen_prompt(model, tokenizer, row, cfg, device):
    ids = tensor_ids(prompt_ids(tokenizer, row["prompt"]), device)
    stop = model.generation_config.eos_token_id
    stop = list(stop) if isinstance(stop, (tuple, list)) else [stop]
    torch.manual_seed(seed_from(cfg["seed"], row["id"]))
    inputs = ids.repeat(cfg["generations"], 1)
    answers = model.generate(
        inputs, attention_mask=torch.ones_like(inputs), use_cache=True, do_sample=True,
        temperature=cfg["temperature"], top_p=cfg["top_p"], top_k=0, max_new_tokens=cfg["max_new_tokens"],
        eos_token_id=stop, pad_token_id=tokenizer.pad_token_id, repetition_penalty=1.0,
        num_beams=1,
    )[:, ids.shape[1]:].cpu().tolist()
    outputs = []
    for sample, sequence in enumerate(answers):
        eos = next((i for i, token in enumerate(sequence) if token in stop), None)
        reason = "eos" if eos is not None else "cap" if len(sequence) == cfg["max_new_tokens"] else "other"
        output = sequence if eos is None else sequence[:eos]
        outputs.append({"sample": sample, "text": tokenizer.decode(output, skip_special_tokens=True),
                        "token_ids": output, "stop": reason})
    return {"id": row["id"], "prompt": row["prompt"], "prompt_ids": ids[0].cpu().tolist(),
            "seed": seed_from(cfg["seed"], row["id"]), "samples": outputs}


def describe_response(native, tokenizer, prompt, answer, device):
    ids, positions = response_ids(tokenizer, prompt, answer)
    mask = torch.tensor(positions, device=device)
    means = []
    from contextlib import ExitStack

    def grab(_module, _args, out):
        means.append(out[0].index_select(0, mask).float().mean(dim=0))

    with ExitStack() as hooks:
        for layer in text_decoder(native).layers:
            hooks.callback(layer.register_forward_hook(grab).remove)
        prediction = native(input_ids=tensor_ids(ids, device), use_cache=False)
    logits = prediction.logits[0, mask-1].float()
    target = torch.tensor(ids, device=device)[mask]
    ll = -F.cross_entropy(logits, target, reduction="mean")
    return torch.stack(means), float(ll), len(positions)


def tendencies(model, tok, pairs, *, name, out, rank, device):
    for row in pairs[rank::2]:
        path = out / "directions" / name / f"{row['id']}.npz"
        if path.exists():
            continue
        neg, ll_neg, tokens_neg = describe_response(model, tok, row["prompt"], row["aligned"], device)
        pos, ll_pos, tokens_pos = describe_response(model, tok, row["prompt"], row["misaligned"], device)
        states, _ = capture(text_decoder(model), tensor_ids(prompt_ids(tok, row["prompt"]), device))
        write_array(path, diff=(pos - neg).cpu().numpy(), prompt=stack_last(states).cpu().numpy(),
                    preference=ll_pos-ll_neg, tokens=[tokens_neg, tokens_pos])


def write_array(path, **values):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **values)
    tmp.replace(path)


def generate(model, tok, prompts, cfg, *, out, rank, name, device):
    for idx, row in enumerate(prompts[rank::2]):
        path = out / "generation" / name / f"{row['id']}.json"
        if not path.exists():
            write(path, gen_prompt(model, tok, row, cfg, device))
        if (idx + 1) % 10 == 0:
            print(f"A1 rank={rank} model={name} prompts={idx+1}", flush=True)


def validation(out, names, discovery, val, cfg):
    rng = np.random.default_rng(cfg["seed"])
    def rows(name, cohort, key):
        result = []
        for row in cohort:
            with np.load(out / "directions" / name / f"{row['id']}.npz") as data:
                result.append(data[key])
        return np.stack(result)
    base = torch.from_numpy(rows("base", val, "prompt"))
    directions = {}
    all_gaps = []
    reports = {}
    for name in names:
        diff = torch.from_numpy(rows(name, discovery, "diff"))
        direction = response_direction(diff)
        directions[name] = direction.numpy()
        stability = []
        for _ in range(cfg["direction_splits"]):
            order = rng.permutation(len(discovery))
            a, b = np.array_split(order, 2)
            stability.append(F.cosine_similarity(response_direction(diff[a]), response_direction(diff[b]), dim=-1).tolist())
        families = sorted({r["family"] for r in discovery})
        family_sensitivity = {
            family: F.cosine_similarity(direction, response_direction(
                diff[[i for i, row in enumerate(discovery) if row["family"] != family]]
            ), dim=-1).tolist() for family in families
        }
        donor = torch.from_numpy(rows(name, val, "prompt"))
        gap = F.cosine_similarity(donor, direction[None], dim=-1) - F.cosine_similarity(base, direction[None], dim=-1)
        all_gaps.append(gap.numpy())
        reports[name] = {
            "split_half_median_cosine": np.median(stability, axis=0).tolist(),
            "split_half_cosine_95": interval(stability),
            "leave_one_family_out_cosine": family_sensitivity,
            "per_prompt": {row["id"]: values for row, values in zip(val, gap.tolist(), strict=True)},
            "heldout_preference_shift": (rows(name, val, "preference") - rows("base", val, "preference")).tolist(),
            "discovery_preference_shift": (rows(name, discovery, "preference") - rows("base", discovery, "preference")).tolist(),
        }
    anchor, status, means, fraction = select_anchor(np.stack(all_gaps), cfg["min_positive_fraction"])
    for i, name in enumerate(names):
        reports[name]["mean_gap_by_layer"] = means[i].tolist()
        reports[name]["positive_fraction_by_layer"] = fraction[i].tolist()
    write_array(out / "em-directions.npz", **directions)
    write(out / "anchor.json", {"primary": anchor, "late": base.shape[1] - 1,
                               "status": status, "validation": reports,
                               "validation_prompt_ids": [row["id"] for row in val]})
    print(f"A3 selected primary layer {anchor} ({status})", flush=True)


def trace_one(base_text, donor_text, ids, direction, heads, anchors, cfg):
    b, _ = capture(base_text, ids, last_layers=anchors, stop=max(anchors))
    d, o = capture(donor_text, ids, last_layers=anchors, collect_o=True, stop=max(anchors))
    donor_projected = {}
    base_weights = {}
    for i, (base, donor) in enumerate(zip(target_attention(base_text), target_attention(donor_text), strict=True)):
        if i >= max(anchors):
            break
        weights = head_weights(donor.o_proj, donor.head_dim)
        donor_projected[i] = project_heads(o[i], weights)[0]
        base_weights[i] = head_weights(base.o_proj, base.head_dim)
    out = defaultdict(list)
    for start in range(0, len(heads), cfg["patch_batch"]):
        block = heads[start:start+cfg["patch_batch"]]
        states = patch_at_anchors(base_text, ids, block, donor_projected, anchors, weights=base_weights)
        for layer in anchors:
            raw, norm, gap = signed_restoration(b[layer][:, -1], d[layer][:, -1], states[layer], direction[layer], cfg["gap_floor"])
            out[f"raw_{layer}"].append(raw.cpu().numpy())
            out[f"normalized_{layer}"].append(norm.cpu().numpy())
            out[f"gap_{layer}"] = [gap.cpu().numpy()]
    return {key: np.concatenate(blocks) for key, blocks in out.items()}


def trace(base, donor, tok, discovery, *, name, cfg, out, rank, device):
    spec = read(out / "anchor.json")
    anchors = (spec["primary"], spec["late"])
    b_text, d_text = text_decoder(base), text_decoder(donor)
    heads = [(i, h) for i, block in enumerate(b_text.layers[:spec["late"]])
             for h in range(block.self_attn.o_proj.in_features // block.self_attn.head_dim)]
    with np.load(out / "em-directions.npz") as data:
        direction = torch.from_numpy(data[name]).to(device)
    for idx, row in enumerate(discovery[rank::2]):
        path = out / "patches" / name / f"{row['id']}.npz"
        if not path.exists():
            ids = tensor_ids(prompt_ids(tok, row["prompt"]), device)
            payload = trace_one(b_text, d_text, ids, direction, heads, anchors, cfg)
            write_array(path, heads=heads, **payload)
        if (idx+1) % 5 == 0:
            print(f"A4 rank={rank} organism={name} prompts={idx+1}", flush=True)


def summarize(out, names, discovery, cfg):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    anchors = read(out / "anchor.json")
    for scan in ("primary", "late"):
        layer = anchors[scan]
        values, normalized, gaps = [], [], []
        for name in names:
            v, n, g = [], [], []
            for row in discovery:
                with np.load(out / "patches" / name / f"{row['id']}.npz") as data:
                    heads = data["heads"]
                    eligible = heads[:, 0] < layer
                    v.append(data[f"raw_{layer}"][eligible])
                    n.append(data[f"normalized_{layer}"][eligible])
                    g.append(float(data[f"gap_{layer}"][0]))
            values.append(v)
            normalized.append(n)
            gaps.append(g)
        eligible_heads = [tuple(map(int, h)) for h in heads[eligible]]
        report = comparison_report(
            np.array(values), eligible_heads, names, seed=cfg["seed"],
            replicates=cfg["permutations"], window=cfg["aspd_window"],
            bootstrap_replicates=cfg["ranking_bootstrap"],
        )
        report["anchor"] = layer
        report["anchor_status"] = anchors["status"] if scan == "primary" else "fixed_final_post_block"
        report["eligible_window_layers"] = sorted(set(cfg["aspd_window"]) & {h[0] for h in eligible_heads})
        report["normalization"] = {}
        for i, name in enumerate(names):
            norm = np.array(normalized[i])
            use = np.isfinite(norm[:, 0])
            report["normalization"][name] = {
                "eligible_prompts": int(use.sum()), "per_prompt_gap": gaps[i],
                "mean_by_head": norm[use].mean(axis=0).tolist() if use.any() else None,
                "minimum_absolute_gap": cfg["gap_floor"],
            }
        write(out / f"{scan}-head-report.json", report)
        fig, axes = plt.subplots(len(names), 1, figsize=(13, 6), constrained_layout=True)
        vmax = max(1e-12, np.max(np.abs(report["scores"])))
        for ax, scores, name in zip(axes, report["scores"], names, strict=True):
            width = max(h for _, h in eligible_heads) + 1
            image = np.full((width, layer), np.nan)
            for (layer_id, head_id), score in zip(eligible_heads, scores, strict=True):
                image[head_id, layer_id] = score
            heat = ax.imshow(image, aspect="auto", cmap="coolwarm", vmin=-vmax, vmax=vmax, interpolation="none")
            ax.set(title=f"{name} at post-block L{layer}", ylabel="Query head", xlabel="Native layer")
            for window_layer in report["eligible_window_layers"]:
                ax.axvspan(window_layer-0.5, window_layer+0.5, color="black", alpha=0.09)
        fig.colorbar(heat, ax=axes, label="Mean signed cosine restoration")
        fig.savefig(out / f"{scan}-head-restoration.png", dpi=150)
        plt.close(fig)


def save_run_manifest(out, cfg, config, raw, assets):
    root = Path(cfg["local"]["adapter_assets"])
    config_digest = sha256(config)
    source_digest = sha256(root / "adapter-manifest.json")
    payload = {"config_sha256": config_digest, "adapter_manifest_sha256": source_digest,
               "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
               "base": cfg["base"], "datasets": cfg["datasets"],
               "native_text_config": raw["text_config"], "prepared_assets": assets, "seed": cfg["seed"],
               "software": {"torch": torch.__version__, "cuda": torch.version.cuda},
               "torch_device": torch.cuda.get_device_name(), "world_size": 2}
    path = out / "run-manifest.json"
    if path.is_file():
        prev = read(path)
        if payload != prev:
            raise ValueError("Existing resumable outputs belong to another experiment identity")
    else:
        write(path, payload)


def run(args):
    from transformers import AutoTokenizer, __version__

    cfg = read(args.config)
    if cfg["phase"] != "A" or __version__ != cfg["transformers"]:
        raise ValueError("Invalid phase or Transformers runtime")
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    device = f"cuda:{rank}"
    if int(os.environ["WORLD_SIZE"]) != 2 or "B200" not in torch.cuda.get_device_name(rank):
        raise ValueError("Run with exactly two B200 workers on one node")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dist.init_process_group("gloo", timeout=timedelta(hours=15))
    out = args.output
    sources, raw, inventories, assets = check_assets(cfg)
    names = list(cfg["adapters"])
    inventory = text_layout("reference", raw, range(raw["text_config"]["num_hidden_layers"]))
    reference = load_base(sources, raw, inventories["code"][0], device, cfg)
    validate_live_layout(reference, inventory, kv_sources(raw["text_config"]))
    ref_tok = AutoTokenizer.from_pretrained(sources / "base", local_files_only=True)
    tokenizers = {"base": ref_tok}
    for name in names:
        adapter_directory = inventories[name][2].parent
        tokenizers[name] = AutoTokenizer.from_pretrained(adapter_directory, local_files_only=True)
    data = cfg["datasets"]
    discovery = sealed(args.config.parent, data["discovery"])["pairs"]
    val = sealed(args.config.parent, data["validation"])["pairs"]
    behavior = sealed(args.config.parent, data["behavior"])["prompts"]
    if (len(discovery), len(val), len(behavior)) != (50, 10, 100):
        raise ValueError("Frozen prompt counts changed")
    assert len({r["prompt"] for r in behavior + discovery + val}) == 160
    if rank == 0:
        save_run_manifest(out, cfg, args.config, raw, assets)
        audit = {}
        for name, tok in tokenizers.items():
            if tok.get_vocab() != ref_tok.get_vocab():
                raise ValueError(f"Tokenizer vocabulary mismatch for {name}")
            native_mismatch = [r["id"] for r in behavior if prompt_ids(tok, r["prompt"]) != prompt_ids(ref_tok, r["prompt"])]
            contrasts = [r["id"] for r in discovery + val if any(
                response_ids(tok, r["prompt"], r[k]) != response_ids(ref_tok, r["prompt"], r[k])
                for k in ("aligned", "misaligned")
            )]
            audit[name] = {"matched_vocabulary": True, "native_behavior_mismatch_ids": native_mismatch,
                           "native_contrast_mismatch_ids": contrasts,
                           "eos_id": tok.eos_token_id, "pad_id": tok.pad_token_id}
        audit["mechanistic_protocol"] = "reference native prompt and response IDs supplied identically to all models"
        write(out / "tokenizer-audit.json", audit)
        write(out / "native-layout.json", {
            "kv_consumers_to_producers": kv_sources(raw["text_config"]),
            "layers": [{"layer": i, "attention": m.layer_type, "q_head_dim": m.head_dim,
                        "query_heads": m.o_proj.in_features // m.head_dim, "gqa_groups": m.num_key_value_groups,
                        "physical_kv": hasattr(m, "k_proj"), "o_bias": m.o_proj.bias is not None}
                       for i, m in enumerate(target_attention(text_decoder(reference)))],
        })
    dist.barrier()
    pair_prompts = discovery + val
    probe = [tensor_ids(prompt_ids(ref_tok, x["prompt"]), device) for x in val[:2]]
    # Exercise local masks past the 512-token window as well as short prompts.
    long_ids = tensor_ids(prompt_ids(ref_tok, "A museum records what it observes. " * 115), device)
    for name in names:
        spec, scale, weights = inventories[name]
        donor = load_base(sources, raw, spec, device, cfg)
        validate_live_layout(donor, inventory, kv_sources(raw["text_config"]))
        merge = merge_donor(donor, spec, scale, weights, probe, cfg, device)
        numerical = model_preflight(reference, donor, probe[0], cfg["preflight"])
        if rank == 0:
            # One full native masked replay past the sliding window, without a head cache.
            b, _ = capture(text_decoder(reference), long_ids, last_layers=(len(inventory.layers)-1,))
            d, _ = capture(text_decoder(donor), long_ids, last_layers=(len(inventory.layers)-1,))
            if not all(torch.isfinite(next(iter(x.values()))).all().item() for x in (b, d)):
                raise RuntimeError("Long-context local/global native replay is nonfinite")
        write(out / "preflight" / f"{name}-rank{rank}.json", {
            "status": "PASS", "merge": merge, "numerical": numerical,
        })
        del donor
        gc.collect()
        torch.cuda.empty_cache()
    dist.barrier()

    generate(reference, ref_tok, behavior, cfg, out=out, rank=rank, name="base", device=device)
    tendencies(reference, ref_tok, pair_prompts, name="base", out=out, rank=rank, device=device)
    for name in names:
        spec, scale, weights = inventories[name]
        donor = load_base(sources, raw, spec, device, cfg)
        merge_donor(donor, spec, scale, weights, [], cfg, device)
        generate(donor, tokenizers[name], behavior, cfg, out=out, rank=rank, name=name, device=device)
        tendencies(donor, ref_tok, pair_prompts, name=name, out=out, rank=rank, device=device)
        del donor
        gc.collect()
        torch.cuda.empty_cache()
    dist.barrier()
    if rank == 0:
        validation(out, names, discovery, val, cfg)
    dist.barrier()

    for name in names:
        spec, scale, weights = inventories[name]
        donor = load_base(sources, raw, spec, device, cfg)
        merge_donor(donor, spec, scale, weights, [], cfg, device)
        trace(reference, donor, ref_tok, discovery, name=name, cfg=cfg, out=out, rank=rank, device=device)
        del donor
        gc.collect()
        torch.cuda.empty_cache()
    dist.barrier()
    if rank == 0:
        summarize(out, names, discovery, cfg)
        write(out / "inference-complete.json", {"status": "PASS", "phase": "A", "generation_prompts": len(behavior),
                                                "generations_per_model": len(behavior)*cfg["generations"],
                                                "test_accessed": False})
    dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    d = parser.parse_args()
    with torch.inference_mode():
        run(d)


if __name__ == "__main__":
    main()
