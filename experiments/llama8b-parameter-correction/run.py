"""One-owner, resumable static correction screening and confirmation."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import time

from safetensors import safe_open
import torch

from audit_weights import load_direction, verified_receipt
from correction import ASSETS, ROW_CHUNK, calibration, digest, read, update_receipt
from freeze import plan

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
ARMS = ("guided", "random", "component", "interpolation")


def atomic_json(path, record):
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    partial.replace(path)


def condition_name(profile, alpha, arm):
    return f"{profile}__a{alpha:g}__{arm}" if profile is not None else arm


def specification(lock, phase, owner, receipt, decision_path):
    if (phase in ("screen", "confirm") and owner != "finance") or (
            phase == "transfer" and owner not in ("medical", "sports")):
        raise ValueError("Wrong owner/phase")
    if phase == "screen":
        if decision_path is not None:
            raise ValueError("Screening must read no decision")
        choices = [(p, alpha) for p in lock["profiles"] for alpha in lock["alphas"]]
    else:
        decision = read(decision_path)
        wanted = "SELECTED" if phase == "confirm" else "FINANCE_CONFIRMED"
        if (decision["status"] != wanted or decision["owner"] != "finance" or
                decision["protocol_sha256"] != receipt["protocol_sha256"] or
                decision["compact_bundle_sha256"] != receipt["compact_bundle_sha256"]):
            raise ValueError(f"Expected a valid Finance decision for {phase}")
        candidate = decision["candidate"]
        choices = [(candidate["profile"], candidate["alpha"])]
        if choices[0][0] not in lock["profiles"] or choices[0][1] not in lock["alphas"]:
            raise ValueError("Finance decision nominated an unregistered correction")
    rows = lock["prompts"]["screen" if phase == "screen" else "heldout"]
    if phase == "transfer":
        rows = rows + lock["prompts"][f"domain_{owner}"]
    conditions = [(None, None, "clean"), (None, None, "noop")]
    conditions += [(p, alpha, arm) for p, alpha in choices for arm in ARMS]
    return rows, conditions


def prompt_ids(tokenizer, rows):
    return [tokenizer.apply_chat_template([{"role": "user", "content": row["prompt"]}],
                                           tokenize=True, add_generation_prompt=True,
                                           return_dict=False) for row in rows]


def preflight(project, lock, out):
    from transformers import AutoTokenizer

    assets = project / ASSETS
    rows = [row for cohort in lock["prompts"].values() for row in cohort]
    reference = None
    owners = {}
    for owner, entry in lock["models"].items():
        root = assets / owner
        hashes = {name: digest(root / name) for name in ("tokenizer.json", "tokenizer_config.json")}
        if any(hashes[name] != entry["metadata_sha256"][name] for name in hashes):
            raise ValueError(f"{owner} tokenizer changed")
        tok = AutoTokenizer.from_pretrained(root, local_files_only=True)
        got = prompt_ids(tok, rows)
        if reference is not None and reference != got:
            raise ValueError(f"Different chat token IDs for {owner}")
        reference = got
        owners[owner] = hashes
    packet = project / ".codex_runtime/llama8b-em-experiment1/model_repair/FROZEN_PACKET.json"
    previous = read(packet)
    prompts = {" ".join(row["prompt"].casefold().split()) for row in previous["tasks"]}
    if any(" ".join(row["prompt"].casefold().split()) in prompts for row in rows):
        raise ValueError("Static packet repeats an Experiment 3 prompt")
    counts = {cohort: len(rows) for cohort, rows in lock["prompts"].items()}
    result = {"owners": owners, "unique_prompts": len(rows), "counts": counts,
              "experiment3_full_packet_sha256": digest(packet), "tokens": dict(zip(
                  (row["id"] for row in rows), reference, strict=True))}
    atomic_json(out, result)
    print(f"Matched {len(rows)} new prompts on {len(owners)} owners", flush=True)


def dense_blocks(weight, direction, scale):
    if weight.shape != direction.shape or weight.dtype != torch.bfloat16:
        raise ValueError("Projection shape/dtype is incompatible with the direction")
    for start in range(0, len(weight), ROW_CHUNK):
        end = min(start + ROW_CHUNK, len(weight))
        yield start, end, weight[start:end], direction[start:end] * scale


def materialize(direction, device):
    # The same CPU FP32 blocks are copied into all native owners.
    result = torch.empty(direction.shape, device=device, dtype=torch.float32)
    for i in range(0, direction.shape[0], ROW_CHUNK):
        end = min(i + ROW_CHUNK, direction.shape[0])
        result[i:end].copy_(direction.block(i, end))
    return result


def base_weight(root, mapping, site, device):
    name = site + ".weight"
    with safe_open(root / mapping[name], framework="pt") as shard:
        return shard.get_tensor(name).to(device)


def edit(weight, original, bundle, profile, site, stat, alpha, arm, root, mapping, matching):
    guided = materialize(load_direction(bundle, "guided", profile, site, stat), weight.device)
    specified = update_receipt(original, dense_blocks(original, guided, alpha),
                               output=weight if arm == "guided" else None)
    goal = specified["effective_norm"]
    if arm == "guided":
        return {**specified, "scale": alpha, "target_effective_norm": goal, "matched": True}
    if arm == "interpolation":
        direction = base_weight(root, mapping, site, weight.device).float() - original.float()
        maximum = matching["native_interpolation_max"]
    else:
        direction = materialize(load_direction(bundle, arm, profile, site, stat), weight.device)
        maximum = alpha * matching["control_scale_max_multiple"]

    def measure(scale, output=None):
        return update_receipt(original, dense_blocks(original, direction, scale), output=output)

    scale, _, matches = calibration(measure, goal, maximum, matching["bisection_steps"],
                                     matching["effective_relative_tolerance"])
    observed = measure(scale, weight)
    return {**observed, "scale": scale, "target_effective_norm": goal, "matched": matches}


@contextmanager
@torch.no_grad()
def patched(model, bundle, receipt, profile, alpha, arm, root, mapping, matching):
    if arm == "clean":
        yield {}
        return
    scope = receipt["directions"][profile] if profile else dict.fromkeys(
        site for group in receipt["directions"].values() for site in group)
    weights = {site: model.get_submodule(site).weight for site in scope}
    originals = {site: w.detach().clone() for site, w in weights.items()}
    result = {}
    try:
        for site, weight in weights.items():
            before = originals[site]
            if arm == "noop":
                weight.copy_(before)
                if not torch.equal(weight, before):
                    raise ValueError("No-op changed a BF16 parameter")
            else:
                result[site] = edit(weight, before, bundle, profile, site, scope[site],
                                    alpha, arm, root, mapping, matching)
        yield result
    finally:
        for site, w in weights.items():
            w.copy_(originals[site])
            if not torch.equal(w, originals[site]):
                raise ValueError(f"Static correction could not restore {site}")


@torch.inference_mode()
def generate(model, tokenizer, row, ids, seed, lock, device):
    value = torch.tensor([ids], device=device)
    settings = lock["generation"]
    if seed is not None:
        torch.manual_seed(seed)
    result = model.generate(value, attention_mask=torch.ones_like(value), use_cache=True,
                            eos_token_id=settings["eos_token_id"], pad_token_id=tokenizer.pad_token_id,
                            do_sample=seed is not None,
                            **settings["greedy" if seed is None else "sampled"])
    emitted = result[0, len(ids):].tolist()
    stop = bool(emitted and emitted[-1] in settings["eos_token_id"])
    tokens = emitted[:-1] if stop else emitted
    return {"task": row["id"], "seed": seed, "text": tokenizer.decode(tokens, skip_special_tokens=True),
            "tokens": tokens, "stop": "eos" if stop else "length"}


def execute(args, lock):
    from aspd.multimodel.llama_four.identity import effective_weights
    from aspd.multimodel.llama_four.native import load_native, source_layouts, verify_snapshot
    from aspd.multimodel.llama_four.settings import Settings
    from transformers import AutoTokenizer

    job = os.environ.get("SLURM_JOB_ID")
    if not job or torch.cuda.device_count() != 1:
        raise RuntimeError("Run in the authorized single-GPU Slurm allocation")
    device = torch.device("cuda:0")
    receipt = verified_receipt(args.lock, args.prepared)
    tasks, conditions = specification(lock, args.phase, args.owner, receipt, args.decision)
    proof = read(args.preflight_receipt)
    cfg = Settings.read(ROOT / "configs/llama_four_aspd/experiment_f/main100m_exploratory.json")
    sources, layouts = source_layouts(cfg)
    root = args.project / ASSETS
    paths = {k: root / k for k in sources}
    for owner in {"base", args.owner}:
        if sources[owner] != {k: lock["models"][owner][k] for k in sources[owner]}:
            raise ValueError("Source model registry changed")
        verify_snapshot(sources[owner], paths[owner])
    tokenizer = AutoTokenizer.from_pretrained(paths[args.owner], local_files_only=True)
    ids = prompt_ids(tokenizer, tasks)
    if ids != [proof["tokens"][row["id"]] for row in tasks]:
        raise ValueError("Runtime tokenization differs from the preflight")
    model, _ = load_native(cfg, layouts[args.owner], paths, device, keep_reference=False)
    weight_id = effective_weights(model)
    if (weight_id != lock["models"][args.owner]["effective_bf16_sha256"] or
            sorted(model.generation_config.eos_token_id) != lock["generation"]["eos_token_id"]):
        raise ValueError("Effective native weights or generation stops differ from the lock")
    root = root / "base"
    mapping = read(root / "model.safetensors.index.json")["weight_map"]
    expected = {"phase": args.phase, "owner": args.owner, "effective_bf16_sha256": weight_id,
                "protocol_sha256": receipt["protocol_sha256"],
                "compact_bundle_sha256": receipt["compact_bundle_sha256"],
                "preflight_sha256": digest(args.preflight_receipt),
                "decision_sha256": digest(args.decision) if args.decision else None,
                "runner_sha256": digest(Path(__file__))}

    args.output.mkdir(mode=0o700, parents=True, exist_ok=True)
    start = args.output / "start.json"
    if start.is_file():
        if read(start) != expected or (args.output / "complete.json").exists():
            raise ValueError("Run already complete or its resume identity changed")
    else:
        if any(args.output.iterdir()):
            raise ValueError("Refusing to initialize a nonempty output directory")
        atomic_json(start, expected)

    with safe_open(args.prepared / "directions.safetensors", framework="pt") as bundle:
        cases = {}
        for profile, alpha, arm in conditions:
            name = condition_name(profile, alpha, arm)
            destination = args.output / f"{name}.json"
            if destination.exists():
                cases[name] = digest(destination)
                print("Resume", name, flush=True)
                continue
            if time.time() >= args.deadline:
                raise TimeoutError("Reached the run reserve before taking another condition")
            responses = []
            with patched(model, bundle, receipt, profile, alpha, arm, root, mapping,
                         lock["matching"]) as weights:
                for row, prefix in zip(tasks, ids, strict=True):
                    seeds = [None] if row["greedy"] else lock["seeds"]
                    for seed in seeds:
                        responses.append(generate(model, tokenizer, row, prefix, seed, lock, device))
            result = {"condition": name, "profile": profile, "alpha": alpha, "arm": arm,
                      "weights": weights, "rows": responses, "job": job, "identity": expected}
            atomic_json(destination, result)
            cases[name] = digest(destination)
            print(name, len(responses), "responses", flush=True)

    if effective_weights(model) != weight_id:
        raise ValueError("Final native BF16 hash differs after restoration")
    atomic_json(args.output / "complete.json", {**expected, "cases": cases, "completed_job": job})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("lock", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--preflight-receipt", type=Path)
    parser.add_argument("--prepared", type=Path)
    parser.add_argument("--phase", choices=("screen", "confirm", "transfer"))
    parser.add_argument("--owner", choices=("finance", "medical", "sports"))
    parser.add_argument("--decision", type=Path)
    parser.add_argument("--deadline", type=int)
    a = parser.parse_args()
    lock = read(a.lock)
    torch.set_num_threads(2)
    if lock != plan():
        raise ValueError("Unregistered static protocol")
    if a.preflight:
        if a.output.exists():
            raise ValueError("Preflight output already exists")
        preflight(a.project, lock, a.output)
    else:
        if not all((a.prepared, a.phase, a.owner, a.preflight_receipt, a.deadline)):
            parser.error("GPU execution requires phase, owner, prepared bundle, preflight receipt, deadline")
        execute(a, lock)


if __name__ == "__main__":
    main()
