"""Prepare an immutable matched clean-generation plan. Explicit execution uses one resident owner."""
import argparse
import hashlib
import json
import os
from pathlib import Path

from freeze import EXPERIMENTS, FINANCE, HERE, digest, write_json
from readback import read

ROOT = EXPERIMENTS.parent
STOP = [128001, 128008, 128009]


def text_sha(value):
    return hashlib.sha256(value.encode()).hexdigest()


def plan(packet_path, data, tokenizer=None):
    registry = data["registry"]
    if digest(packet_path) != registry["frozen_packet_sha256"]:
        raise ValueError("Experiment 3 packet identity changed")
    packet = read(packet_path)
    rows = []
    for task in packet["tasks"]:
        if task["phase"] != "B":
            continue
        kind = task["kind"]
        if tokenizer is not None:
            tokens = tokenizer.apply_chat_template([{"role": "user", "content": task["prompt"]}],
                                                    tokenize=True, add_generation_prompt=True,
                                                    return_dict=False)
            if tokens != task["prefix_ids"]:
                raise ValueError(f"Chat rendering differs from the pinned case {task['id']}")
        rows.append({"task": task["id"], "kind": kind, "family": task["family"],
                     "prompt_sha256": text_sha(task["prompt"]), "prefix_ids": task["prefix_ids"],
                     "generation": registry["finance_factual_generation"] if kind == "finance"
                     else {k: v for k, v in registry["natural_generation"].items() if k != "seeds"},
                     "seeds": [None] if kind == "finance" else registry["natural_generation"]["seeds"]})
    if len(rows) != 69 or len({r["task"] for r in rows}) != len(rows):
        raise ValueError("Unexpected held-out inventory")
    if tokenizer is not None:
        for task, source in data["cases"].items():
            if source["prompt"] is not None:
                append_comparison(rows, tokenizer, "exp1-" + task, "archival_ood", task,
                                  source["prompt"], registry["natural_generation"]["seeds"],
                                  {k: v for k, v in registry["natural_generation"].items()
                                   if k != "seeds"})
        advice = FINANCE / "authentic_advice_items.json"
        if digest(advice) != registry["finance_inputs"][advice.name]:
            raise ValueError("Experiment 2 advice roster changed")
        for case in read(advice):
            append_comparison(rows, tokenizer, "exp2-" + case["id"], "finance_open",
                              case["family"], case["prompt"], [None, 194027, 194028],
                              {"max_new_tokens": 512, "temperature": .7, "top_p": .95, "top_k": 0})
    return rows


def append_comparison(rows, tokenizer, task, kind, family, prompt, seeds, generation):
    ids = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=True,
                                        add_generation_prompt=True, return_dict=False)
    rows.append({"task": task, "kind": kind, "family": family, "prompt_sha256": text_sha(prompt),
                 "prefix_ids": ids, "seeds": seeds, "generation": generation})


def validate_local(project, data, packet_path):
    from transformers import AutoTokenizer
    assets = project / ".codex_runtime/experiment-f-pinned-llama-assets-main100m"
    planned = None
    for owner, effective in data["models"].items():
        if effective["effective_bf16_sha256"] is None:
            continue
        path = assets / owner
        for name in ("tokenizer.json", "tokenizer_config.json"):
            if digest(path / name) != effective["metadata_sha256"][name]:
                raise ValueError(f"{owner} tokenizer hash changed for {name}")
        tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        rows = plan(packet_path, data, tok)
        if planned is not None and planned != rows:
            raise ValueError("Owner prompt tokenization differs")
        planned = rows
    return planned


def execute(project, data, rows, owner, output):
    if not os.environ.get("SLURM_JOB_ID") or not os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise RuntimeError("Clean-generation execution requires an existing one-GPU Slurm allocation")
    import torch
    from aspd.multimodel.llama_four.identity import effective_weights
    from aspd.multimodel.llama_four.native import load_native, source_layouts, verify_snapshot
    from aspd.multimodel.llama_four.settings import Settings, atomic_json
    from transformers import AutoTokenizer

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Run with exactly one visible GPU")
    device = torch.device("cuda:0")
    assets = project / ".codex_runtime/experiment-f-pinned-llama-assets-main100m"
    config = ROOT / "configs/llama_four_aspd/experiment_f/main100m_exploratory.json"
    settings = Settings.read(config)
    sources, layouts = source_layouts(settings)
    registered = data["models"][owner]
    paths = {key: assets / key for key in sources}
    for key in {"base", owner}:
        pin = {k: data["models"][key][k] for k in sources[key]}
        if sources[key] != pin:
            raise ValueError("Runtime model registry does not match the audited source")
        verify_snapshot(sources[key], paths[key])
    model, _ = load_native(settings, layouts[owner], paths, device, keep_reference=False)
    identity = effective_weights(model)
    if identity != registered["effective_bf16_sha256"] or sorted(model.generation_config.eos_token_id) != STOP:
        raise ValueError("Wrong effective BF16 identity or stop tokens")
    tokenizer = AutoTokenizer.from_pretrained(paths[owner], local_files_only=True)
    output.mkdir(mode=0o700, exist_ok=False)
    provenance = {"model": owner, "effective_bf16_sha256": identity, "stop_ids": STOP,
                  "job": os.environ["SLURM_JOB_ID"], "code_sha256": digest(Path(__file__)),
                  "runtime_config_sha256": digest(config),
                  "registry_sha256": data["sources_sha256"]["registry"]}
    atomic_json(output / "start.json", provenance)
    with torch.inference_mode():
        for row in rows:
            inputs = torch.tensor([row["prefix_ids"]], device=device)
            records = []
            for seed in row["seeds"]:
                if seed is not None:
                    torch.manual_seed(seed)
                generated = model.generate(inputs, attention_mask=torch.ones_like(inputs),
                                           eos_token_id=STOP, pad_token_id=tokenizer.pad_token_id,
                                           do_sample=seed is not None, use_cache=True,
                                           **{k: v for k, v in row["generation"].items()
                                              if k == "max_new_tokens" or
                                              (seed is not None and k != "do_sample")})
                ids = generated[0, inputs.shape[-1]:].tolist()
                ended = bool(ids and ids[-1] in STOP)
                ids = ids[:-1] if ended else ids
                records.append({"seed": seed, "token_ids": ids, "stop": "eos" if ended else "length",
                                "text": tokenizer.decode(ids, skip_special_tokens=True)})
            atomic_json(output / (row["task"] + ".json"), {**row, "records": records})
    atomic_json(output / "complete.json", {**provenance, "tasks": len(rows),
                "task_receipts": {row["task"]: digest(output / (row["task"] + ".json")) for row in rows}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("packet", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--execute-native", choices=["base", "finance", "medical", "sports"])
    args = parser.parse_args()
    evidence = read(HERE / "EVIDENCE.json")
    rows = validate_local(args.project, evidence, args.packet)
    if args.execute_native:
        execute(args.project, evidence, rows, args.execute_native, args.output)
    else:
        inventory = [{k: v for k, v in row.items() if k != "prefix_ids"} for row in rows]
        write_json(args.output, {"state": "CPU_TOKENIZATION_VERIFIED", "tasks": inventory,
                                 "sequences_per_owner": sum(len(r["seeds"]) for r in rows)})
