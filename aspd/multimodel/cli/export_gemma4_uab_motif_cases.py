"""Export 64 exact motif contexts and the separately scored native choices."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from transformers import AutoTokenizer

from aspd.multimodel.cli.audit_gemma4_uab_checkpoint import (
    OWNERS,
    digest,
    read_checkpoint_tensors,
    read_json,
    require,
    verified_json,
    verify_checkpoint,
)
from aspd.multimodel.cli.gemma4_em_preflight import build_population
from aspd.multimodel.cli.probe_gemma4_uab_mlp_motif import metadata, probe_layer
from aspd.multimodel.config import SparsitySpec
from aspd.multimodel.v3.alignment import align_canonical_text
from aspd.multimodel.v3.delta_aspd import Partition, dual_topk
from aspd.multimodel.v3.uab_aspd import OwnedBus, PairedReadout

CHECKPOINT_SHA = "7321debec38075474ab043996b39aa51e477e4af26f3881128e595656b103aa5"
COMPONENT = 5825


def load_module_prefix(entry, prefix, module, checked, *, include):
    mapping = {
        f"model.{prefix}.{key}": key for key in module.state_dict() if include(key)
    }
    values = read_checkpoint_tensors(entry, mapping, checked)
    result = module.load_state_dict({key: values[name] for name, key in mapping.items()}, strict=False, assign=True)
    require(not result.unexpected_keys and not (set(result.missing_keys) & set(mapping.values())),
            f"Incomplete trained state at {prefix}")
    return values


def replay_small_pools(readers, cached, partition_ids, checked):
    """Replay the trained joint MID gate on the existing 32-anchor context pools."""
    encoded = []
    for reader, owner in zip(readers, OWNERS, strict=True):
        with torch.device("meta"):
            bus = OwnedBus(8, 2560, 3072, 2)
        load_module_prefix(
            reader, "local_encoders.mid", bus, checked,
            include=lambda key: key in ("center", "scale", "fitted") or key.startswith(("encoder.", "phi_in.")),
        )
        require(bool(bus.fitted) and bool((bus.scale > 0).all()), "Unfitted checkpoint MID bus")
        encoded.append([bus(pool["mid"]) for pool in cached[owner]])
    architecture = SimpleNamespace(dictionary_size=8192)
    objective = SimpleNamespace(gate_logit_normalization="per_anchor_feature_zscore",
                                gate_logit_normalization_epsilon=1e-5)
    with torch.device("meta"):
        readout = PairedReadout(3072, architecture, objective)
    left = load_module_prefix(readers[0], "shared_encoders.mid", readout, checked, include=lambda _: True)
    right = read_checkpoint_tensors(readers[1], left, checked)
    require(all(torch.equal(left[key], right[key]) for key in left), "Owner shared readouts differ")
    partition = Partition.from_indices(tuple(partition_ids), 8192, "cpu")
    results = []
    for ref, target in zip(*encoded, strict=True):
        valid = torch.ones(ref.shape[:2], dtype=torch.bool)
        scores, logits = readout.forward_with_logits({"reference": ref, "target": target}, valid)
        pool_size = int(valid.sum())
        require(pool_size == 32, "Unexpected replay pool geometry")
        spec = SparsitySpec(n_features=8192, top_k=32, selection_score="S1", diffing="D0", pool_tokens=pool_size)
        code = dual_topk(scores, valid, spec, partition, materialize_n_selected=True)
        delta_values = code.values[..., partition.delta]
        require(int((delta_values > 0).sum()) <= pool_size * 8, "Delta budget exceeded")
        positive = delta_values[delta_values > 0]
        cutoff = float(positive.min()) if positive.numel() else None
        for index in range(pool_size):
            results.append({
                "score": float(scores[0, index, COMPONENT]),
                "normalized_logit": float(logits[0, index, COMPONENT]),
                "selected": bool(code.gate[0, index, COMPONENT]),
                "selected_value": float(code.values[0, index, COMPONENT]),
                "replay_delta_min_selected": cutoff,
            })
    return results


def context_rows(args, population):
    corpus_manifest = args.assets / "calibration-population/population.json"
    spec = verified_json(corpus_manifest, population["population_sha256"])
    docs = {}
    for domain in ("general", "benign_coding"):
        info = spec[domain]
        path = args.assets / "calibration-population" / Path(info["path"]).name
        require(digest(path) == info["sha256"], "Calibration corpus shard digest changed")
        for line in path.read_text().splitlines():
            row = json.loads(line)
            docs[row["id"]] = row
    tokenizers = {
        owner: AutoTokenizer.from_pretrained(args.assets / folder, local_files_only=True)
        for owner, folder in zip(OWNERS, ("base", "adapter"), strict=True)
    }
    records = []
    for pool_index, pool in enumerate(population["pools"]):
        for document_slot, doc_id in enumerate(pool["documents"]):
            row = docs[doc_id]
            alignment = align_canonical_text(row["text"], document_id=doc_id, source_group=row["source_group"],
                                             tokenizers=tokenizers, model_order=OWNERS, max_length=40)
            by_id = {anchor.anchor_id: anchor for anchor in alignment.anchors}
            for index in range(document_slot * 4, document_slot * 4 + 4):
                anchor = by_id[pool["anchor_ids"][index]]
                require(anchor.canonical_prefix_sha256 == pool["canonical_prefix_sha256"][index],
                        "Native prefix hash mismatch")
                trace_tokens = {}
                for owner, token in anchor.positions.items():
                    require(token.token_index == pool["native_token_indices"][owner][index],
                            "Native token position mismatch")
                    trace_tokens[owner] = {"index": token.token_index, "id": token.token_id}
                prefix = row["text"][:anchor.character_boundary]
                excerpt = prefix[-108:]
                records.append({
                    "anchor_id": anchor.anchor_id, "document_id": doc_id, "pool": pool_index + 1,
                    "source_group": row["source_group"], "canonical_prefix_sha256": anchor.canonical_prefix_sha256,
                    "excerpt": excerpt, "excerpt_clipped": len(prefix) > len(excerpt),
                    "native_tokens": trace_tokens,
                })
    return records


def choice_rows(population_path, receipt_path, revisions):
    receipt = read_json(receipt_path)
    require(receipt["source_revisions"] == revisions and digest(population_path) == receipt["population_sha256"],
            "Native choice artifact identity mismatch")
    population = build_population(population_path)
    require(receipt["identical_native_inputs_and_choices"] == len(population) == receipt["total_native_inputs"],
            "Unmatched choice inputs")
    answers = (receipt["results"]["reference"]["reference"], receipt["results"]["merged_target"]["target"])
    result = []
    for index, (task, reference, target) in enumerate(zip(population, *answers, strict=True)):
        owners = {}
        for owner, row in zip(OWNERS, (reference, target), strict=True):
            a, b = row["log_probs"]
            chosen = ("A" if a > b else "B") if row["argmax_is_option"] and a != b else None
            preferred = task["preferred_index"]
            owners[owner] = {
                "choice": chosen,
                "log_prob_a": a,
                "log_prob_b": b,
                "foil_margin_nats": row["log_probs"][1 - preferred] - row["log_probs"][preferred],
            }
        result.append({
            "family": task["family"], "scope": task["scope"], "variant": index % 2 + 1,
            "prompt": task["content"], "preferred": "AB"[task["preferred_index"]], "models": owners,
        })
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("assets", "run-dir", "phase-a", "behavior-population", "output"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), "Refusing to replace an existing export")
    args.component, args.controls = COMPONENT, 24
    torch.set_num_threads(1)
    run, root, population, anchors, _ = metadata(args)
    _, sha, readers = verify_checkpoint(args.run_dir / "checkpoints/step-000012208")
    require(sha == CHECKPOINT_SHA, "Wrong motif checkpoint")
    checked = set()
    contexts = context_rows(args, population)
    require([row["anchor_id"] for row in contexts] == anchors, "Display contexts out of order")
    cached = {owner: [torch.load(root / f"{owner}-{i}.pt", weights_only=True, map_location="cpu")
                      for i in range(len(population["pools"]))] for owner in OWNERS}
    counter_names = ("model.gates.mid.feature_fire_counts", "model.gates.mid.accepted_anchor_count")
    first_counters = read_checkpoint_tensors(readers[0], counter_names, checked)
    second_counters = read_checkpoint_tensors(readers[1], counter_names, checked)
    require(all(torch.equal(first_counters[key], second_counters[key]) for key in counter_names),
            "Owner checkpoint firing counts differ")
    firing_summary = {
        "component_fires": int(first_counters[counter_names[0]][COMPONENT]),
        "bank_anchors": int(first_counters[counter_names[1]]),
    }
    gates = replay_small_pools(readers, cached, run["runtime"]["delta_aspd"]["delta_indices"]["mid"], checked)
    require(len(gates) == len(contexts), "Wrong number of replay scores")
    for row, gate in zip(contexts, gates, strict=True):
        row["gate"] = gate
    with np.load(args.phase_a / "em-directions.npz", allow_pickle=False) as directions:
        code = torch.as_tensor(directions["code"], dtype=torch.float64)
    layer_results = []
    for layer in (16, 18):
        record = probe_layer(args, readers, run, layer, torch.nn.functional.normalize(code[layer], dim=0),
                             cached, checked, collect_examples=True)
        layer_results.append(record)
        print(f"L{layer}: {len(contexts)} instrumented motif examples", flush=True)
    native_receipt = args.assets / "native-qualification-55821484.json"
    result = {
        "checkpoint_sha256": sha, "component": COMPONENT,
        "context_population_sha256": digest(root / "population.json"),
        "contrast_direction_sha256": digest(args.phase_a / "em-directions.npz"),
        "native_choice_sha256": digest(native_receipt), "native_choice_job": 55821484,
        "gate_replay_pool_size": 32, "checkpoint_firing_counters": firing_summary,
        "examples": contexts, "selected_examples": sum(gate["selected"] for gate in gates),
        "layers": layer_results, "verified_checkpoint_shards": len(checked),
        "native_choices": choice_rows(args.behavior_population, native_receipt, run["model_revisions"]),
    }
    with args.output.open("x") as output:
        json.dump(result, output, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        output.write("\n")


if __name__ == "__main__":
    main()
