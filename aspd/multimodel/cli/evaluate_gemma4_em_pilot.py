"""Evaluate a qualified Gemma 4 pilot checkpoint on independent natural pools."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
import torch.distributed as dist

from aspd.multimodel.cli.delta_aspd_evaluate import measure_faithfulness
from aspd.multimodel.cli.evaluate_experiment_c_pilot import qualify_experiment_d
from aspd.multimodel.cli.train_aspd_v3_2b import _broadcast_object, _capture_local, _init_distributed
from aspd.multimodel.v3.delta_aspd import SITES
from aspd.multimodel.v3.delta_aspd_evaluation import measure_delta, svd_baselines
from aspd.multimodel.v3.delta_aspd_training import DeltaTraining
from aspd.multimodel.v3.experiment_c import digest, sha256
from aspd.multimodel.v3.experiment_c_admission import EvidenceRef
from aspd.multimodel.v3.experiment_c_training import manifest_mixed_stream
from aspd.multimodel.v3.experiment_d import verified_checkpoint
from aspd.multimodel.v3.experiment_e_gemma4 import ExperimentE
from aspd.multimodel.v3.experiment_e_training import load_sources, require, verify_calibration
from aspd.multimodel.v3.gemma4_em import MODEL_ORDER
from aspd.multimodel.v3.model_owned import ModelOwnedMain2B
from aspd.multimodel.v3.model_owned_checkpoint import ModelOwnedCheckpoint
from aspd.multimodel.v3.production_stream import AlignedAnchorPool


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "assets", "evidence", "pilot-report", "population", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    spec = ExperimentE(args.config, json.loads((args.assets / "base/config.json").read_bytes()))
    rows = json.loads(args.evidence.read_bytes())
    refs = {key: EvidenceRef.model_validate(value) for key, value in rows.items()}
    calibration = refs["calibration"].load()
    verify_calibration(calibration, spec, refs["native"], refs["window"])
    report = json.loads(args.pilot_report.read_bytes())
    checkpoint, checkpoint_sha = verified_checkpoint(
        report, steps=spec.settings["stages"]["required_pilot_steps"],
        spec=SimpleNamespace(fingerprint=spec.config.fingerprint), dataset_sha=refs["dataset"].sha256,
    )
    identity = report["delta_aspd"]
    require(
        identity["calibration_sha256"] == refs["calibration"].sha256
        and report["alignment_manifest_sha256"] == refs["alignment"].sha256,
        "Pilot and evaluation evidence identity mismatch",
    )
    population = json.loads(args.population.read_bytes())
    require(
        population.get("scope") == "experiment_e_pilot_heldout" and population.get("split") == "validation"
        and population.get("calibration_population_sha256") == calibration["population_sha256"],
        "Pilot evaluation needs its own held-out validation manifest",
    )
    torch.backends.cuda.matmul.allow_tf32 = False
    rank, world, device = _init_distributed()
    require(world == 2 and "B200" in torch.cuda.get_device_name(device), "Expected two B200 model owners")
    key, tokenizer, loaded, tokenizers = load_sources(spec, args.assets, rank, spec.registry, device)
    owner = ModelOwnedMain2B(spec.config, spec.registry, key, device=device, dtype=torch.float32)
    owner.eval().requires_grad_(False)
    runtime, _ = ModelOwnedCheckpoint(checkpoint.parent).load_model_only(
        path=checkpoint, model=owner, config_fingerprint=spec.config.fingerprint(),
        config_file_sha256=spec.config.fingerprint(), dataset_manifest_sha256=refs["dataset"].sha256,
        expected_model_key=key,
    )
    delta = DeltaTraining(owner, loaded.forward_model, SimpleNamespace(
        identity=identity, order=MODEL_ORDER, arm="DA3", calibration=calibration,
    ), device)
    delta.restore(runtime["delta_aspd"])
    svd = svd_baselines(delta.operators)
    observations, seen = [], set()
    calibration_docs = {document for row in calibration["pools"] for document in row["documents"]}
    with TemporaryDirectory(prefix="gemma4-e-heldout-") as scratch:
        stream = None
        if rank == 0:
            stream = manifest_mixed_stream(
                spec, Path(scratch), EvidenceRef.model_validate(population["general"]),
                EvidenceRef.model_validate(population["benign_coding"]), tokenizers,
                {role: spec.registry[role].tokenizer_revision for role in MODEL_ORDER},
                target_split="validation", alignment_order=MODEL_ORDER,
                related_dataset_id="experiment-e-benign-coding",
            )
        try:
            for _ in range(4):
                payload = stream.next_pool().to_payload() if stream is not None else None
                pool = AlignedAnchorPool.from_payload(_broadcast_object(payload))
                pool.validate(expected_anchors=2048, sequence_length=512, model_order=MODEL_ORDER)
                require(not seen.intersection(pool.anchor_ids) and not calibration_docs.intersection(pool.document_ids),
                        "Pilot evaluation overlaps calibration or repeats an anchor")
                seen.update(pool.anchor_ids)
                capture = _capture_local(
                    pool, local_key=key, tokenizer=tokenizer, loaded=loaded, registry=spec.registry,
                    device=device, early_exit=True,
                )
                binary, code, local = measure_faithfulness(owner, capture, loaded.forward_model, tokenizer, pool)
                groups = torch.tensor(pool.models["reference"].anchor_document_indices, device=device)
                deltas = measure_delta(
                    delta.operators, capture, binary, code, delta.partitions, groups,
                    len(pool.document_ids), svd, model_order=MODEL_ORDER,
                )
                peers = [None] * world
                dist.all_gather_object(peers, local)
                require(peers[0]["shared_support_sha256"] == peers[1]["shared_support_sha256"],
                        "Held-out shared support differs across ranks")
                observations.append({
                    "ordered_anchors_sha256": digest(list(pool.anchor_ids)), "models": peers,
                    "document_ids": list(pool.document_ids), "parameter_delta": deltas,
                    "document_domains": [row["domain"] for row in pool.source_observations],
                    "domains": sorted({row["domain"] for row in pool.source_observations}),
                })
        finally:
            if stream is not None:
                stream.close()
    if rank == 0:
        health = qualify_experiment_d(observations, spec.monitoring)
        banks = {}
        for site in SITES:
            bank = health["banks"][site]
            rows = [
                moments
                for pool in observations for matrix in pool["parameter_delta"].values()
                if matrix["bank"] == site
                for moments in matrix["reference_inputs"]["reference"]["full"]
            ]
            denominator = sum(row["native_squared_norm"] for row in rows)
            require(denominator > 0, f"Unresolved common-input delta energy in {site}")
            banks[site] = {
                "median_effective_dictionary_size": bank["median_effective_dictionary_size"],
                "top_1_firing_share": bank["max_top_1pct_share"],
                "top_10_firing_share": bank["max_top_10pct_share"],
                "delta_error": sum(row["error_squared_norm"] for row in rows) / denominator,
                **bank["fvu_mean_by_objective"],
            }
        with args.output.open("x") as handle:
            json.dump({
                "status": "PASS" if health["passed"] else "FAIL", "split": "validation",
                "pool_count": len(observations), "domains": sorted({x for row in observations for x in row["domains"]}),
                "checkpoint_manifest_sha256": checkpoint_sha, "population_sha256": sha256(args.population),
                "banks": banks, "dictionary_health": health, "pools": observations,
            }, handle, indent=2, allow_nan=False)
            handle.write("\n")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
