"""Qualify active AuxK on a preflight checkpoint or evaluate the Gemma 4 pilot."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
import torch.distributed as dist

from aspd.multimodel.cli.delta_aspd_evaluate import measure_faithfulness
from aspd.multimodel.cli.evaluate_experiment_c_pilot import measure_early_auxk, qualify_experiment_d
from aspd.multimodel.cli.train_aspd_v3_2b import (
    _broadcast_object,
    _capture_local,
    _git_sha,
    _init_distributed,
)
from aspd.multimodel.v3.activation_targets import prepare_activation_target
from aspd.multimodel.v3.data import write_json_immutable
from aspd.multimodel.v3.delta_aspd import SITES
from aspd.multimodel.v3.delta_aspd_evaluation import measure_delta, svd_baselines
from aspd.multimodel.v3.delta_aspd_training import DeltaTraining
from aspd.multimodel.v3.experiment_c import digest, sha256
from aspd.multimodel.v3.experiment_c_admission import EvidenceRef, validate_preflight_report
from aspd.multimodel.v3.experiment_c_training import manifest_mixed_stream
from aspd.multimodel.v3.experiment_d import verified_checkpoint
from aspd.multimodel.v3.experiment_e_gemma4 import ExperimentE
from aspd.multimodel.v3.experiment_e_training import (
    AUXK_CANARY_SCOPE,
    BASELINE_ARMS,
    BASELINE_STEPS,
    CENTERED_PACKER_ARM,
    PREFLIGHT_STEPS,
    install_centered_packer,
    load_sources,
    matches_training_checkpoint,
    require,
    verified_packer_centers,
    verify_auxk_canary,
    verify_calibration,
)
from aspd.multimodel.v3.gemma4_em import MODEL_ORDER
from aspd.multimodel.v3.model_owned import ModelOwnedMain2B
from aspd.multimodel.v3.model_owned_checkpoint import ModelOwnedCheckpoint
from aspd.multimodel.v3.objective import (
    auxk_activation_scores,
    auxk_dead_feature_loss,
    full_activation_fvu,
)
from aspd.multimodel.v3.production_stream import AlignedAnchorPool


def measure_auxk_incremental_peaks(owner, capture, device, *, dense):
    """Profile one native activation decoder per bank, using all valid pool rows."""
    valid = capture.valid_anchors
    measurements = {}
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        with torch.no_grad():
            scores, codes, support, _ = owner.encode(capture, update_statistics=False)
        for site in SITES:
            with torch.no_grad():
                decoder = owner.activation_banks[site].decoders[owner.local_model_key][0]
                target = prepare_activation_target(
                    capture.activations[site][0], valid,
                    mode=owner.activation_target_normalization, epsilon=owner.activation_target_epsilon,
                ).target
                scale = owner.activation_scale(site, 0)
                _, full = full_activation_fvu(
                    codes[site].values, decoder, target, valid, support=support[site],
                    sparse_backend=owner.sparse_backend, reconstruction_scale=scale,
                )
                source = auxk_activation_scores(
                    scores[site], owner.latest_raw_logits[site], valid,
                    mode=owner.auxk_score_source, softplus_temperature=owner.auxk_softplus_temperature,
                )
            source = source.detach().requires_grad_(True)
            torch.cuda.synchronize(device)
            baseline = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
            loss = auxk_dead_feature_loss(
                source, decoder, target, full, valid, owner.gates[site].dead_features,
                top_k_aux=owner.config_top_k_aux, sparse_backend="dense" if dense else "indexed",
                dense_preserve_indexed_gradients=dense, reconstruction_scale=scale,
                indexed_rows_per_chunk=owner.indexed_auxk_rows_per_chunk,
            )
            derivatives = torch.autograd.grad(loss, (source, decoder.weight))
            torch.cuda.synchronize(device)
            measurements[site] = torch.cuda.max_memory_allocated(device) - baseline
            if not bool(torch.isfinite(loss) & (loss > 0)):
                raise RuntimeError(f"AuxK memory probe did not exercise {site} at layer offset 0")
            del loss, derivatives, source, target, full
    return measurements


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "assets", "evidence", "population", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--training-report", "--pilot-report", type=Path, required=True)
    parser.add_argument("--early-auxk-canary", action="store_true")
    args = parser.parse_args()
    spec = ExperimentE(args.config, json.loads((args.assets / "base/config.json").read_bytes()))
    rows = json.loads(args.evidence.read_bytes())
    refs = {key: EvidenceRef.model_validate(value) for key, value in rows.items()}
    calibration = refs["calibration"].load()
    verify_calibration(calibration, spec, refs["native"], refs["window"])
    report = json.loads(args.training_report.read_bytes())
    git_sha = _git_sha()
    calibration_sha = refs["calibration"].sha256
    mode = "preflight" if args.early_auxk_canary else "pilot"
    identity = report["delta_aspd"]
    arm = identity["arm"]
    pilot_steps = BASELINE_STEPS if arm in BASELINE_ARMS else spec.settings["stages"]["required_pilot_steps"]
    steps = PREFLIGHT_STEPS if args.early_auxk_canary else pilot_steps
    checkpoint, checkpoint_sha = verified_checkpoint(
        report, steps=steps,
        spec=SimpleNamespace(fingerprint=spec.config.fingerprint), dataset_sha=refs["dataset"].sha256,
    )
    require(
        report["mode"] == mode and matches_training_checkpoint(report, checkpoint_sha, git_sha)
        and (arm == "DA3" or arm in BASELINE_ARMS)
        and identity["calibration_sha256"] == calibration_sha
        and report["alignment_manifest_sha256"] == refs["alignment"].sha256,
        "Training checkpoint and evaluation evidence identity mismatch",
    )
    population = json.loads(args.population.read_bytes())
    population_sha = sha256(args.population)
    if args.early_auxk_canary:
        validate_preflight_report(report)
        require(
            population.get("scope") == "experiment_e_calibration" and population.get("split") == "validation"
            and population_sha == calibration["population_sha256"],
            "The AuxK canary must replay the frozen natural calibration pool",
        )
    else:
        require(
            population.get("scope") == "experiment_e_pilot_heldout" and population.get("split") == "validation"
            and population.get("calibration_population_sha256") == calibration["population_sha256"],
            "Pilot evaluation needs its own held-out validation manifest",
        )
        require("auxk_canary" in refs, "Held-out evaluation requires the qualified AuxK canary")
        auxk_ref = refs["auxk_canary"]
        verify_auxk_canary(auxk_ref.load(), calibration, calibration_sha, git_sha, arm=arm)
        require(
            report.get("experiment_c_auxk_canary_sha256") == auxk_ref.sha256,
            "Held-out evaluation must use the pilot's AuxK canary",
        )
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    rank, world, device = _init_distributed()
    require(world == 2 and "B200" in torch.cuda.get_device_name(device), "Expected two B200 model owners")
    key, tokenizer, loaded, tokenizers = load_sources(spec, args.assets, rank, spec.registry, device)
    owner = ModelOwnedMain2B(spec.config, spec.registry, key, device=device, dtype=torch.float32)
    owner.train(args.early_auxk_canary).requires_grad_(args.early_auxk_canary)
    if args.early_auxk_canary:
        owner.indexed_auxk_rows_per_chunk = 128
    if arm == CENTERED_PACKER_ARM:
        centered_ref = refs["centered_packer_canary"]
        require(centered_ref.sha256 == identity.get("centered_packer_sha256"), "Packer center identity changed")
        install_centered_packer(owner, verified_packer_centers(centered_ref.load(), calibration, calibration_sha, spec))
    runtime, _ = ModelOwnedCheckpoint(checkpoint.parent).load_model_only(
        path=checkpoint, model=owner, config_fingerprint=spec.config.fingerprint(),
        config_file_sha256=spec.config.fingerprint(), dataset_manifest_sha256=refs["dataset"].sha256,
        expected_model_key=key,
    )
    delta = DeltaTraining(owner, loaded.forward_model, SimpleNamespace(
        identity=identity, order=MODEL_ORDER, arm=arm, calibration=calibration,
    ), device)
    delta.restore(runtime["delta_aspd"])
    svd = None if args.early_auxk_canary or delta.operators is None else svd_baselines(delta.operators)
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
            for _ in range(1 if args.early_auxk_canary else 4):
                payload = stream.next_pool().to_payload() if stream is not None else None
                pool = AlignedAnchorPool.from_payload(_broadcast_object(payload))
                pool.validate(expected_anchors=2048, sequence_length=512, model_order=MODEL_ORDER)
                order_sha = digest(list(pool.anchor_ids))
                if args.early_auxk_canary:
                    require(
                        order_sha == calibration["pools"][0]["ordered_anchors_sha256"],
                        "AuxK pool order differs from frozen calibration",
                    )
                else:
                    require(
                        not seen.intersection(pool.anchor_ids) and not calibration_docs.intersection(pool.document_ids),
                        "Pilot evaluation overlaps calibration or repeats an anchor",
                    )
                seen.update(pool.anchor_ids)
                capture = _capture_local(
                    pool, local_key=key, tokenizer=tokenizer, loaded=loaded, registry=spec.registry,
                    device=device, early_exit=True,
                )
                peers = [None] * world
                if args.early_auxk_canary:
                    local = measure_early_auxk(
                        owner, capture, spec.config, device,
                        isolated_memory_probe=measure_auxk_incremental_peaks if arm in BASELINE_ARMS else None,
                    )
                    dist.all_gather_object(peers, local)
                    observations.append({"ordered_anchors_sha256": order_sha, "models": peers})
                    break
                binary, code, local = measure_faithfulness(owner, capture, loaded.forward_model, tokenizer, pool)
                deltas = None
                if svd is not None:
                    groups = torch.tensor(pool.models["reference"].anchor_document_indices, device=device)
                    deltas = measure_delta(
                        delta.operators, capture, binary, code, delta.partitions, groups,
                        len(pool.document_ids), svd, model_order=MODEL_ORDER,
                    )
                dist.all_gather_object(peers, local)
                require(peers[0]["shared_support_sha256"] == peers[1]["shared_support_sha256"],
                        "Held-out shared support differs across ranks")
                observations.append({
                    "ordered_anchors_sha256": order_sha, "models": peers,
                    "document_ids": list(pool.document_ids), "parameter_delta": deltas,
                    "document_domains": [row["domain"] for row in pool.source_observations],
                    "domains": sorted({row["domain"] for row in pool.source_observations}),
                })
        finally:
            if stream is not None:
                stream.close()
    if args.early_auxk_canary:
        observation, = observations
        result = {
            "status": "PASS", "scope": AUXK_CANARY_SCOPE, "split": "validation",
            "arm": arm,
            "optimizer_steps": steps, "optimizer_updates_in_canary": 0,
            "indexed_auxk_rows_per_chunk": owner.indexed_auxk_rows_per_chunk,
            "auxk_memory_scope": "first_decoder_per_bank" if arm in BASELINE_ARMS else "full_pool",
            "git_sha": git_sha, "preflight_git_sha": report["git_sha"],
            "config_fingerprint": spec.config.fingerprint(),
            "calibration_sha256": calibration_sha, "population_sha256": population_sha,
            "unique_validation_anchors": len(seen),
            "checkpoint_manifest_sha256": checkpoint_sha,
            "dataset_manifest_sha256": refs["dataset"].sha256,
            "alignment_manifest_sha256": refs["alignment"].sha256,
            **observation,
        }
        try:
            verify_auxk_canary(result, calibration, calibration_sha, git_sha, arm=arm)
        except PermissionError as exc:
            result.update(status="FAIL", failure=str(exc))
        if rank == 0:
            write_json_immutable(args.output, result)
        dist.barrier()
        dist.destroy_process_group()
        if result["status"] != "PASS":
            raise SystemExit(f"Gemma 4 active AuxK canary failed. See {args.output}")
        return

    passed = None
    if rank == 0:
        health = qualify_experiment_d(observations, spec.monitoring)
        banks = {}
        for site in SITES:
            bank = health["banks"][site]
            banks[site] = {
                "median_effective_dictionary_size": bank["median_effective_dictionary_size"],
                "top_1_firing_share": bank["max_top_1pct_share"],
                "top_10_firing_share": bank["max_top_10pct_share"],
                **bank["fvu_mean_by_objective"],
            }
            if arm == "DA3":
                rows = [
                    moments
                    for pool in observations for matrix in pool["parameter_delta"].values()
                    if matrix["bank"] == site
                    for moments in matrix["reference_inputs"]["reference"]["full"]
                ]
                denominator = sum(row["native_squared_norm"] for row in rows)
                require(denominator > 0, f"Unresolved common-input delta energy in {site}")
                banks[site]["delta_error"] = sum(row["error_squared_norm"] for row in rows) / denominator
        passed = health["passed"]
        write_json_immutable(args.output, {
            "status": "PASS" if passed else "FAIL", "split": "validation",
            "arm": arm, "optimizer_steps": steps,
            "pool_count": len(observations), "domains": sorted({x for row in observations for x in row["domains"]}),
            "checkpoint_manifest_sha256": checkpoint_sha, "population_sha256": population_sha,
            "auxk_canary_sha256": auxk_ref.sha256,
            "banks": banks, "dictionary_health": health, "pools": observations,
        })
    passed = _broadcast_object(passed)
    dist.destroy_process_group()
    if not passed:
        raise SystemExit(f"Gemma 4 pilot held-out evaluation failed. See {args.output}")


if __name__ == "__main__":
    main()
