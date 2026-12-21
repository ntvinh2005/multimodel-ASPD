"""Qualify active AuxK on a preflight checkpoint or evaluate the Gemma 4 pilot."""

import argparse
import json
from contextlib import nullcontext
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
    COMPARISON_ARMS,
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
from aspd.multimodel.v3.staged_aspd import (
    STAGED_ARM,
    STAGED_ARMS,
    compare_heldout,
    representation_ranks,
)
from aspd.multimodel.v3.uab_aspd import UAB_ARM, install_interface, transition_decision

# Only the sealed terminal checkpoint from job 56156867 may be evaluated by a
# successor of the training commit. The original training artifacts stay immutable.
UAB_100M_EVAL_REPLAY = {
    "training_git_sha": "3e032bb2b2e1507a0eb8647b4b5190f24f7c302c",
    "report_sha256": "d64eede152898adf572516119bae9270ec41670c30aaf9d4cdb4ac7a60a0f0ee",
    "checkpoint_manifest_sha256": "7321debec38075474ab043996b39aa51e477e4af26f3881128e595656b103aa5",
    "evidence_sha256": "63f9f8f930b7f56b7b9f3116258792f039e33c2d458087d41f1585ce46388051",
}


def matches_uab_100m_eval_replay(report, checkpoint_sha, report_sha, evidence_sha, parent_heldout):
    return (
        parent_heldout is not None and report.get("mode") == "pilot"
        and report.get("delta_aspd", {}).get("arm") == UAB_ARM
        and str(report.get("slurm_job_id")) == "56156867" and report.get("optimizer_steps") == 12208
        and {
            "training_git_sha": report.get("git_sha"),
            "report_sha256": report_sha,
            "checkpoint_manifest_sha256": checkpoint_sha,
            "evidence_sha256": evidence_sha,
        } == UAB_100M_EVAL_REPLAY
    )


def verify_staged_auxk_receipt(auxk, auxk_sha, *, arm, training_git_sha,
                               resume=None, source_auxk_sha=None, parent_heldout=None):
    require(auxk["status"] == "PASS" and auxk["arm"] == arm,
            "Held-out evaluation requires the arm's active AuxK check")
    if resume is None:
        valid = auxk["git_sha"] == training_git_sha
    else:
        valid = auxk_sha == source_auxk_sha == resume["auxk_sha256"]
        if parent_heldout is None:
            valid = valid and auxk["git_sha"] == resume["source_git_sha"]
        else:
            # The parent evaluator already qualified this inherited canary, which
            # can predate the parent's own training commit. Follow the receipt hash.
            valid = valid and (
                arm == UAB_ARM and parent_heldout["status"] == "PASS"
                and parent_heldout["dictionary_health"]["passed"]
                and parent_heldout["arm"] == arm
                and parent_heldout["git_sha"] == resume["source_git_sha"]
                and parent_heldout["optimizer_steps"] == resume["source_step"]
                and parent_heldout["checkpoint_manifest_sha256"] == resume["source_checkpoint_manifest_sha256"]
                and parent_heldout["auxk_canary_sha256"] == auxk_sha
            )
    require(valid, "Held-out evaluation requires the arm's active AuxK check")


def verify_uab_checkpoint_receipts(checkpoint, auxk_sha, *, convergence):
    manifest = json.loads((checkpoint / "manifest.json").read_bytes())
    require(manifest["world_size"] == 2, "UAB evaluation requires two checkpoint owners")
    transition = checkpoint.parents[1] / "uab-transition.json"
    require(json.loads(transition.read_bytes())["status"] == "PASS",
            "UAB frozen state must be bound to a qualified transition")
    transition_sha = sha256(transition)
    replay_sha = None
    if convergence:
        replay = checkpoint.parents[1] / "uab-pilot-replay.json"
        require(json.loads(replay.read_bytes())["status"] == "PASS",
                "UAB checkpoint must continue a verified replay")
        replay_sha = sha256(replay)
    for rank, owner in enumerate(MODEL_ORDER):
        rank_name = f"rank-{rank:05d}"
        sidecar = checkpoint / rank_name / "sidecar.json"
        metadata = checkpoint / rank_name / "dcp" / ".metadata"
        require(
            sha256(sidecar) == manifest["rank_sidecar_sha256"][rank_name]
            and sha256(metadata) == manifest["rank_dcp_metadata_sha256"][rank_name],
            f"UAB checkpoint owner metadata changed: {owner}",
        )
        state = json.loads(sidecar.read_bytes())
        staged = state["runtime_state"]["staged_aspd"]
        require(
            state["model_key"] == owner and state["step"] == manifest["step"]
            and staged["auxk_canary_sha256"] == auxk_sha
            and staged["uab_transition_sha256"] == transition_sha
            and (replay_sha is None or staged["uab_replay_sha256"] == replay_sha),
            f"UAB checkpoint receipt identity mismatch: {owner}",
        )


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


def measure_pool_set(spec, population, calibration, owner, loaded, tokenizer, tokenizers,
                     delta, *, arm, early_auxk_canary=False, design=None):
    rank, world = dist.get_rank(), dist.get_world_size()
    key = owner.local_model_key
    device = next(owner.parameters()).device
    svd = None if early_auxk_canary or delta.operators is None else svd_baselines(delta.operators)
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
            for _ in range(1 if early_auxk_canary else 4):
                payload = stream.next_pool().to_payload() if stream is not None else None
                pool = AlignedAnchorPool.from_payload(_broadcast_object(payload))
                pool.validate(expected_anchors=2048, sequence_length=512, model_order=MODEL_ORDER)
                order_sha = digest(list(pool.anchor_ids))
                if early_auxk_canary:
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
                if early_auxk_canary:
                    local = measure_early_auxk(
                        owner, capture, spec.config, device,
                        isolated_memory_probe=measure_auxk_incremental_peaks if arm in BASELINE_ARMS else None,
                    )
                    dist.all_gather_object(peers, local)
                    observations.append({
                        "ordered_anchors_sha256": order_sha, "models": peers,
                        "unique_anchors": len(seen),
                    })
                    break
                rank_probe = (
                    representation_ranks(owner, capture.valid_anchors, design["rank_probe_anchors_per_pool"])
                    if arm in COMPARISON_ARMS else nullcontext({})
                )
                with rank_probe as ranks:
                    binary, code, local = measure_faithfulness(owner, capture, loaded.forward_model, tokenizer, pool)
                if ranks:
                    local["representation_ranks"] = ranks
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
    return observations


def summarize_pools(observations, monitoring, arm):
    health = qualify_experiment_d(observations, monitoring)
    banks = {}
    for site in SITES:
        bank = health["banks"][site]
        banks[site] = {
            "median_effective_dictionary_size": bank["median_effective_dictionary_size"],
            "top_1_firing_share": bank["max_top_1pct_share"],
            "top_10_firing_share": bank["max_top_10pct_share"],
            **bank["fvu_mean_by_objective"],
        }
        if arm == "DA3" or arm in COMPARISON_ARMS:
            rows = [
                moments
                for pool in observations for matrix in pool["parameter_delta"].values()
                if matrix["bank"] == site
                for moments in matrix["reference_inputs"]["reference"]["full"]
            ]
            denominator = sum(row["native_squared_norm"] for row in rows)
            require(denominator > 0, f"Unresolved common-input delta energy in {site}")
            banks[site]["delta_error"] = sum(row["error_squared_norm"] for row in rows) / denominator
            if arm in COMPARISON_ARMS:
                predicted_energy = sum(row["reconstructed_squared_norm"] for row in rows)
                if predicted_energy > 0:
                    dot = sum(row["inner_product"] for row in rows)
                    banks[site]["delta_cosine"] = dot / (denominator * predicted_energy) ** 0.5
    return health, banks


@torch.no_grad()
def measure_uab_transition(bridge, warmup, loaded, tokenizer, tokenizers, run_dir):
    """Measure both decode directions before allowing any sparse optimizer update."""
    rank, world = dist.get_rank(), dist.get_world_size()
    owner = warmup.owner
    device = next(owner.parameters()).device
    population = bridge.uab_calibration_population
    spec = bridge.spec
    pools = []
    with TemporaryDirectory(prefix="gemma4-uab-transition-") as scratch:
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
            for expected in bridge.calibration["pools"]:
                payload = stream.next_pool().to_payload() if stream is not None else None
                pool = AlignedAnchorPool.from_payload(_broadcast_object(payload))
                pool.validate(expected_anchors=2048, sequence_length=512, model_order=MODEL_ORDER)
                order_sha = digest(list(pool.anchor_ids))
                require(order_sha == expected["ordered_anchors_sha256"],
                        "UAB dense transition is using a different calibration pool")
                capture = _capture_local(
                    pool, local_key=owner.local_model_key, tokenizer=tokenizer, loaded=loaded,
                    registry=spec.registry, device=device, early_exit=True,
                )
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    local = warmup.measure(capture)
                peers = [None] * world
                dist.all_gather_object(peers, local)
                pools.append({"ordered_anchors_sha256": order_sha, "models": peers})
        finally:
            if stream is not None:
                stream.close()
    passes = transition_decision(pools, bridge.staged_design)
    path = run_dir / "uab-transition.json"
    receipt = None
    if rank == 0:
        write_json_immutable(path, {
            "status": "PASS" if passes else "FAIL",
            "scope": "uab_native_and_difference_fidelity_on_two_unchanged_calibration_pools",
            "dense_optimizer_steps": bridge.staged_design["dense_steps"],
            "sparse_optimizer_steps": 0,
            "model_order": MODEL_ORDER,
            "population_sha256": bridge.staged_design["transition_population_sha256"],
            "pools": pools,
        })
        receipt = sha256(path)
    receipt = _broadcast_object(receipt)
    if not passes:
        snapshot = run_dir / f"uab-stage-a-rank-{rank}.pt"
        torch.save(owner.local_encoders.state_dict(), snapshot)
        dist.barrier()
        raise RuntimeError(f"UAB dense transition failed. Preserved interface and scores in {run_dir}")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "assets", "evidence", "population", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--training-report", "--pilot-report", type=Path, required=True)
    parser.add_argument("--early-auxk-canary", action="store_true")
    parser.add_argument("--check-only", action="store_true", help="Check evidence without CUDA or metric writes")
    args = parser.parse_args()
    if args.check_only and args.early_auxk_canary:
        parser.error("--check-only validates held-out evidence only")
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
    pilot_steps = BASELINE_STEPS if arm in BASELINE_ARMS | COMPARISON_ARMS else spec.settings["stages"]["required_pilot_steps"]
    if arm == STAGED_ARM and report["optimizer_steps"] == pilot_steps + 128:
        pilot_steps += 128
    convergence = None
    resume = None
    parent_heldout = None
    if "uab_convergence" in refs:
        require(arm == UAB_ARM and not args.early_auxk_canary, "UAB 50M checkpoint evaluation only")
        convergence = refs["uab_convergence"].load()
        require(refs["uab_convergence"].sha256 == sha256(
            args.config.with_name("experiment_e_gemma4_uab_50m.json")
        ) and convergence["first_new_heldout_step"] == convergence["target_steps"] == 6104,
                "UAB 50M validation milestone changed")
        pilot_steps = convergence["target_steps"]
    if "uab_resume" in refs:
        resume = refs["uab_resume"].load()
        previous = refs["uab_resume_report"].load()
        from_completed = "uab_resume_heldout" in refs
        parent_heldout = refs["uab_resume_heldout"].load() if from_completed else None
        source_manifest = (
            parent_heldout["checkpoint_manifest_sha256"] if parent_heldout is not None
            else previous["recovery_checkpoint"]["manifest_sha256"]
        )
        require(
            convergence is not None
            and refs["uab_resume"].sha256 == sha256(
                args.config.with_name(
                    "experiment_e_gemma4_uab_100m_resume.json" if from_completed
                    else "experiment_e_gemma4_uab_50m_resume.json"
                )
            )
            and refs["uab_resume_report"].sha256 == resume["source_report_sha256"]
            and report["external_resume_checkpoint"] == previous["checkpoint_path"]
            and report["runtime"] == previous["runtime"]
            and previous["git_sha"] == resume["source_git_sha"]
            and source_manifest == resume["source_checkpoint_manifest_sha256"],
            "UAB resume evaluation requires the reviewed source checkpoint and unchanged runtime",
        )
        if from_completed:
            require(
                refs["uab_resume_heldout"].sha256 == resume["source_heldout_sha256"]
                and resume["source_step"] == 6104 and resume["target_step"] == 12208,
                "100M evaluation must bind the verified 50M comparison",
            )
            pilot_steps = resume["target_step"]
    steps = PREFLIGHT_STEPS if args.early_auxk_canary else pilot_steps
    checkpoint, checkpoint_sha = verified_checkpoint(
        report, steps=steps,
        spec=SimpleNamespace(fingerprint=spec.config.fingerprint), dataset_sha=refs["dataset"].sha256,
    )
    replay_100m = matches_uab_100m_eval_replay(
        report, checkpoint_sha, sha256(args.training_report), sha256(args.evidence), parent_heldout,
    )
    require(
        report["mode"] == mode
        and (matches_training_checkpoint(report, checkpoint_sha, git_sha) or replay_100m)
        and (arm == "DA3" or arm in BASELINE_ARMS | COMPARISON_ARMS)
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
        if arm in COMPARISON_ARMS:
            require(
                refs["staged_design"].sha256 == identity["staged_design_sha256"],
                "Held-out evaluation design changed",
            )
            design = refs["staged_design"].load()
            auxk_path = checkpoint.parents[1] / "staged-auxk-canary.json"
            auxk = json.loads(auxk_path.read_bytes())
            auxk_sha = sha256(auxk_path)
            if resume is not None:
                refs["uab_resume_auxk"].load()
            verify_staged_auxk_receipt(
                auxk, auxk_sha, arm=arm, training_git_sha=report["git_sha"], resume=resume,
                source_auxk_sha=refs["uab_resume_auxk"].sha256 if resume is not None else None,
                parent_heldout=parent_heldout,
            )
        else:
            require("auxk_canary" in refs, "Held-out evaluation requires the qualified AuxK canary")
            auxk_ref = refs["auxk_canary"]
            verify_auxk_canary(auxk_ref.load(), calibration, calibration_sha, git_sha, arm=arm)
            auxk_sha = auxk_ref.sha256
            require(
                report.get("experiment_c_auxk_canary_sha256") == auxk_sha,
                "Held-out evaluation must use the pilot's AuxK canary",
            )
    if arm == UAB_ARM and not args.early_auxk_canary:
        require(population_sha == refs["staged_population"].sha256, "UAB held-out population changed")
        verify_uab_checkpoint_receipts(checkpoint, auxk_sha, convergence=convergence is not None)
    if args.check_only:
        print(json.dumps({
            "status": "PASS", "scope": "heldout_artifact_admission_only",
            "optimizer_steps": steps, "checkpoint_manifest_sha256": checkpoint_sha,
            "population_sha256": population_sha, "auxk_canary_sha256": auxk_sha,
            "training_git_sha": report["git_sha"], "evaluation_git_sha": git_sha,
            "heldout_gpu_measurement": "NOT_RUN",
        }, sort_keys=True))
        return
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    rank, world, device = _init_distributed()
    require(world == 2 and "B200" in torch.cuda.get_device_name(device), "Expected two B200 model owners")
    key, tokenizer, loaded, tokenizers = load_sources(spec, args.assets, rank, spec.registry, device)
    owner = ModelOwnedMain2B(spec.config, spec.registry, key, device=device, dtype=torch.float32)
    if arm == UAB_ARM:
        require(population_sha == refs["staged_population"].sha256, "UAB held-out population changed")
        install_interface(owner, spec.config, design)
    owner.train(args.early_auxk_canary).requires_grad_(args.early_auxk_canary)
    if args.early_auxk_canary:
        owner.indexed_auxk_rows_per_chunk = 128
    if arm == CENTERED_PACKER_ARM or arm in STAGED_ARMS:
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
    if arm in COMPARISON_ARMS:
        require(runtime["staged_aspd"]["auxk_canary_sha256"] == auxk_sha,
                "Active AuxK receipt is not bound to the checkpoint")
    if arm == UAB_ARM:
        transition = checkpoint.parents[1] / "uab-transition.json"
        require(
            sha256(transition) == runtime["staged_aspd"]["uab_transition_sha256"]
            and json.loads(transition.read_bytes())["status"] == "PASS",
            "UAB frozen state must be bound to a qualified transition",
        )
    if convergence is not None:
        replay_path = checkpoint.parents[1] / "uab-pilot-replay.json"
        require(
            sha256(replay_path) == runtime["staged_aspd"]["uab_replay_sha256"]
            and json.loads(replay_path.read_bytes())["status"] == "PASS",
            "The 50M checkpoint must continue a verified replay",
        )
    observations = measure_pool_set(
        spec, population, calibration, owner, loaded, tokenizer, tokenizers, delta,
        arm=arm, early_auxk_canary=args.early_auxk_canary, design=design if arm in COMPARISON_ARMS else None,
    )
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
            "unique_validation_anchors": observation["unique_anchors"],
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

    if arm == STAGED_ARM and steps == pilot_steps and steps > BASELINE_STEPS:
        initial_review = json.loads((checkpoint.parents[1] / "matched-heldout.json").read_bytes())
        require(
            initial_review["decision"]["extend_sparse_training"] is True
            and initial_review["optimizer_steps"] == BASELINE_STEPS and initial_review["git_sha"] == git_sha,
            "Extended sparse checkpoint needs a passing bounded pilot review",
        )
    passed = None
    if rank == 0:
        health, banks = summarize_pools(observations, spec.monitoring, arm)
        passed = health["passed"]
        result = {
            "status": "PASS" if passed else "FAIL", "split": "validation",
            "arm": arm, "optimizer_steps": steps, "git_sha": git_sha, "training_git_sha": report["git_sha"],
            "initial_common_state_by_rank": report["initial_common_state_by_rank"],
            "pool_count": len(observations), "domains": sorted({x for row in observations for x in row["domains"]}),
            "checkpoint_manifest_sha256": checkpoint_sha, "population_sha256": population_sha,
            "auxk_canary_sha256": auxk_sha,
            "banks": banks, "dictionary_health": health, "pools": observations,
        }
        if convergence is not None:
            prior = refs["uab_pilot_heldout"].load()
            require(
                prior["population_sha256"] == population_sha
                and prior["optimizer_steps"] == convergence["replay_steps"]
                and [pool["ordered_anchors_sha256"] for pool in prior["pools"]]
                == [pool["ordered_anchors_sha256"] for pool in observations],
                "UAB longitudinal evaluation differs from its pilot population",
            )
            result["longitudinal_4m_reference"] = {
                "sha256": refs["uab_pilot_heldout"].sha256,
                "optimizer_steps": prior["optimizer_steps"], "banks": prior["banks"],
                "scope": "same_holdout_unequal_training_exposures",
            }
            if "uab_resume_heldout" in refs:
                previous_heldout = refs["uab_resume_heldout"].load()
                require(
                    previous_heldout["population_sha256"] == population_sha
                    and [pool["ordered_anchors_sha256"] for pool in previous_heldout["pools"]]
                    == [pool["ordered_anchors_sha256"] for pool in observations],
                    "100M UAB evaluation must reuse the exact 50M validation pools",
                )
                result["longitudinal_50m_reference"] = {
                    "sha256": refs["uab_resume_heldout"].sha256,
                    "optimizer_steps": previous_heldout["optimizer_steps"],
                    "banks": previous_heldout["banks"],
                    "scope": "same_holdout_unequal_training_exposures",
                }
        elif arm == UAB_ARM:
            controls = {name: refs[name].load() for name in ("control_sparse_match", "control_exposure_match")}
            result["versus_centered"] = compare_heldout(result, controls, design["decision"])
            result["versus_previous_staged"] = compare_heldout(
                result, {"matched_exposure_and_sparse": refs["previous_staged"].load()}, design["decision"],
            )
        write_json_immutable(args.output, result)
    passed = _broadcast_object(passed)
    dist.destroy_process_group()
    if not passed and arm not in COMPARISON_ARMS:
        raise SystemExit(f"Gemma 4 pilot held-out evaluation failed. See {args.output}")


if __name__ == "__main__":
    main()
