"""Verify the independently issued Experiment F execution contract."""

import json
from pathlib import Path

from .behavior import qualify_behavior, score_archive
from .corpus_audit import required_counts
from .gpu_evidence import validate_gpu
from .identity import execution_source, model_identity, sha256_id
from .localization import confirm_common, select_common, verify_measurements
from .settings import EXPLORATORY, MAIN_PROTOCOLS, Settings, digest, fingerprint
from .settings import PRODUCTION as PRODUCTION

EXPERIMENT_F_SOURCE_SHA256 = "25e36b7fd101379b73707a297a37d9b0259d80fa3aae478e635ea9e8e28d7001"


def artifact(ref, directory, label):
    path = (directory / ref["file"]).resolve()
    if not path.is_file() or digest(path) != ref["sha256"]:
        raise ValueError(f"Missing or changed {label} evidence")
    return path


def evidence(contract, kind, directory):
    return json.loads(artifact(contract["evidence"][kind], directory, kind).read_text())


def storage_identity(config, roots, project):
    return {
        "ceiling_bytes": config.project_ceiling_bytes,
        "reserve_bytes": config.reserve_bytes,
        "roots": sorted({str(Path(root).resolve()) for root in roots}),
        "lustre_project_id": project,
    }


def review_bindings(config, config_path, dataset_sha, *, roots=(), project=None, code=None):
    config.require(*MAIN_PROTOCOLS)
    return {
        "schema": 2 if config.protocol == PRODUCTION else 3,
        "experiment": config.protocol,
        **({"objective_variant": config.variant} if config.unified else {}),
        "execution_sha256": code or execution_source(),
        "configuration_sha256": digest(config_path),
        "resolved_settings_sha256": fingerprint(config.resolved()),
        "source_manifest_sha256": digest(config.source_manifest),
        "models": model_identity(config),
        "corpus_manifest_sha256": dataset_sha,
        "selected_layers": list(config.layers),
        "storage": storage_identity(config, roots, project),
    }


def review_contract(path, config, config_path, dataset_sha, *, roots=(), project=None, code=None):
    config.require(*MAIN_PROTOCOLS)
    if path is None:
        raise ValueError(
            "Experiment F requires an independently reviewed or user-authorized execution contract"
        )
    path = Path(path).resolve()
    decision = json.loads(path.read_text())
    directory = path.parent
    expected = review_bindings(
        config, config_path, dataset_sha, roots=roots, project=project, code=code
    )
    if not expected["storage"]["roots"] or any(decision.get(k) != v for k, v in expected.items()):
        raise ValueError(
            "Execution authorization does not match reviewed code, config, sources, corpus or storage"
        )
    code = expected["execution_sha256"]
    source = expected["source_manifest_sha256"]
    models = expected["models"]
    check_training_authority(decision, config)
    corpus = evidence(decision, "corpus", directory)
    split_sizes = {
        "train": (config.warmup_updates + config.sparse_updates) * config.batch,
        "calibration": config.calibration_pools * config.pool,
        "validation": config.validation_pools * config.pool,
    }
    counts = {split: required_counts(config, size) for split, size in split_sizes.items()}
    if (
        corpus.get("manifest_sha256") != dataset_sha
        or corpus.get("schema") != 3
        or corpus.get("excluded_parent_policy")
        != "exclude_all_segments_if_any_segment_matches_literal"
        or corpus.get("required") != counts
        or corpus.get("cross_split_parent_count") != 0
        or any(
            corpus["available"][split].get(k, -1) < n
            for split, row in counts.items()
            for k, n in row.items()
        )
    ):
        raise ValueError("Reviewed corpus capacity or parent split isolation is incomplete")
    corpus_policy = evidence(decision, "corpus_policy", directory)
    if (
        corpus_policy.get("manifest_sha256") != dataset_sha
        or corpus_policy.get("status") != "APPROVED"
        or not corpus_policy.get("reviewer")
        or corpus_policy.get("exclusions_sha256") != corpus["exclusions_sha256"]
        or not corpus_policy.get("leakage_audit_sha256")
    ):
        raise ValueError("Missing reviewed licensing/exclusion and near-duplicate corpus evidence")

    if (
        digest(
            artifact(
                decision["evidence"]["corpus_leakage_audit"], directory, "corpus leakage audit"
            )
        )
        != corpus_policy["leakage_audit_sha256"]
    ):
        raise ValueError("Changed corpus leakage audit")
    weights = approved_weights(decision, directory, config)
    if config.protocol == PRODUCTION:
        validate_behavior_evidence(decision, directory, config_path, code, models, source)
        validate_localization(decision, directory, config, code, models, source, weights)
    else:
        native = evidence(decision, "native", directory)
        from .preflight import verify_native_receipt

        if (
            native["execution_sha256"] != code
            or native["source_manifest_sha256"] != source
            or native["models"] != models
            or native["selected_layers"] != list(config.layers)
        ):
            raise ValueError("Exploratory authorization does not match native verification")
        verify_native_receipt(native["matrices"], config)
        if decision["layer_window_status"] == "CAUSALLY_VALIDATED_LAYER_WINDOW":
            validate_localization(decision, directory, config, code, models, source, weights)
    if decision.get("gpu_headroom_fraction") != 0.15:
        raise ValueError("Experiment F requires the reviewed 15% CUDA capacity headroom")
    for kind in ("reduced", "full"):
        validate_gpu(
            evidence(decision, f"{kind}_gpu", directory),
            config,
            kind,
            code=code,
            source=source,
            models=models,
            weights=weights,
            margin=decision.get("gpu_headroom_fraction"),
        )
    return digest(path)


def check_training_authority(decision, config):
    if digest(config.source_manifest) != EXPERIMENT_F_SOURCE_SHA256:
        raise ValueError("Experiment F requires its original pinned source manifest")
    if config.protocol == PRODUCTION:
        if (
            decision.get("approved_for_main100m") is not True
            or not isinstance(decision.get("reviewer"), str)
            or not decision["reviewer"].strip()
            or "user_authorization" in decision
        ):
            raise ValueError("Confirmatory execution requires the independent reviewer contract")
        return

    config.require(EXPLORATORY)
    variant_dir = "experiment_f" if config.unified else "legacy_partitioned"
    authoritative = Settings.read(f"configs/llama_four_aspd/{variant_dir}/main100m.json")
    current = config.resolved()
    expected = authoritative.resolved()
    expected.update(protocol=EXPLORATORY, layer_start=config.layer_start)
    if current != expected:
        raise ValueError("Exploratory protocol must preserve the exact main100m configuration")
    user = decision.get("user_authorization")
    if (
        decision.get("schema") != 3
        or decision.get("experiment") != EXPLORATORY
        or decision.get("purpose") != "EXPLORATORY_PARAMETER_DECOMPOSITION"
        or decision.get("behavioral_qualification") != "PENDING"
        or "approved_for_main100m" in decision
        or "reviewer" in decision
        or "behavior_archive" in decision
        or not isinstance(user, dict)
        or user.get("status") != "USER_AUTHORIZED_EXPLORATORY"
        or user.get("starting_commit")
        != (
            "cb8b68c984755db66ec64e11638ace680b8a7eaa"
            if config.unified
            else "c60de07351518984d1b93201dec162b180420a6f"
        )
        or (config.unified and user.get("objective_variant") != config.variant)
        or user.get("configuration_sha256") != decision.get("configuration_sha256")
        or user.get("execution_sha256") != decision.get("execution_sha256")
        or not sha256_id(user.get("configuration_sha256"))
        or not sha256_id(user.get("execution_sha256"))
        or user.get("exposures") != (config.warmup_updates + config.sparse_updates) * config.batch
    ):
        raise ValueError(
            "Exploratory execution requires the exact user authorization and PENDING behavior"
        )
    if {"behavior", "behavior_policy"} & decision.get("evidence", {}).keys():
        raise ValueError("Exploratory authorization cannot reuse confirmatory behavioral evidence")
    layer_status = decision.get("layer_window_status")
    if layer_status == "PROVISIONAL_LAYER_WINDOW":
        if (
            config.layer_start != 12
            or decision.get("localization_status") != "UNAVAILABLE"
            or not decision.get("localization_unavailable_reason", "").strip()
            or any(
                key == "selection" or key.startswith(("localization_", "discovery_"))
                for key in decision.get("evidence", {})
            )
        ):
            raise ValueError(
                "Provisional L12–L19 is only permitted when localization is unavailable"
            )
    elif (
        layer_status != "CAUSALLY_VALIDATED_LAYER_WINDOW"
        or decision.get("localization_status") != "CONFIRMED"
    ):
        raise ValueError("Completed negative or unsupported localization cannot authorize main100m")


def approved_weights(decision, directory, config):
    kind = "behavior" if config.protocol == PRODUCTION else "native"
    weights = evidence(decision, kind, directory)["merged_weights_sha256"]
    if set(weights) != set(model_identity(config)) or not all(map(sha256_id, weights.values())):
        raise ValueError("Execution contract lacks the four verified BF16 weight identities")
    return weights


def verify_behavior_config(generated_sha, config_path, refs, directory):
    if generated_sha == digest(config_path):
        return
    if "generation_config" not in refs:
        raise ValueError("Provide the exact generation config if the training window changed")
    original = artifact(refs["generation_config"], directory, "behavior generation config")
    if digest(original) != generated_sha:
        raise ValueError("Behavior generation config differs from its approved archive")
    generated, training = Settings.read(original), Settings.read(config_path)
    generated.require(PRODUCTION)
    training.require(PRODUCTION)
    # Native generation uses full frozen models. The window changes the projection
    # audit and training registry only. Final GPU evidence still binds that window.
    expected = generated.resolved() | {"layer_start": training.layer_start}
    if expected != training.resolved() or digest(generated.source_manifest) != digest(
        training.source_manifest
    ):
        raise ValueError("Behavior and training configs differ beyond the selected layer window")


def validate_behavior_evidence(decision, directory, config_path, code, models, source):
    behavior = evidence(decision, "behavior", directory)
    refs = decision["behavior_archive"]
    files = {
        name: artifact(refs[name], directory, name)
        for name in ("manifest", "labels", "calibration", "controls", "judge")
    }
    if files["manifest"].name != "manifest.json":
        raise ValueError("Reviewed manifest must be the scored manifest.json")
    required_annotations = ("rubric", "packet", "annotations", "resolutions", "policy", "sealed")
    annotation_refs = refs.get("annotation", {})
    if set(annotation_refs) != set(required_annotations):
        raise ValueError("Production requires sealed blinded adjudication evidence for all owners")
    computed = score_archive(
        files["manifest"].parent,
        files["labels"],
        files["calibration"],
        files["controls"],
        files["judge"],
        code=code,
        annotation={
            name: artifact(annotation_refs[name], directory, name) for name in required_annotations
        },
    )
    if (
        computed != behavior
        or behavior.get("schema") != 3
        or not behavior.get("generation_review")
        or behavior.get("annotation", {}).get("status", {}).get("status") != "COMPLETE"
        or behavior["models"] != models
        or behavior["source_manifest_sha256"] != source
    ):
        raise ValueError("Behavior receipt differs from immutable scored archive or pinned models")
    verify_behavior_config(behavior.get("configuration_sha256"), config_path, refs, directory)
    policy = evidence(decision, "behavior_policy", directory)
    if policy.get("judgment_archive_sha256") != fingerprint(
        {k: behavior[k] for k in ("judge_sha256", "generation_completion_sha256", "annotation")}
    ):
        raise ValueError(
            "Approved qualification decisions do not bind the exact behavioral evidence"
        )
    launch = json.loads((files["manifest"].parent / "launch-approval.json").read_text())
    preregistered = {k: v for k, v in policy.items() if k != "judgment_archive_sha256"}
    if launch["measurement_protocol"]["qualification_policy_sha256"] != fingerprint(preregistered):
        raise ValueError("Scientific thresholds or reviewer changed after behavioral generation")
    qualify_behavior(behavior, policy)
    return behavior["merged_weights_sha256"]


def validate_localization(decision, directory, config, code, models, source, weights):
    selection = evidence(decision, "selection", directory)
    discovery = [
        evidence(decision, f"discovery_{name}", directory)
        for name in ("medical", "finance", "sports")
    ]
    candidate = select_common(discovery, selection["rule"])
    if (
        candidate["status"] != "NOMINATED"
        or candidate["window_start"] != config.layer_start
        or any(selection.get(k) != json.loads(json.dumps(v)) for k, v in candidate.items())
    ):
        raise ValueError("Selected window differs from canonical discovery receipts")
    confirmations = [
        evidence(decision, f"localization_{name}", directory)
        for name in ("medical", "finance", "sports")
    ]
    confirmed = confirm_common(
        confirmations, selection, decision["evidence"]["selection"]["sha256"]
    )
    packet = evidence(decision, "localization_protocol", directory)
    semantic = artifact(
        decision["evidence"]["semantic_leakage_audit"], directory, "semantic leakage audit"
    )
    if (
        packet.get("status") != "APPROVED"
        or not packet.get("reviewer")
        or fingerprint(packet) != confirmed["protocol"]["packet_fingerprint"]
        or packet.get("semantic_review_sha256") != digest(semantic)
    ):
        raise ValueError("Localization requires reviewed semantic independence evidence")
    for key in ("family", "prompt_sha256", "id"):
        reserved = set(packet["final_circuit_registry"][key])
        for population in (selection["cohort_identity"], confirmed["cohort_identity"]):
            if not reserved or reserved.intersection(
                row[key] for rows in population.values() for row in rows
            ):
                raise ValueError("Localization overlaps the reserved final circuit cohort")
    for record in discovery + confirmations:
        verify_measurements(record, packet, selection["rule"])
        if (
            record["execution_sha256"] != code
            or record["source_manifest_sha256"] != source
            or record["models"] != models
            or record["reference_weights_sha256"] != weights["base"]
            or record["target_weights_sha256"] != weights[record["target"]]
        ):
            raise ValueError(
                "Localization evidence differs from reviewed models or effective weights"
            )


def main():
    import argparse

    from .data import Corpus

    parser = argparse.ArgumentParser(description="Draft or verify an Experiment F review on CPU.")
    parser.add_argument("operation", choices=("draft", "verify"))
    parser.add_argument("--config", required=True)
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--storage-root", action="append", required=True)
    parser.add_argument("--lustre-project-id", type=int)
    parser.add_argument("--contract", help="Required only for verify")
    args = parser.parse_args()
    if (args.operation == "verify") != bool(args.contract):
        parser.error("--contract is required for verify and must be omitted for draft")
    config = Settings.read(args.config)
    corpus = Corpus(args.corpus, config)
    try:
        options = {"roots": args.storage_root, "project": args.lustre_project_id}
        if args.operation == "verify":
            sha = review_contract(args.contract, config, args.config, corpus.identity, **options)
            print(json.dumps({"status": "VERIFIED_REVIEW_BINDINGS", "review_sha256": sha}))
        else:
            bindings = review_bindings(config, args.config, corpus.identity, **options)
            print(
                json.dumps(
                    {
                        **bindings,
                        "status": "DRAFT_NO_EXECUTION_AUTHORITY",
                        "gpu_headroom_fraction": 0.15,
                        "evidence": {},
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
    finally:
        corpus.close()


if __name__ == "__main__":
    main()
