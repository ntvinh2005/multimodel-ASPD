"""Admission and resume adapter for the existing two-owner Delta-ASPD trainer."""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import torch

from aspd.multimodel.v3.delta_aspd import DELTA_ENERGY_FLOOR, SITES, calibrated_coefficient
from aspd.multimodel.v3.experiment_c import sha256
from aspd.multimodel.v3.experiment_c2 import ordered_anchor_sha256
from aspd.multimodel.v3.experiment_c_admission import (
    EARLY_AUXK_PROBE_DEAD_FEATURES,
    EvidenceRef,
    existing_recovery_checkpoint_bytes,
    validate_auxk_backend_measurements,
    validate_preflight_report,
)
from aspd.multimodel.v3.experiment_c_training import manifest_mixed_stream
from aspd.multimodel.v3.experiment_e_gemma4 import FAMILY, OUTPUT, ExperimentE
from aspd.multimodel.v3.gemma4_em import MODEL_ORDER
from aspd.multimodel.v3.staged_aspd import CONTROL_ARM, STAGED_ARM, STAGED_ARMS
from aspd.multimodel.v3.uab_aspd import UAB_ARM, interface_parameter_counts

COMPARISON_ARMS = STAGED_ARMS | {UAB_ARM}

PREFLIGHT_STEPS = 4
BASELINE_STEPS = 513
CENTERED_PACKER_ARM = "DA0_CENTERED"
BASELINE_ARMS = frozenset(("DA0", CENTERED_PACKER_ARM))
BASELINE_PREFLIGHT_PAYLOAD_BYTES = 64_000_000_000
AUXK_CANARY_SCOPE = "gemma4_preflight_native_pool_auxk_fp32_parity_with_probe_dead_mask"
DA0_VERIFIED_PREFLIGHT_GIT = "0092cd6f0f1d3112a440525c3bda5617634f9b45"
DA0_VERIFIED_PREFLIGHT_MANIFEST = "84d20596bde62993ecd4178c2401f75abf019ce0406410fa86458feeb371b1f5"


def matches_training_checkpoint(report, manifest_sha, git_sha):
    if report["git_sha"] == git_sha:
        return True
    # Only the verified four updates from job 55861192 can cross the canary fix.
    return (
        report["mode"] == "preflight" and report["delta_aspd"]["arm"] == "DA0"
        and report["git_sha"] == DA0_VERIFIED_PREFLIGHT_GIT
        and manifest_sha == DA0_VERIFIED_PREFLIGHT_MANIFEST
    )


def require(condition, message):
    if not condition:
        raise PermissionError(message)


def verify_calibration(result, spec, native_ref, window_ref):
    targets = {matrix.key.split(".", 1)[1] for matrix in spec.registry[MODEL_ORDER[0]].targets()}
    energies = result.get("energies", {})
    checks = result.get("fp64_reference", {})
    gradients = result.get("gradient_rows", {})
    require(
        result.get("status") == "PASS" and result.get("scope") == "gemma4_frozen_calibration_no_optimizer"
        and result.get("config_fingerprint") == spec.config.fingerprint()
        and result.get("reference_owner") == "reference" and result.get("anchors") == 4096
        and len(result.get("pools", [])) == 2 and result.get("energy_floor") == DELTA_ENERGY_FLOOR
        and result.get("native_sha256") == native_ref.sha256
        and result.get("window_sha256") == window_ref.sha256
        and set(energies) == set(checks) == targets
        and all(
            math.isfinite(energy) and energy >= 0
            and math.isclose(energy, checks[key]["energy_sum"] / 4096, rel_tol=1e-12)
            and 0 <= checks[key]["maximum_reference_tolerance_ratio"] <= 1
            for key, energy in energies.items()
        )
        and set(gradients) == set(MODEL_ORDER)
        and all(set(rows) == targets for rows in gradients.values()),
        "Experiment E frozen calibration or FP64 reference is invalid",
    )
    moments = [row["moments"] for rows in gradients.values() for row in rows.values()]
    expected = calibrated_coefficient(sum(row[0] for row in moments), sum(row[1] for row in moments))
    observed = result["gradient_calibration"]["lambda_delta"]
    require(math.isclose(observed, expected, rel_tol=1e-12), "Experiment E delta coefficient changed")
    indices = result["delta_indices"]
    require(
        set(indices) == set(SITES) and all(
            len(group) == 2048 and group == sorted(set(group))
            and all(type(index) is int and 0 <= index < 8192 for index in group)
            for group in indices.values()
        ),
        "Experiment E requires an exhaustive 75/25 frozen partition in each bank",
    )



def verify_auxk_canary(rows, calibration, calibration_sha, git_sha, *, arm="DA3"):
    """Check active AuxK on the same trainer, frozen definitions and natural pool."""
    require(
        rows.get("status") == "PASS" and rows.get("scope") == AUXK_CANARY_SCOPE
        and rows.get("arm") == arm
        and rows.get("split") == "validation" and rows.get("optimizer_steps") == PREFLIGHT_STEPS
        and rows.get("optimizer_updates_in_canary") == 0
        and rows.get("unique_validation_anchors") == 2048
        and rows.get("git_sha") == git_sha
        and rows.get("config_fingerprint") == calibration["config_fingerprint"]
        and rows.get("calibration_sha256") == calibration_sha
        and rows.get("population_sha256") == calibration["population_sha256"]
        and rows.get("ordered_anchors_sha256") == calibration["pools"][0]["ordered_anchors_sha256"],
        "Experiment E needs its own active AuxK parity evidence",
    )
    owners = rows.get("models", [])
    isolated = arm in BASELINE_ARMS
    require(
        not isolated or rows.get("auxk_memory_scope") == "first_decoder_per_bank"
        and rows.get("indexed_auxk_rows_per_chunk") == 128,
        "DA0 AuxK requires a bounded full-pool measurement and isolated PRE/MID memory measurements",
    )
    validate_auxk_backend_measurements(
        owners, model_order=MODEL_ORDER, probe_dead_count=EARLY_AUXK_PROBE_DEAD_FEATURES,
        isolated_memory=isolated,
    )
    for owner in owners:
        for backend in owner["backends"].values():
            losses = backend["losses"]
            require(
                all(any(
                    name.startswith(f"loss/auxk/{site}/{owner['model']}/")
                    and math.isfinite(value) and value > 0 for name, value in losses.items()
                ) for site in SITES),
                "Experiment E AuxK canary must exercise both PRE and MID in both backends",
            )



def verified_packer_centers(receipt, calibration, calibration_sha, spec):
    require(
        receipt.get("status") == "PASS"
        and receipt.get("scope") == "gemma4_centered_packer_initialization_parity"
        and receipt.get("optimizer_updates") == 0 and receipt.get("seed") == spec.config.optimization.seed
        and receipt.get("population_sha256") == calibration["population_sha256"]
        and receipt.get("calibration_sha256") == calibration_sha
        and receipt.get("config_fingerprint") == spec.config.fingerprint()
        and len(receipt.get("pools", ())) == 2,
        "Centered-packer pilot requires matching B200 initialization evidence",
    )
    fit, parity = receipt["pools"]
    require(
        [row["ordered_anchors_sha256"] for row in receipt["pools"]]
        == [row["ordered_anchors_sha256"] for row in calibration["pools"]]
        and 0 < fit.get("fit_anchors", 0) <= 2048 and parity.get("evaluated_anchors") == 2048
        and re.fullmatch(r"[a-f0-9]{64}", fit.get("fit_anchor_sha256", "")) is not None
        and bool(fit["documents"])
        and set(fit["documents"]) <= set(calibration["pools"][0]["documents"]) - set(parity["documents"])
        and set(parity["documents"]) == set(calibration["pools"][1]["documents"])
        and [row["owner"] for row in parity.get("models", [])] == list(MODEL_ORDER),
        "Centered-packer calibration or held-out pool changed",
    )
    centers = {}
    for row in parity["models"]:
        role = row["owner"]
        expected = len(spec.registry[role].layers) * spec.registry[role].hidden_size
        require(
            row.get("passes") is True
            and set(row.get("parity", {})) == {"fp32", "bf16"}
            and all(
                set(banks) == set(SITES) and all(
                    record == {
                        "raw_logits_equal": True, "sparse_values_equal": True, "support_flips": 0,
                    } for record in banks.values()
                ) for banks in row["parity"].values()
            )
            and set(row.get("centers", {})) == set(SITES)
            and all(
                len(v) == expected and all(type(value) in (float, int) and math.isfinite(value) for value in v)
                for v in row["centers"].values()
            ),
            "Centered packer needs finite calibration centers and exact FP32/BF16 parity",
        )
        centers[role] = row["centers"]
    return centers


def install_centered_packer(owner, centers):
    for site in SITES:
        packer = owner.local_encoders[site].packer
        packer.recenter_input_(
            torch.as_tensor(centers[owner.local_model_key][site], device=packer.projection.weight.device)
        )


def verify_corpus_extension(dataset, alignment, pilot_dataset, pilot_alignment, pilot_hash, pilot_steps):
    before, after = pilot_alignment["step_digests"], alignment["step_digests"]
    policy = ("behavioral_population_sha256", "general_dataset_revision", "cross_domain_exact_deduplication",
              "behavioral_leakage_screen")
    require(
        dataset.get("prefix_dataset_sha256") == pilot_hash
        and pilot_alignment["dataset_sha256"] == pilot_hash
        and pilot_dataset["status"] == pilot_alignment["status"] == "PASS"
        and all(dataset[key] == pilot_dataset[key] for key in policy)
        and pilot_steps <= len(before) < len(after) and after[:len(before)] == before
        and all(alignment[key] == pilot_alignment[key]
                for key in ("model_order", "tokenizer_sha256", "canonical_policy")),
        "Experiment E continuation requires the append-only, ordered pilot prefix",
    )


def project_storage(roots):
    output = subprocess.check_output(["du", "-x", "-s", "-c", "-B1", *roots], text=True)
    occupied, label = output.splitlines()[-1].split()
    if label != "total":
        raise ValueError("Cannot resolve project storage usage")
    info = subprocess.check_output(["lfs", "project", "-d", roots[0]], text=True).split()
    project_id = int(info[0])
    quota = subprocess.check_output(["lfs", "quota", "-p", str(project_id), roots[0]], text=True)
    data = quota.strip().splitlines()[-1].split()
    used, hard = int(data[1].rstrip("*")), int(data[3])
    if hard <= 0:
        raise ValueError("Cannot resolve the finite HiPerGator project quota")
    return int(occupied), shutil.disk_usage(roots[0]).free, max(0, (hard - used) * 1024)


class ExperimentEBridge:
    """Load sealed scientific and stage evidence before any optimization can begin."""

    order = MODEL_ORDER
    prefix_dataset = None
    output_root = OUTPUT

    def __init__(self, config_path, args, git_sha):
        require(
            args.experiment_e_assets and args.experiment_e_evidence and args.experiment_e_contract
            and args.strategy == "model_owned" and not args.skip_checkpoint
            and args.run_dir.parent == OUTPUT and not args.run_dir.exists()
            and re.fullmatch(r"job_\d+_(preflight|pilot|main)", args.run_dir.name) is not None,
            "Experiment E requires owned ranks, a new run namespace and measured stage evidence",
        )
        self.assets = args.experiment_e_assets.resolve(strict=True)
        raw = json.loads((self.assets / "base/config.json").read_bytes())
        self.spec = spec = ExperimentE(config_path, raw)
        self.config = spec.config
        review = json.loads(args.experiment_e_contract.read_bytes())
        self.arm = review.get("diagnostic_arm", "DA3")
        is_uab_convergence = "uab_convergence_sha256" in review
        is_uab_resume = "uab_resume_sha256" in review
        is_uab_100m = is_uab_resume and review.get("optimizer_steps") == 12208
        require(not is_uab_resume or is_uab_convergence, "UAB resume requires a convergence diagnostic")
        self.uab_convergence = None
        self.uab_replay_checkpoint = None
        self.uab_resume = None
        self.uab_resume_artifacts = {}
        self.full_payload_bytes = None
        staged = self.arm in COMPARISON_ARMS
        is_uab = self.arm == UAB_ARM
        require(
            self.arm == "DA3" or self.arm in BASELINE_ARMS and args.mode in {"preflight", "pilot"}
            or staged and args.mode == "pilot",
            "Experiment E baseline arms are bounded diagnostics and cannot enter production",
        )
        pilot_steps = BASELINE_STEPS if self.arm in BASELINE_ARMS | COMPARISON_ARMS else spec.settings["stages"]["required_pilot_steps"]
        if self.arm == STAGED_ARM:
            pilot_steps += 128
        if is_uab_convergence:
            require(is_uab and args.mode == "pilot", "UAB convergence is a bounded diagnostic only")
            pilot_steps = 12208 if is_uab_100m else 6104
        self.steps = {
            "preflight": PREFLIGHT_STEPS, "pilot": pilot_steps,
            "main": spec.settings["stages"]["production_steps"],
        }.get(args.mode)
        require(self.steps == args.max_steps, "Experiment E optimizer-step ceiling changed")
        self.single_anchor_btree = args.mode == "main" or is_uab_convergence
        self.compressed_checkpoint_payload_bytes = (
            BASELINE_PREFLIGHT_PAYLOAD_BYTES
            if self.arm == CENTERED_PACKER_ARM or self.arm == "DA0" and args.mode == "preflight" else None
        )
        self.single_terminal_checkpoint = self.arm in BASELINE_ARMS | COMPARISON_ARMS and args.mode == "pilot"
        self.model_only_checkpoint = self.arm in {CONTROL_ARM, UAB_ARM} and not is_uab_convergence
        self.model_only_payload_bytes = None
        self.staged_design = None
        self.staged_control = None

        self.evidence = records = json.loads(args.experiment_e_evidence.read_bytes())
        refs = {name: EvidenceRef.model_validate(ref) for name, ref in records.items()}
        evidence = {name: ref.load() for name, ref in refs.items()}
        expected_review = {
            "experiment": FAMILY, "stage": args.mode, "git_sha": git_sha,
            "config_sha256": sha256(config_path), "config_fingerprint": self.config.fingerprint(),
            "evidence_sha256": sha256(args.experiment_e_evidence), "optimizer_steps": self.steps,
        }
        if staged:
            design_path = config_path.with_name(
                "experiment_e_gemma4_uab.json" if is_uab else "experiment_e_gemma4_staged.json"
            )
            require("staged_design" in refs and refs["staged_design"].sha256 == sha256(design_path),
                    "Staged design must match the checked-in comparison")
            self.staged_design = evidence["staged_design"]
            require(
                self.staged_design["experiment"] == FAMILY
                and self.staged_design["pilot_steps"] == BASELINE_STEPS
                and self.staged_design["dense_steps"] == 128
                and (is_uab or self.staged_design["sparse_extension_steps"] == BASELINE_STEPS)
                and refs["staged_population"].sha256 == self.staged_design["heldout_population_sha256"],
                "Staged ASPD comparison budget or validation population changed",
            )
            self.staged_population = evidence["staged_population"]
            if is_uab:
                self.uab_calibration_population = evidence["uab_calibration_population"]
                require(refs["uab_calibration_population"].sha256 == self.staged_design["transition_population_sha256"]
                        == evidence["calibration"]["population_sha256"], "UAB transition pool identity changed")
                self.uab_comparators = {
                    name: evidence[name]
                    for name in ("control_sparse_match", "control_exposure_match", "previous_staged")
                }
                for name, steps, arm in (
                    ("control_sparse_match", 385, CONTROL_ARM), ("control_exposure_match", 513, CONTROL_ARM),
                    ("previous_staged", 513, STAGED_ARM),
                ):
                    row = self.uab_comparators[name]
                    require(
                        row["arm"] == arm and row["optimizer_steps"] == steps
                        and row["git_sha"] == self.staged_design["historical_pilot_git"]
                        and row["population_sha256"] == refs["staged_population"].sha256,
                        "Historical UAB comparison artifacts are mismatched",
                    )
                layout = spec.registry[MODEL_ORDER[0]]
                counts = interface_parameter_counts(
                    len(layout.layers), layout.hidden_size, self.staged_design["bus_width"],
                    self.staged_design["trunk_blocks"], spec.config.architecture.dictionary_size,
                )
                physical = sum((part.d_in + part.d_out) * spec.config.architecture.dictionary_size
                               for model in spec.registry.values() for part in model.targets())
                activation = 4 * len(layout.layers) * (spec.config.architecture.dictionary_size + 1) * layout.hidden_size
                model_payload_bytes = 4 * (
                    physical + activation + 2 * counts["dense_parameters_per_rank"]
                    + 4 * counts["readout_per_bank"]
                )
                if is_uab_convergence:
                    self.full_payload_bytes = model_payload_bytes + 8 * (
                        physical + activation + 4 * counts["readout_per_bank"]
                    )
                else:
                    self.model_only_payload_bytes = model_payload_bytes
            if self.arm == STAGED_ARM:
                self.staged_control = {key: evidence[key] for key in ("control_sparse_match", "control_exposure_match")}
                for label, expected in (("control_sparse_match", 385), ("control_exposure_match", 513)):
                    control = self.staged_control[label]
                    require(
                        control["arm"] == CONTROL_ARM and control["optimizer_steps"] == expected
                        and control["git_sha"] == git_sha
                        and control["population_sha256"] == self.staged_design["heldout_population_sha256"],
                        "Staged continuation needs both matched measured controls",
                    )
        if self.arm in BASELINE_ARMS | COMPARISON_ARMS:
            expected_review["diagnostic_arm"] = self.arm
        if is_uab_convergence:
            convergence_path = config_path.with_name("experiment_e_gemma4_uab_50m.json")
            convergence_sha = refs["uab_convergence"].sha256
            require(convergence_sha == sha256(convergence_path), "UAB 50M protocol identity changed")
            expected_review["uab_convergence_sha256"] = convergence_sha
            self.uab_convergence = evidence["uab_convergence"]
            require(
                self.uab_convergence["arm"] == UAB_ARM and self.uab_convergence["target_steps"] == 6104
                and self.uab_convergence["first_new_heldout_step"] == 6104
                and self.uab_convergence["replay_steps"] == BASELINE_STEPS
                and self.uab_convergence["pilot_benchmark_sha256"] == refs["uab_pilot_benchmark"].sha256
                and self.uab_convergence["pilot_heldout_sha256"] == refs["uab_pilot_heldout"].sha256,
                "The 50M protocol must bind the previous digital evidence and exact replay boundary",
            )
        if is_uab_resume:
            resume_ref = refs["uab_resume"]
            require(
                resume_ref.sha256 == sha256(config_path.with_name(
                    "experiment_e_gemma4_uab_100m_resume.json" if is_uab_100m
                    else "experiment_e_gemma4_uab_50m_resume.json"
                )),
                "UAB resume protocol identity changed",
            )
            expected_review["uab_resume_sha256"] = resume_ref.sha256
            self.uab_resume = evidence["uab_resume"]
        require(review == expected_review, "Experiment E execution contract does not bind this stage and reviewed commit")

        revisions = {key: spec.registry[key].revision for key in MODEL_ORDER}
        config_sha = sha256(config_path)
        native, window = evidence["native"], evidence["window"]
        require(
            native["status"] == "PASS" and window["status"] == "WINDOW_SUPPORTED"
            and native["source_revisions"] == revisions and native["config_sha256"] == config_sha
            and window["native_receipt_sha256"] == refs["native"].sha256
            and native["selected_layers"] == list(spec.registry[MODEL_ORDER[0]].layers),
            "Experiment E requires native and window qualification from the same frozen sources",
        )
        self.calibration = evidence["calibration"]
        verify_calibration(self.calibration, spec, refs["native"], refs["window"])
        self.identity = {
            "experiment": FAMILY, "arm": self.arm,
            "lambda_delta": 0.0 if self.arm in BASELINE_ARMS else self.calibration["gradient_calibration"]["lambda_delta"],
            "delta_indices": None if self.arm in BASELINE_ARMS else self.calibration["delta_indices"],
            "calibration_sha256": refs["calibration"].sha256,
        }
        if staged:
            self.identity["staged_design_sha256"] = refs["staged_design"].sha256
        centered = self.arm == CENTERED_PACKER_ARM or self.arm in STAGED_ARMS
        self.centered_packer_centers = None
        require(
            ("centered_packer_canary" in refs) == centered,
            "Centered-packer evidence must match the requested arm",
        )
        if centered:
            self.centered_packer_centers = verified_packer_centers(
                evidence["centered_packer_canary"], self.calibration, refs["calibration"].sha256, spec,
            )
            self.identity["centered_packer_sha256"] = refs["centered_packer_canary"].sha256
        dataset, alignment = evidence["dataset"], evidence["alignment"]
        self.dataset, self.alignment = dataset, alignment
        self.general_ref = EvidenceRef.model_validate(dataset["general_stream"])
        self.coding_ref = EvidenceRef.model_validate(dataset["related_stream"])
        self.ledger_dataset_sha256 = self.predecessor_dataset_sha256 = refs["dataset"].sha256
        digests = alignment["step_digests"]
        n = len(digests) * 8192
        require(
            dataset["status"] == alignment["status"] == "PASS"
            and dataset["split"] == alignment["split"] == "train"
            and dataset["general_dataset_revision"] == spec.data["dataset_revision"]
            and dataset["behavioral_population_sha256"] == native["population_sha256"]
            and dataset.get("cross_domain_exact_deduplication") == "PASS"
            and dataset.get("behavioral_leakage_screen") == "PASS"
            and self.general_ref.sha256 != self.coding_ref.sha256
            and alignment["dataset_sha256"] == self.ledger_dataset_sha256
            and alignment["model_order"] == list(MODEL_ORDER)
            and alignment["tokenizer_sha256"] == {
                key: spec.settings["sources"][key]["tokenizer_sha256"] for key in MODEL_ORDER
            }
            and alignment["canonical_policy"] == spec.data["canonical_text_policy"]
            and self.steps <= len(digests) <= spec.settings["stages"]["production_steps"]
            and alignment["accepted_anchors"] == n
            and alignment["accepted_by_domain"] == {"general": n - n // 10, "related": n // 10}
            and len(set(digests)) == len(digests)
            and all(re.fullmatch(r"[a-f0-9]{64}", value) for value in digests),
            "Experiment E corpus capacity, split or exact tokenizer alignment is unverified",
        )
        if args.mode == "main" or is_uab_convergence:
            self.prefix_dataset = evidence["pilot_dataset"]
            verify_corpus_extension(
                dataset, alignment, self.prefix_dataset, evidence["pilot_alignment"],
                refs["pilot_dataset"].sha256, spec.settings["stages"]["required_pilot_steps"],
            )
            self.ledger_dataset_sha256 = self.predecessor_dataset_sha256 = refs["pilot_dataset"].sha256
        if is_uab_convergence:
            from aspd.multimodel.v3.experiment_d import verified_checkpoint

            report = evidence["uab_pilot_benchmark"]
            heldout = evidence["uab_pilot_heldout"]
            checkpoint, marker = verified_checkpoint(
                report, steps=BASELINE_STEPS, spec=SimpleNamespace(fingerprint=self.config.fingerprint),
                dataset_sha=refs["pilot_dataset"].sha256,
            )
            require(
                checkpoint.is_relative_to(OUTPUT)
                and marker == self.uab_convergence["pilot_checkpoint_manifest_sha256"]
                and json.loads((checkpoint / "manifest.json").read_bytes()).get("checkpoint_kind") == "MODEL_ONLY"
                and report["git_sha"] == heldout["git_sha"] == self.uab_convergence["replay_git_sha"]
                and report["delta_aspd"] == self.identity
                and str(report["slurm_job_id"]) == str(self.uab_convergence["replay_job"])
                and report["alignment_manifest_sha256"] == refs["pilot_alignment"].sha256
                and heldout["checkpoint_manifest_sha256"] == marker
                and heldout["versus_centered"]["classification"] == "DIVERSITY_RECONSTRUCTION_TRADEOFF",
                "The convergence diagnostic must replay the actual failed-qualification pilot without changing its identity",
            )
            self.uab_replay_checkpoint = checkpoint
            self.uab_pilot_initial_states = report["initial_common_state_by_rank"]
        self.auxk_canary_sha256 = None
        self.predecessor = None
        self.preserve_predecessor = False
        if is_uab_resume:
            self._verify_uab_resume(args, refs, evidence, from_completed=is_uab_100m)
        elif staged:
            require(args.resume_checkpoint is None and "auxk_canary" not in refs,
                    "Staged comparison starts from the common initialization and qualifies its own AuxK")
        elif args.mode == "preflight":
            require(args.resume_checkpoint is None, "Experiment E preflight starts at initialization")
            require("auxk_canary" not in refs, "Experiment E preflight precedes active AuxK qualification")
        else:
            require("auxk_canary" in refs, "Experiment E needs its own active AuxK parity evidence")
            verify_auxk_canary(
                evidence["auxk_canary"], self.calibration, refs["calibration"].sha256, git_sha, arm=self.arm,
            )
            self.auxk_canary_sha256 = refs["auxk_canary"].sha256
            self._verify_previous(args, git_sha, refs, evidence)
        self.storage = {
            "one_full_checkpoint_estimate_bytes": spec.storage_plan(
                steps=self.steps, used=0, filesystem_free=0, quota_free=0,
                single_anchor_btree=self.single_anchor_btree,
                compressed_payload_bytes=self.compressed_checkpoint_payload_bytes,
                model_only=self.model_only_checkpoint,
                model_only_payload_bytes=self.model_only_payload_bytes,
                full_payload_bytes=self.full_payload_bytes,
                single_terminal_checkpoint=self.single_terminal_checkpoint,
            )["checkpoint_slot_bytes"],
        }

    def _verify_uab_resume(self, args, refs, evidence, *, from_completed):
        plan = self.uab_resume
        report = evidence["uab_resume_report"]
        source = Path(report["checkpoint_path"])
        expected_path = OUTPUT / f"job_{plan['source_job']}_pilot/checkpoints/step-{plan['source_step']:09d}"
        require(
            plan["experiment"] == FAMILY and plan["arm"] == UAB_ARM
            and plan["target_step"] == self.steps and plan["target_exposures"] == self.steps * 8192
            and refs["uab_resume_report"].sha256 == plan["source_report_sha256"]
            and source == args.resume_checkpoint == expected_path
            and report["accepted_exposures"] == plan["source_exposures"] == plan["source_step"] * 8192
            and report["optimizer_steps"] == plan["source_step"]
            and report["delta_aspd"] == self.identity and report["git_sha"] == plan["source_git_sha"]
            and str(report["slurm_job_id"]) == str(plan["source_job"])
            and report["dataset_manifest_sha256"] == refs["dataset"].sha256
            and report["alignment_manifest_sha256"] == refs["alignment"].sha256
            and report["experiment_c_final_accounting"]["repeated_exposures"] == 0,
            "UAB resume source differs from its reviewed checkpoint and experiment identity",
        )
        manifest_path = source / "manifest.json"
        manifest_sha = sha256(manifest_path)
        manifest = json.loads(manifest_path.read_bytes())
        require(
            plan["source_checkpoint_manifest_sha256"] == manifest_sha
            == json.loads((source / "COMPLETE").read_bytes())["manifest_sha256"]
            and manifest["status"] == "COMPLETE" and manifest["step"] == plan["source_step"]
            and manifest.get("checkpoint_kind") != "MODEL_ONLY"
            and manifest["dataset_manifest_sha256"] == refs["dataset"].sha256
            and manifest["config_fingerprint"] == self.config.fingerprint(),
            "UAB resume requires its exact full recovery checkpoint",
        )
        if from_completed:
            heldout = evidence["uab_resume_heldout"]
            require(
                plan["source_step"] == 6104 and plan["monitoring"] == "standard_health_pause"
                and report["status"] == "PASS" and report["pending_review"] is None
                and report["checkpoint_manifest"] == manifest
                and refs["uab_resume_heldout"].sha256 == plan["source_heldout_sha256"]
                and heldout["status"] == "PASS" and heldout["dictionary_health"]["passed"]
                and heldout["checkpoint_manifest_sha256"] == manifest_sha
                and heldout["git_sha"] == report["git_sha"] and heldout["arm"] == self.arm
                and heldout["optimizer_steps"] == plan["source_step"]
                and heldout["population_sha256"] == refs["staged_population"].sha256,
                "100M continuation requires the measured and qualified UAB 50M checkpoint",
            )
        else:
            require(
                report["recovery_checkpoint"]["manifest_sha256"] == manifest_sha
                and report["status"] == "PAUSED_HEALTH_REVIEW"
                and report["pending_review"]["reasons"] == ["HEALTH"]
                and report["pending_review"]["accepted_exposures"] == report["accepted_exposures"]
                and plan["monitoring"] == "record_sustained_reconstruction_alerts_through_bound",
                "The 50M resume requires its original documented reconstruction pause",
            )
        for name, filename in (
            ("auxk", "staged-auxk-canary.json"), ("transition", "uab-transition.json"),
            ("replay", "uab-pilot-replay.json"),
        ):
            ref = refs[f"uab_resume_{name}"]
            require(
                ref.sha256 == plan[f"{name}_sha256"] and evidence[f"uab_resume_{name}"]["status"] == "PASS",
                f"UAB resume provenance changed: {name}",
            )
            self.uab_resume_artifacts[filename] = ref.path
        self.uab_resume_runtime = report["runtime"]
        self.uab_resume_pending_review = report["pending_review"]
        self.predecessor_dataset_sha256 = refs["dataset"].sha256
        self.predecessor = (source, manifest_sha)
        self.preserve_predecessor = True

    def _verify_previous(self, args, git_sha, refs, evidence):
        from aspd.multimodel.v3.experiment_d import verified_checkpoint

        is_pilot = args.mode == "pilot"
        expected_steps = PREFLIGHT_STEPS if is_pilot else self.spec.settings["stages"]["required_pilot_steps"]
        report = evidence["predecessor"]
        resuming_main = not is_pilot and report["mode"] == "main"
        if resuming_main:
            expected_steps = report["optimizer_steps"]
            require(
                self.spec.settings["stages"]["required_pilot_steps"] < expected_steps < self.steps,
                "Experiment E main resume requires an earlier complete production step",
            )
            self.predecessor_dataset_sha256 = refs["dataset"].sha256
        previous_alignment = refs["alignment"] if is_pilot or resuming_main else refs["pilot_alignment"]
        require(
            report["mode"] == ("preflight" if is_pilot else "main" if resuming_main else "pilot")
            and report["delta_aspd"] == self.identity
            and report["alignment_manifest_sha256"] == previous_alignment.sha256,
            "Experiment E predecessor must use the same trainer, corpus and delta contract",
        )
        checkpoint, manifest_sha = verified_checkpoint(
            report, steps=expected_steps, spec=SimpleNamespace(fingerprint=self.config.fingerprint),
            dataset_sha=self.predecessor_dataset_sha256,
        )
        require(
            args.resume_checkpoint == checkpoint and checkpoint.is_relative_to(OUTPUT)
            and matches_training_checkpoint(report, manifest_sha, git_sha),
            "Experiment E must resume exactly from the qualified predecessor",
        )
        if is_pilot:
            validate_preflight_report(report)
            auxk = evidence["auxk_canary"]
            require(
                auxk["checkpoint_manifest_sha256"] == manifest_sha
                and auxk["dataset_manifest_sha256"] == report["dataset_manifest_sha256"]
                and auxk["alignment_manifest_sha256"] == report["alignment_manifest_sha256"],
                "Experiment E AuxK canary must qualify the actual pilot predecessor",
            )
        else:
            heldout = evidence["pilot_heldout"]
            require(
                report.get("experiment_c_auxk_canary_sha256") == self.auxk_canary_sha256
                and heldout.get("auxk_canary_sha256") == self.auxk_canary_sha256,
                "Experiment E production and held-out evaluation must use the qualified AuxK canary",
            )
            if resuming_main:
                require(
                    report.get("experiment_e_pilot_heldout_sha256") == refs["pilot_heldout"].sha256,
                    "Experiment E continuation must retain the qualified initial pilot",
                )
            else:
                require(
                    heldout["checkpoint_manifest_sha256"] == manifest_sha,
                    "Experiment E held-out qualification does not match the pilot checkpoint",
                )
            self.pilot_heldout_sha256 = refs["pilot_heldout"].sha256
            limits = self.spec.monitoring
            banks = heldout["banks"]
            require(
                heldout["status"] == "PASS" and heldout["split"] == "validation" and heldout["pool_count"] >= 4
                and heldout["domains"] == ["general", "related"] and set(banks) == set(SITES)
                and all(
                    row["median_effective_dictionary_size"] >= limits["minimum_effective_dictionary_size"]
                    and row["top_1_firing_share"] <= limits["maximum_top_1_percent_share"]
                    and row["top_10_firing_share"] <= limits["maximum_top_10_percent_share"]
                    and 0 <= row["activation_fvu"] <= limits["maximum_activation_fvu"]
                    and 0 <= row["internal_fvu"] <= limits["maximum_internal_fvu"]
                    and math.isfinite(row["delta_error"])
                    for row in banks.values()
                ),
                "Experiment E main requires held-out pilot health and finite delta reconstruction",
            )
        self.predecessor = (checkpoint, manifest_sha)

    def layouts(self):
        return self.spec.registry

    def load_sources(self, rank, registry, device):
        return load_sources(self.spec, self.assets, rank, registry, device)

    def mixed_stream(self, run_dir, registry, tokenizers):
        return manifest_mixed_stream(
            self.spec, run_dir, self.general_ref, self.coding_ref, tokenizers,
            {key: registry[key].tokenizer_revision for key in MODEL_ORDER},
            alignment_order=MODEL_ORDER, related_dataset_id="experiment-e-benign-coding",
            prefix_dataset=self.prefix_dataset,
        )

    def verify_order(self, step, anchor_ids):
        require(
            0 < step <= self.steps and ordered_anchor_sha256(anchor_ids) == self.alignment["step_digests"][step - 1],
            f"Experiment E canonical ordered anchors changed at step {step}",
        )

    def verify_initial_storage(self):
        used, free, quota = project_storage(self.spec.runtime["project_storage_roots"])
        credit = existing_recovery_checkpoint_bytes(self.spec, self.predecessor[0]) if self.predecessor else 0
        return self.spec.storage_plan(
            steps=self.steps, used=used, filesystem_free=free, quota_free=quota, existing_recovery_bytes=credit,
            single_anchor_btree=self.single_anchor_btree,
            compressed_payload_bytes=self.compressed_checkpoint_payload_bytes,
            model_only=self.model_only_checkpoint,
            model_only_payload_bytes=self.model_only_payload_bytes,
            full_payload_bytes=self.full_payload_bytes,
            single_terminal_checkpoint=self.single_terminal_checkpoint,
        )

    def storage_ready(self, next_checkpoint_bytes):
        used, free, quota = project_storage(self.spec.runtime["project_storage_roots"])
        limits = self.spec.settings["runtime"]
        projected = used + next_checkpoint_bytes
        return {
            "ready": (
                projected <= limits["project_storage_ceiling_bytes"]
                and free - next_checkpoint_bytes >= limits["physical_storage_reserve_bytes"]
                and quota - next_checkpoint_bytes >= limits["project_quota_reserve_bytes"]
            ),
            "project_used_bytes": used, "next_checkpoint_bytes": next_checkpoint_bytes,
            "project_peak_bytes": projected,
        }


def load_sources(spec, assets, rank, registry, device):
    from safetensors import safe_open
    from transformers import AutoTokenizer, __version__

    from aspd.multimodel.cli.gemma4_em_preflight import load_experiment_assets, load_native
    from aspd.multimodel.v3.gemma4_em import (
        adapter_scale,
        kv_sources,
        merge_text_lora,
        validate_live_layout,
    )

    settings = spec.settings
    require(__version__ == settings["runtime"]["transformers"], "Wrong Transformers runtime")
    raw, adapter, inventory, path = load_experiment_assets(assets, settings)
    role = MODEL_ORDER[rank]
    model = load_native(assets, settings, raw, inventory, str(device))
    if role == "target":
        with safe_open(path, framework="pt", device=str(device)) as tensors:
            pairs = {
                key: tuple(tensors.get_tensor(names[side]).float() for side in ("A", "B"))
                for key, names in inventory.active.items()
            }
        merge_text_lora(model, pairs, adapter_scale(adapter)[1])
    validate_live_layout(model, registry[role], kv_sources(raw["text_config"]))
    tokenizers = {
        key: AutoTokenizer.from_pretrained(assets / directory, local_files_only=True)
        for key, directory in (("reference", "base"), ("target", "adapter"))
        if rank == 0 or key == role
    }
    return role, tokenizers[role], SimpleNamespace(forward_model=model), tokenizers if rank == 0 else None
