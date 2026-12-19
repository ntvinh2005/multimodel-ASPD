"""Admit and checkpoint matched Delta-ASPD continuations without changing Experiment D."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path

import torch
import yaml

from aspd.multimodel.v3.delta_aspd import (
    ARMS,
    DELTA_ENERGY_FLOOR,
    DELTA_GRADIENT_FRACTION,
    SITES,
    DeltaOperators,
    Partition,
    calibrated_coefficient,
    select_partition,
)
from aspd.multimodel.v3.experiment_c import sha256
from aspd.multimodel.v3.experiment_c_admission import EvidenceRef
from aspd.multimodel.v3.experiment_d import (
    GIB,
    MODELS,
    ORDER,
    ROOT,
    STORAGE_CEILING,
    WEIGHTS,
    ExperimentD,
    ExperimentDBridge,
    require,
    validate_native_qualification,
    validate_probability_replication,
    verified_checkpoint,
)

FAMILY = "aspd_v31_experiment_d_delta_aspd"
START_STEP = 1221
PREFLIGHT_STEPS = 4
END_STEP = START_STEP + 1221
ROOT_OUTPUT = ROOT / "work/out/multimodel/aspd_v3/experiment-d-delta/training"
ARM_SETTINGS = {
    "DA0": {"delta_loss": "none", "partition": False, "dual_k": False},
    "DA1": {"delta_loss": "full", "partition": False, "dual_k": False},
    "DA2": {"delta_loss": "delta_only", "partition": True, "dual_k": False},
    "DA3": {"delta_loss": "delta_only", "partition": True, "dual_k": True},
}
START_CHECKPOINT_SHA256 = "18e6fdf45899733fe4204d052d7654ccc8bdd250697ec94840dac1aa8dcd3610"


def load_design(path: Path, reference: Path) -> None:
    expected = {
        "schema_version": 1,
        "experiment": FAMILY,
        "reference_config": reference.name,
        "source_step": START_STEP,
        "preflight_additional_steps": PREFLIGHT_STEPS,
        "pilot_additional_steps": END_STEP - START_STEP,
        "delta_gradient_fraction": DELTA_GRADIENT_FRACTION,
        "delta_energy_floor": DELTA_ENERGY_FLOOR,
        "shared_capacity": 6144,
        "delta_capacity": 2048,
        "shared_k": 24,
        "delta_k": 8,
        "calibration_split": "validation",
        "comparison_split": "test",
        "arms": ARM_SETTINGS,
    }
    require(yaml.safe_load(path.read_bytes()) == expected, "Delta-ASPD scientific design changed")


def storage_projection(spec, *, used: int, free: int, steps: int, remaining_arms: int) -> dict:
    """Retain each concluded arm's complete checkpoint, plus a staging slot for the active arm."""
    if not 1 <= remaining_arms <= 4 or not START_STEP < steps <= END_STEP:
        raise ValueError("Invalid Delta-ASPD storage scope")
    base = spec.storage_projection(used=used, free=free, ceiling=STORAGE_CEILING, steps=steps)
    slot = base["one_full_checkpoint_estimate_bytes"]
    ledger = 110 * steps * 8192 + 512 * 1024**2
    # Do not credit the immutable Experiment D checkpoint as a replaceable slot.
    growth = (remaining_arms + 1) * slot + remaining_arms * ledger + 24 * GIB
    reserve = spec.monitoring["storage_reserve_bytes"]
    return {
        "ready": used + growth <= STORAGE_CEILING and free - growth >= reserve,
        "used_bytes": used,
        "physical_free_bytes": free,
        "checkpoint_slot_bytes": slot,
        "project_ceiling_bytes": STORAGE_CEILING,
        "project_peak_bytes": used + growth,
        "project_deficit_bytes": max(0, used + growth - STORAGE_CEILING),
        "filesystem_free_after_bytes": free - growth,
        "filesystem_reserve_bytes": reserve,
        "filesystem_reserve_deficit_bytes": max(0, reserve - (free - growth)),
        "additional_bytes": growth,
        "remaining_arms": remaining_arms,
    }


def verify_calibration(record: dict, spec, base: dict) -> None:
    count = record.get("accepted_anchors")
    energies = record["energies"]
    suffixes = {target.key.split(".", 1)[1] for target in spec.registry["gemma"].targets()}
    require(
        record["status"] == "PASS" and record["scope"] == "delta_aspd_frozen_calibration"
        and record["split"] == "validation" and count == 4096 and len(record["pools"]) == 2
        and record["reference_owner"] == "gemma" and record["frozen_energy_floor"] == DELTA_ENERGY_FLOOR
        and record["config_fingerprint"] == spec.fingerprint()
        and record["checkpoint_manifest_sha256"] == START_CHECKPOINT_SHA256
        and record["dataset_sha256"] == base["pilot_dataset"]["sha256"]
        and record["alignment_sha256"] == base["pilot_alignment"]["sha256"]
        and record["sources_sha256"] == base["sources"]["sha256"]
        and set(energies) == suffixes == set(record["scale_reference_fp64"])
        and all(math.isfinite(value) and value >= 0 for value in energies.values())
        and all(
            math.isclose(energies[suffix], row["energy_sum"] / count, rel_tol=1e-12)
            and 0 <= row["maximum_reference_tolerance_ratio"] <= 1
            for suffix, row in record["scale_reference_fp64"].items()
        ),
        "Delta calibration is missing, incompatible, or numerically unresolved",
    )
    gradients = record["gradients_last_calibration_pool"]
    require(tuple(sorted(gradients)) == ORDER and all(set(rows) == suffixes for rows in gradients.values()),
            "Calibration gradients lack both model owners and all physical targets")
    moments = [row["moments"] for rows in gradients.values() for row in rows.values()]
    internal_sq = sum(row[0] for row in moments)
    delta_sq = sum(row[1] for row in moments)
    coefficient = record["gradient_calibration"]["lambda_delta"]
    require(math.isclose(coefficient, calibrated_coefficient(internal_sq, delta_sq), rel_tol=1e-12),
            "Lambda must be the coefficient frozen by the calibration gradient norms")
    for site in SITES:
        vectors = record["calibration_vectors"][site]
        require(len(vectors["firings"]) == 8192 and list(select_partition(
            vectors["firings"], vectors["contribution_mass"],
        )) == record["delta_indices"][site], "Delta partition is not reproducible from calibration")


class DeltaBridge(ExperimentDBridge):
    """Use the D trainer and existing recovery machinery in a separate execution namespace."""

    def __init__(self, path, args, git_sha):
        self.spec = spec = ExperimentD(path)
        self.config = spec.config
        load_design(args.delta_aspd_design, path)
        self.arm = args.delta_aspd_arm
        self.order = ORDER
        self.main = args.mode == "pilot"
        self.steps = args.max_steps
        self.output_root = ROOT_OUTPUT
        self.config.runtime.model_only_milestone_steps = []
        self.config.runtime.preflight_evidence = str(args.run_dir / "preflight_report.json")
        require(
            (args.mode, self.steps) in (("preflight", START_STEP + PREFLIGHT_STEPS), ("pilot", END_STEP))
            and self.arm in ARMS and args.strategy == "model_owned"
            and not args.skip_checkpoint and args.experiment_c_authorization and args.experiment_c_evidence
            and args.run_dir.parent.resolve() == self.output_root.resolve()
            and args.run_dir.name.startswith(f"job_{self.arm}_") and not args.run_dir.exists(),
            "Delta-ASPD requires a fresh explicitly scoped continuation namespace",
        )
        self.evidence = json.loads(args.experiment_c_evidence.read_bytes())
        authorization = json.loads(args.experiment_c_authorization.read_bytes())
        required = {
            "experiment": FAMILY,
            "git_sha": git_sha,
            "config_fingerprint": spec.fingerprint(),
            "design_sha256": sha256(args.delta_aspd_design),
            "arm": self.arm,
            "stage": args.mode,
            "source_checkpoint_manifest_sha256": START_CHECKPOINT_SHA256,
            "max_steps": self.steps,
            "evidence_sha256": sha256(args.experiment_c_evidence),
            "project_storage_ceiling_bytes": STORAGE_CEILING,
        }
        require(authorization == required, "Delta-ASPD authorization must bind the exact stage and evidence")
        expected = {
            "sources", "dataset", "alignment", "pilot_dataset", "pilot_alignment",
            "pilot_report", "pilot_validation", "qualification", "probability_replication",
            "auxk_canary", "calibration",
        }
        if self.main:
            expected.add("preflight")
        if self.arm in ("DA2", "DA3"):
            expected.update(("matched_da0", "matched_da1"))
        require(set(self.evidence) == expected, "Incomplete Delta-ASPD readiness receipts")
        refs = {key: EvidenceRef.model_validate(ref) for key, ref in self.evidence.items()}
        measured = {key: ref.load() for key, ref in refs.items()}
        self.dataset, self.alignment, self.sources = (
            measured["dataset"], measured["alignment"], measured["sources"]
        )
        self.admit_predecessor(measured, refs, args.resume_checkpoint)
        validate_native_qualification(measured["qualification"], refs["sources"].sha256)
        if measured["qualification"]["status"] != "PASS":
            validate_probability_replication(refs["probability_replication"], measured["qualification"])
        verify_calibration(measured["calibration"], spec, self.evidence)
        self.calibration = measured["calibration"]
        self.auxk_canary_sha256 = refs["auxk_canary"].sha256
        self.identity = {
            "arm": self.arm, "design_sha256": required["design_sha256"],
            "source_checkpoint_manifest_sha256": START_CHECKPOINT_SHA256,
            "calibration_sha256": refs["calibration"].sha256,
            "alignment_sha256": refs["alignment"].sha256,
            "lambda_delta": 0.0 if self.arm == "DA0" else self.calibration["gradient_calibration"]["lambda_delta"],
            "delta_indices": self.calibration["delta_indices"] if ARM_SETTINGS[self.arm]["partition"] else None,
        }
        if self.main:
            preflight = measured["preflight"]
            require(preflight["status"] == "PASS" and preflight["mode"] == "preflight"
                    and preflight["optimizer_steps"] == START_STEP + PREFLIGHT_STEPS
                    and preflight["delta_aspd"] == self.identity
                    and preflight["uninterrupted_vs_resumed_next_update"] == "BITWISE_EXACT"
                    and preflight["checkpoint_parameter_and_adam_restore_probe"] == "PASS"
                    and preflight["dcp_save_reload_resume_update"] == "PASS",
                    "Delta stage requires its own successful same-input exact-resume preflight")
        for arm in ("DA0", "DA1"):
            if f"matched_{arm.lower()}" in measured:
                comparison = measured[f"matched_{arm.lower()}"]
                require(comparison["status"] == "PASS" and comparison["optimizer_steps"] == END_STEP
                        and comparison["delta_aspd"] == self.identity | {
                            "arm": arm, "delta_indices": None,
                            "lambda_delta": 0.0 if arm == "DA0" else self.identity["lambda_delta"],
                        }
                        and comparison["experiment_c_final_accounting"]["repeated_exposures"] == 0,
                        f"{arm} must finish on the exact matched schedule before partitioned arms")
        self.storage = {
            "project_root": str(ROOT), "project_ceiling_bytes": STORAGE_CEILING,
            "one_full_checkpoint_estimate_bytes": storage_projection(
                spec, used=0, free=0, steps=self.steps, remaining_arms=1,
            )["checkpoint_slot_bytes"],
        }

    def admit_predecessor(self, measured, refs, resume):
        from aspd.multimodel.cli.evaluate_experiment_c_pilot import qualify_experiment_d

        pilot = measured["pilot_report"]
        original, original_alignment = measured["pilot_dataset"], measured["pilot_alignment"]
        original_sha = refs["pilot_dataset"].sha256
        dataset, alignment, sources = self.dataset, self.alignment, self.sources
        revisions = {key: value[1] for key, value in MODELS.items()}
        total = END_STEP * 8192
        counts = {"general": total - total // 10, "medical": total // 10}
        self.predecessor = verified_checkpoint(pilot, steps=START_STEP, spec=self.spec, dataset_sha=original_sha)
        require(
            self.predecessor == (resume, START_CHECKPOINT_SHA256)
            and all(row["status"] == "PASS" for row in (sources, dataset, alignment, original, original_alignment))
            and sources["revisions"] == revisions
            and sources["weight_sha256"] == {key: list(WEIGHTS[key]) for key in ORDER}
            and alignment["native_tokenizer_revisions"] == revisions
            and alignment["scope"] == "delta_aspd_20m_alignment"
            and alignment["canonical_policy"] == self.spec.data["canonical_text_policy"]
            and alignment["source_step"] == START_STEP and alignment["endpoint_step"] == END_STEP
            and alignment["dataset_sha256"] == refs["dataset"].sha256
            and alignment["pilot_dataset_sha256"] == original_sha == dataset["base_manifest"]["sha256"]
            and original_alignment["dataset_sha256"] == original_sha
            and alignment["pilot_alignment_sha256"] == refs["pilot_alignment"].sha256
            and alignment["sources_sha256"] == refs["sources"].sha256 == dataset["source_manifest"]["sha256"]
            and dataset["general_dataset_revision"] == self.spec.data["dataset_revision"]
            and dataset["global_deduplication"] and dataset["benchmark_leakage_checked"]
            and alignment["accepted_anchors"] == total and alignment["accepted_domain_counts"] == counts
            and all(dataset["anchor_counts"][domain] >= number for domain, number in counts.items())
            and len(set(alignment["step_digests"])) == len(alignment["step_digests"]) == END_STEP
            and alignment["step_digests"][:START_STEP] == original_alignment["step_digests"],
            "Delta-ASPD requires the immutable D checkpoint and exact unchanged corpus prefix",
        )
        validation = measured["pilot_validation"]
        require(
            validation["status"] == "PASS" and validation["scope"] == "validation_reconstruction_at_10m"
            and validation["optimizer_steps"] == START_STEP and validation["unique_validation_anchors"] == 8192
            and validation["checkpoint_manifest_sha256"] == START_CHECKPOINT_SHA256
            and validation["dataset_manifest_sha256"] == original_sha
            and validation["alignment_manifest_sha256"] == pilot["alignment_manifest_sha256"] == refs["pilot_alignment"].sha256
            and qualify_experiment_d(validation["pools"], self.spec.monitoring)["passed"]
            and measured["auxk_canary"]["status"] == "PASS"
            and pilot["experiment_c_auxk_canary_sha256"] == refs["auxk_canary"].sha256,
            "Starting D checkpoint, independent health, or AuxK evidence did not qualify",
        )
        self.general_ref = EvidenceRef.model_validate(dataset["general_stream"])
        self.related_ref = EvidenceRef.model_validate(dataset["medical_stream"])
        self.prefix_dataset = original | {"related_stream": original["medical_stream"]}
        self.predecessor_dataset_sha256 = self.ledger_dataset_sha256 = original_sha
        self.preserve_predecessor = True

    def verify_initial_storage(self):
        roots = self.spec.runtime["project_storage_roots"]
        used = int(subprocess.check_output(["du", "-x", "-s", "-c", "-B1", *roots], text=True)
                   .splitlines()[-1].split()[0])
        return storage_projection(
            self.spec, used=used, free=shutil.disk_usage(ROOT).free, steps=self.steps,
            remaining_arms=1,
        )


class DeltaTraining:
    def __init__(self, owner, native, bridge: DeltaBridge, device):
        self.owner = owner
        self.identity = bridge.identity
        self.energies = bridge.calibration["energies"]
        self.coefficient = self.identity["lambda_delta"]
        self.operators = (
            DeltaOperators(owner, native, model_order=bridge.order) if self.coefficient else None
        )
        self.partitions = None
        if self.identity["delta_indices"] is not None:
            self.partitions = {
                site: Partition.from_indices(tuple(self.identity["delta_indices"][site]), 8192, device)
                for site in SITES
            }
            for site, partition in self.partitions.items():
                owner.gates[site].install_partition(partition, dual=bridge.arm in {"DA3", "DA3_CENTERED", "DA3_STAGED", "DA3_UAB"})

    def backward(self, capture, binary_support, code, pool_scale):
        if self.operators is None:
            return 0.0
        total = 0.0
        for _name, _site, loss, balance in self.operators.terms(
            capture, binary_support, code, self.energies, self.partitions,
        ):
            if loss.requires_grad:
                (loss * (self.coefficient * pool_scale * balance)).backward()
            total += float(loss.detach()) * balance
        return total

    def checkpoint_state(self) -> dict:
        return {
            "identity": self.identity,
            "thresholds": {
                site: self.owner.gates[site].partition_thresholds.tolist() for site in SITES
            } if self.partitions is not None else {},
        }

    @torch.no_grad()
    def restore(self, state: dict) -> None:
        if state["identity"] != self.identity:
            raise ValueError("Delta-ASPD checkpoint identity changed")
        expected = set(SITES) if self.partitions is not None else set()
        if set(state["thresholds"]) != expected:
            raise ValueError("Delta-ASPD checkpoint thresholds do not match its partition")
        for site, values in state["thresholds"].items():
            threshold = self.owner.gates[site].partition_thresholds
            if len(values) != 2 or any(not math.isfinite(value) or value < 0 for value in values):
                raise ValueError("Invalid saved Delta-ASPD partition thresholds")
            threshold.copy_(threshold.new_tensor(values))
