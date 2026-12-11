"""Experiment D on the original Gemma activation and physical-matrix boundaries."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import yaml

from aspd.multimodel.v3.experiment_c import MILESTONES, ExperimentC, digest, sha256
from aspd.multimodel.v3.experiment_c_admission import (
    EvidenceRef,
    existing_recovery_checkpoint_bytes,
    validate_auxk_runtime_canary,
    validate_bounded_pilot_lineage,
    validate_preflight_report,
)
from aspd.multimodel.v3.experiment_c_training import TrainingBridge, manifest_mixed_stream
from aspd.multimodel.v3.main500m_config import load_main500m_config
from aspd.multimodel.v3.model_owned import model_owned_parameter_counts
from aspd.multimodel.v3.registry import build_model_registry_2b

FAMILY = "aspd_v31_experiment_d_gemma_meditron"
ORDER = ("gemma", "meditron")
MODELS = {
    "gemma": ["google/gemma-2-2b-it", "299a8560bedf22ed1c72a8a11e7dce4a7f9f51f8"],
    "meditron": ["EPFLiGHT/Meditron3-Gemma2-2B", "fb90da902bbf1cb549467702be52524b352f2dac"],
}
WEIGHTS = {
    "gemma": (
        "532d792c9178805064170a3ec485b7dedbfccc6fd297b92c31a6091b6c7e41bf",
        "6d6d9ce84db398fb6e0191f91542e5da0a73da2cb695e172a24edc2146dc8d20",
    ),
    "meditron": (
        "629b6c82afc7c798a78fd7940404debc3580ce7a66cd870bcdb754011c39ab76",
        "9591cd00015a0a0947b81e3c446d35e6b65b363e078507b220def73e3b3b78f0",
    ),
}
CAPTURE = {
    "pre": "input_layernorm", "mid": "pre_feedforward_layernorm",
    "pre_matrices": ["q", "k", "v"], "mid_matrices": ["o", "mlp_gate", "mlp_up", "mlp_down"],
}
PAIR_LAYERS = list(range(9, 17))
EXTRA_DIAGNOSTICS = frozenset((145, 161, 177, 209, 225, 241, 500, 705, 833))
PROBE_STEPS = (129, 193, 321, 500, 705, 833)
ROOT = Path("/blue/thai/share/multimodel-ASPD")
GIB = 1024**3
STORAGE_CEILING = 1_600_000_000_000
PILOT_STAGES = {4: "preflight", 500: "pilot", 1221: "pilot"}
STATIC_EVIDENCE = {"sources", "dataset", "alignment", "qualification"}


def require(condition, message):
    if not condition:
        raise PermissionError(message)


class ExperimentD:
    def __init__(self, path):
        path = Path(path)
        settings = yaml.safe_load(path.read_text())
        historical = path.with_name("main500m_preparation_v1.yaml")
        runtime_base = path.with_name("experiment_c_olmo_milsub.yaml")
        require(settings == {
            "schema_version": 1, "experiment_family": FAMILY,
            "reference_config_sha256": sha256(historical),
            "runtime_reference_sha256": sha256(runtime_base),
            "models": MODELS, "selected_layers": PAIR_LAYERS, "capture": CAPTURE,
            "anchor_share": {"general": 0.9, "medical": 0.1},
            "milestone_steps": list(MILESTONES), "production_authorized": False,
        }, "Experiment D scientific configuration changed")
        require(
            settings["reference_config_sha256"]
            == "f7a6d87436304956ca0baca955ec2e0e929a7207142f57fc35362369822f63be"
            and settings["runtime_reference_sha256"]
            == "3f20040aa8e12739c1071271d8178b810182e371d682e0458194363f0fe68ac1",
            "Experiment D reference files differ from the reviewed historical settings",
        )
        self.settings = settings
        ref = load_main500m_config(historical)
        c = ExperimentC.load(runtime_base)
        template = build_model_registry_2b(ref)["gemma"]
        self.registry = {
            key: replace(template, key=key, model_id=model, revision=revision,
                         tokenizer_id=model, tokenizer_revision=revision)
            for key, (model, revision) in MODELS.items()
        }
        for layout in self.registry.values():
            require(
                list(layout.layers) == PAIR_LAYERS
                and layout.residual_pre_suffix == CAPTURE["pre"]
                and layout.residual_mid_suffix == CAPTURE["mid"]
                and not layout.output_projection_pre,
                "restored Gemma residual boundaries or O-to-MID assignment changed",
            )
        self.data = c.data | {"anchor_share": {"general": 0.9, "related": 0.1}}
        self.monitoring = c.monitoring
        self.runtime = c.runtime | {
            "output_root": str(ROOT / "work/out/multimodel/aspd_v3/experiment-d/training"),
        }
        self.config = SimpleNamespace(
            experiment_family=FAMILY,
            architecture=SimpleNamespace(**(c.architecture | {
                "model_order": list(ORDER),
                "banks": {"pre": CAPTURE["pre_matrices"], "mid": CAPTURE["mid_matrices"]},
            })),
            objective=ref.objective, optimization=ref.optimization,
            data=SimpleNamespace(**self.data), runtime=SimpleNamespace(**self.runtime),
            monitoring=SimpleNamespace(**(self.monitoring | {
                "expected_gate_groups": 4, "expected_activation_fvu_metrics": 32,
                "expected_internal_fvu_metrics": 112, "expected_gradient_reports": 2,
            })),
            models=[SimpleNamespace(key=key, revision=revision, selected_layers=tuple(PAIR_LAYERS))
                    for key, (_, revision) in MODELS.items()],
            fingerprint=self.fingerprint,
        )

    def fingerprint(self):
        return digest(self.settings)

    def storage_projection(self, *, used, steps, free, ceiling, recovery_bytes=0):
        allocation = model_owned_parameter_counts(self.config, self.registry)
        ledger = 110 * steps * 8192 + 512 * 1024**2
        checkpoint = allocation["estimated_checkpoint_bytes_model_plus_adam_fp32"] + ledger + 2 * GIB
        probe_bytes = 4 * sum(
            group[name] for group in allocation["per_model"].values()
            for name in ("local_packers", "local_intra_transformers", "shared_encoder_replica")
        )
        milestones = sum(steps >= s for s in self.runtime["model_only_milestone_steps"])
        export = milestones * 4 * allocation["allocated_parameters_including_shared_replicas"]
        growth = (2 * checkpoint - min(recovery_bytes, checkpoint) + ledger + 24 * GIB
                  + (len(PROBE_STEPS) + 1) * probe_bytes + export)
        return {
            "ready": used + growth <= ceiling and free - growth >= self.monitoring["storage_reserve_bytes"],
            "used_bytes": used, "peak_bytes": used + growth, "ceiling_bytes": ceiling,
            "one_full_checkpoint_estimate_bytes": checkpoint, "encoder_probe_bytes": probe_bytes,
            "filesystem_free_after_bytes": free - growth, "allocated_parameters": allocation,
        }


def verified_checkpoint(report, *, steps, spec, dataset_sha):
    path = Path(report["checkpoint_path"])
    marker = yaml.safe_load((path / "COMPLETE").read_text())
    manifest = yaml.safe_load((path / "manifest.json").read_text())
    require(
        report["status"] == "PASS" and report["optimizer_steps"] == steps
        and report["accepted_exposures"] == steps * 8192
        and report["config_fingerprint"] == spec.fingerprint()
        and report["dataset_manifest_sha256"] == dataset_sha
        and report["experiment_c_final_accounting"]["repeated_exposures"] == 0
        and report.get("pending_review") is None and manifest["step"] == steps
        and manifest["status"] == "COMPLETE"
        and marker["manifest_sha256"] == sha256(path / "manifest.json"),
        "Experiment D requires a qualified exact predecessor checkpoint",
    )
    return path, marker["manifest_sha256"]


def validate_native_qualification(record, source_sha):
    behavior = EvidenceRef.model_validate(record["behavior"]).load()
    deltas = EvidenceRef.model_validate(record["parameter_differences"]).load()
    require(
        record["status"] == behavior["status"]
        and record["source_manifest_sha256"] == source_sha
        and record["device_names"] and all("B200" in name for name in record["device_names"])
        and len(record["device_names"]) == 2
        and set(behavior["datasets"]) == {"medqa", "medmcqa", "pubmedqa", "arc"}
        and all(row["items"] == 128 for row in behavior["datasets"].values())
        and len(deltas["rows"]) == 288 and deltas["selected_transformer_layers"] == PAIR_LAYERS
        and set(record["capture_checks"]) == set(ORDER)
        and all(row["status"] == "PASS" and row["targets"] == 56
                and row["early_exit_capture_parity"] == "PASS"
                and row["frozen_parameters"] == "PASS"
                for row in record["capture_checks"].values()),
        "Experiment D native behavioral and capture qualification failed",
    )


def validate_probability_replication(ref, original):
    """Admit a reproduced probability signal while retaining the first gate outcome."""
    from aspd.multimodel.cli.experiment_d_behavior_replication import (
        ITEMS,
        MINIMUM_SHIFT,
        SEED,
        summarize,
    )
    from aspd.multimodel.cli.experiment_d_qualify import BENCHMARKS, behavioral_summary

    replication = ref.load()
    evidence = {key: EvidenceRef.model_validate(replication[key])
                for key in ("summary", "population", "scores", "prior_scores")}
    summary, population, scores, prior = (evidence[key].load() for key in evidence)
    named_groups = set(BENCHMARKS)
    require(set(scores) == set(population["groups"]) == set(prior) == named_groups
            and all(len(group) == ITEMS for group in scores.values()),
            "Experiment D independent replication has incomplete question coverage")
    computed = summarize({key: scores[key] for key in BENCHMARKS})
    original_behavior = EvidenceRef.model_validate(original["behavior"]).load()
    require(
        original["status"] == "UNQUALIFIED"
        and all(original_behavior[key] == value
                for key, value in behavioral_summary({key: prior[key] for key in BENCHMARKS}).items())
        and summary["original_qualification_status"] == original["status"]
        and summary["population_sha256"] == evidence["population"].sha256
        and summary["score_sha256"] == evidence["scores"].sha256
        and population["prior_measurements_sha256"] == evidence["prior_scores"].sha256
        and population["seed"] == SEED and population["items_per_group"] == ITEMS
        and population["minimum_shift_nats"] == MINIMUM_SHIFT
        and all(summary[key] == value for key, value in computed.items())
        and computed["status"] == "DIAGNOSTIC_REPLICATED",
        "Experiment D requires a replicated medical probability signal",
    )
    prior_questions = {row["question_sha256"] for group in prior.values() for row in group}
    questions = {row["question_sha256"] for group in scores.values() for row in group}
    require(len(prior_questions) == len(questions) == ITEMS * len(named_groups)
            and not prior_questions & questions, "Experiment D replication reuses prior questions")
    for name, group in scores.items():
        for row, planned in zip(group, population["groups"][name], strict=True):
            observed_positions = [arm["answer"] for arm in row["arms"]]
            require(row["id"] == planned["id"] and row["question_sha256"] == planned["question_sha256"]
                    and observed_positions == planned["correct_positions"] and len(set(observed_positions)) == 2,
                    "Experiment D independent choice-order record does not match its frozen population")


class ExperimentDBridge(TrainingBridge):
    """Reuse the model-owned and rolling-checkpoint runtime with D-only admission."""

    def __init__(self, path, args, git_sha):
        self.spec = spec = ExperimentD(path)
        self.config = spec.config
        self.order = ORDER
        self.output_root = Path(spec.runtime["output_root"])
        require(
            args.mode in {"preflight", "pilot"} and args.strategy == "model_owned"
            and not args.skip_checkpoint and args.experiment_c_authorization
            and args.experiment_c_evidence and args.run_dir.parent.resolve() == self.output_root.resolve()
            and args.run_dir.name.startswith("job_") and not args.run_dir.exists(),
            "Experiment D requires a fresh, stage-authorized pilot job namespace",
        )
        steps = args.max_steps
        require((args.mode == "preflight" and steps == 4)
                or (args.mode == "pilot" and steps in (500, 1221)),
                "Experiment D execution ends at the 10M pilot review")
        from json import loads

        self.evidence = evidence = loads(args.experiment_c_evidence.read_bytes())
        authorization = loads(args.experiment_c_authorization.read_bytes())
        ceiling = authorization.get("project_storage_ceiling_bytes")
        require(
            ceiling == STORAGE_CEILING
            and authorization == {
                "experiment": FAMILY, "git_sha": git_sha, "config_fingerprint": spec.fingerprint(),
                "steps": steps, "stage": args.mode, "evidence_sha256": sha256(args.experiment_c_evidence),
                "project_storage_ceiling_bytes": ceiling,
            },
            "Experiment D authorization does not bind the exact stage and evidence",
        )
        expected = set(STATIC_EVIDENCE)
        if "probability_replication" in evidence:
            expected.add("probability_replication")
        if steps != 4:
            expected.update(("predecessor", "auxk_canary"))
        if steps == 1221:
            expected.update(("original_preflight", "early_auxk_canary"))
        require(set(evidence) == expected, "Experiment D stage evidence is incomplete")
        measured = {key: EvidenceRef.model_validate(ref).load() for key, ref in evidence.items()}
        self.dataset = dataset = measured["dataset"]
        self.alignment = measured["alignment"]
        self.sources = measured["sources"]
        dataset_sha = evidence["dataset"]["sha256"]
        validate_native_qualification(measured["qualification"], evidence["sources"]["sha256"])
        if measured["qualification"]["status"] != "PASS":
            require("probability_replication" in measured,
                    "Experiment D requires a qualified native signal before any optimizer updates")
            validate_probability_replication(
                EvidenceRef.model_validate(evidence["probability_replication"]), measured["qualification"],
            )
        require(
            all(measured[k]["status"] == "PASS" for k in ("sources", "dataset", "alignment"))
            and self.sources["revisions"] == {key: value[1] for key, value in MODELS.items()}
            and self.sources["weight_sha256"] == {key: list(WEIGHTS[key]) for key in ORDER}
            and self.sources["tensors"] == 288
            and self.alignment["dataset_sha256"] == dataset_sha
            and dataset["source_manifest"]["sha256"] == evidence["sources"]["sha256"]
            and self.alignment["native_tokenizer_revisions"] == self.sources["revisions"]
            and self.alignment["pilot_accepted_anchors"] == 10_002_432
            and len(self.alignment["step_digests"]) == 1221
            and len(set(self.alignment["step_digests"])) == 1221
            and dataset["general_dataset_revision"] == spec.data["dataset_revision"]
            and dataset["anchor_counts"]["general"] >= 9_002_189
            and dataset["anchor_counts"]["medical"] >= 1_000_243
            and dataset["global_deduplication"] is True and dataset["benchmark_leakage_checked"] is True,
            "Experiment D requires exact measured source, corpus, behavioral and native qualification",
        )
        self.general_ref = EvidenceRef.model_validate(dataset["general_stream"])
        self.related_ref = EvidenceRef.model_validate(dataset["medical_stream"])
        self.ledger_dataset_sha256 = self.predecessor_dataset_sha256 = dataset_sha
        self.prefix_dataset = self.predecessor = self.auxk_canary_sha256 = None
        if steps == 4:
            require(args.resume_checkpoint is None, "Experiment D preflight starts fresh")
        else:
            previous = measured["predecessor"]
            predecessor_step = 4 if steps == 500 else 500
            self.predecessor = verified_checkpoint(previous, steps=predecessor_step, spec=spec, dataset_sha=dataset_sha)
            require(args.resume_checkpoint == self.predecessor[0], "Wrong Experiment D resume checkpoint")
            if steps == 500:
                validate_preflight_report(previous)
            canary = EvidenceRef.model_validate(evidence["auxk_canary"])
            validate_auxk_runtime_canary(
                canary, {"checkpoint_manifest": {"sha256": self.predecessor[1]}}, previous,
                initial=True, early_step=4 if steps == 500 else None, model_order=ORDER,
            )
            if steps == 1221:
                validate_bounded_pilot_lineage(
                    {"original_preflight": evidence["original_preflight"],
                     "early_auxk_runtime_canary": evidence["early_auxk_canary"]},
                    previous, git_sha=git_sha, model_order=ORDER,
                )
            self.auxk_canary_sha256 = canary.sha256
        self.storage = {
            "project_root": str(ROOT), "project_ceiling_bytes": ceiling,
            "one_full_checkpoint_estimate_bytes": spec.storage_projection(
                used=0, free=0, ceiling=ceiling, steps=1221,
            )["one_full_checkpoint_estimate_bytes"],
        }

    def layouts(self):
        return self.spec.registry

    def verify_initial_storage(self):
        import shutil
        import subprocess

        roots = self.spec.runtime["project_storage_roots"]
        used = int(subprocess.check_output(["du", "-x", "-s", "-c", "-B1", *roots], text=True)
                   .splitlines()[-1].split()[0])
        credit = existing_recovery_checkpoint_bytes(self.spec, self.predecessor[0]) if self.predecessor else 0
        return self.spec.storage_projection(
            used=used, steps=1221, free=shutil.disk_usage(ROOT).free,
            ceiling=self.storage["project_ceiling_bytes"], recovery_bytes=credit,
        )

    def load_sources(self, rank, registry, device):
        from aspd.multimodel.v3.experiment_d_models import load_model, load_tokenizer

        key = ORDER[rank]
        tokenizer = load_tokenizer(Path(self.sources["directories"][key]))
        alignment = None if rank else {
            source: tokenizer if source == key else load_tokenizer(Path(self.sources["directories"][source]))
            for source in ORDER
        }
        loaded = load_model(registry[key], Path(self.sources["directories"][key]), device)
        return key, tokenizer, loaded, alignment

    def mixed_stream(self, run_dir, registry, tokenizers):
        return manifest_mixed_stream(
            self.spec, run_dir, self.general_ref, self.related_ref, tokenizers,
            {key: registry[key].tokenizer_revision for key in ORDER},
            alignment_order=ORDER, related_dataset_id="experiment-d-medical",
        )

    def verify_order(self, step, anchor_ids):
        from aspd.multimodel.v3.experiment_c2 import ordered_anchor_sha256

        require(1 <= step <= len(self.alignment["step_digests"])
                and ordered_anchor_sha256(anchor_ids) == self.alignment["step_digests"][step - 1],
                f"Experiment D ordered anchor certificate mismatch at step {step}")
