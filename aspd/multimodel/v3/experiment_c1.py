"""Matched two-arm Experiment C.1, using one measured four-tokenizer anchor order."""

from __future__ import annotations

import hashlib
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import yaml
from huggingface_hub import try_to_load_from_cache

from aspd.multimodel.v3.alignment import align_canonical_text
from aspd.multimodel.v3.experiment_c import ExperimentC, digest, sha256
from aspd.multimodel.v3.experiment_c_admission import EvidenceRef
from aspd.multimodel.v3.experiment_c_data import related_count
from aspd.multimodel.v3.experiment_c_training import TrainingBridge, manifest_mixed_stream, read
from aspd.multimodel.v3.gate_collapse_recovery_config import load_gate_collapse_recovery_config
from aspd.multimodel.v3.model_owned import model_owned_parameter_counts
from aspd.multimodel.v3.models import load_frozen_v3_model, load_v3_tokenizer
from aspd.multimodel.v3.olmo2 import (
    load_frozen_olmo,
    load_olmo_tokenizer,
    normalize_config,
    olmo_layout,
)
from aspd.multimodel.v3.registry import build_model_registry_2b

FAMILY = "aspd_v31_experiment_c1_matched_sources"
# These are the exact successful measurements from the pre-fix commit. They
# remain valid because the corpus, pool hashes and AuxK implementation are unchanged.
CERTIFIED_RECEIPTS = (
    "ff2a8c78f3691e8ca688e3e355c482d4bad194aa",
    "9c60bb1497cb784d030da7a887054306cd64c901203e46e862801a8d32f9ebbb",
    "50de8fd66d7de32026cd6edcb39255e25459127b6a5687be169df10b6e98b1e4",
)
ARMS = {"C1-A": ("gemma", "smol"), "C1-B": ("reference", "milsub")}
ORDER = ARMS["C1-A"] + ARMS["C1-B"]
STEPS = 1221
POOL_SIZE = 2048
POOLS = 4 * STEPS
EXPOSURES = POOL_SIZE * POOLS
GIB = 1024**3
SAFETY_BYTES = 16 * GIB
LIVE_LEDGER_BYTES = 110 * EXPOSURES + 512 * 1024**2
CAPACITY = {"general": EXPOSURES - EXPOSURES // 10, "related": EXPOSURES // 10}
CAPTURE = {"pre": "self_attn.q_proj", "mid": "mlp.gate_proj", "output_projection_bank": "pre"}
A_WEIGHTS = {
    "gemma": {
        "model-00001-of-00002.safetensors": "532d792c9178805064170a3ec485b7dedbfccc6fd297b92c31a6091b6c7e41bf",
        "model-00002-of-00002.safetensors": "6d6d9ce84db398fb6e0191f91542e5da0a73da2cb695e172a24edc2146dc8d20",
    },
    "smol": {
        "model.safetensors": "f55217be716b6a997b97b9d8d7eb6fad02e00858f5010ec24f64603c3a98a0e8",
    },
}


class MatchedSources:
    def __init__(self, path: Path):
        self.settings = settings = yaml.safe_load(path.read_text())
        if (
            settings["schema_version"] != 1
            or settings["experiment_family"] != FAMILY
            or {k: tuple(v) for k, v in settings["arm_models"].items()} != ARMS
            or settings["capture"] != CAPTURE
            or settings["training"]
            != {
                "steps": STEPS,
                "accepted_anchors": EXPOSURES,
                "start": "fresh",
                "auxk_backend": "dense_fp32_indexed_gradient_support",
            }
        ):
            raise ValueError("invalid C.1 experimental contract")
        base_path = path.with_name("experiment_c_olmo_milsub.yaml")
        control_path = path.with_name("two_model_gate_collapse_zscore_v1.yaml")
        if (
            sha256(base_path) != settings["base_config_sha256"]
            or sha256(control_path) != settings["control_source_config_sha256"]
        ):
            raise ValueError("C.1 reference configuration drift")
        self.base = ExperimentC.load(base_path)
        self.control = load_gate_collapse_recovery_config(control_path)
        self.dataset_ref = EvidenceRef.model_validate(settings["dataset"])
        self.dataset = self.dataset_ref.load()
        if (
            self.dataset.get("status") != "PASS"
            or self.dataset.get("general_dataset_revision") != self.base.data["dataset_revision"]
            or self.dataset.get("deduplication_verified") is not True
            or self.dataset.get("split_leakage_verified") is not True
        ):
            raise ValueError("C.1 requires the screened and split-audited corpus")
        self.snapshots = Path(settings["olmo_snapshots"])
        self.layout_by_model = {
            key: replace(
                layout,
                residual_pre_suffix=CAPTURE["pre"],
                residual_mid_suffix=CAPTURE["mid"],
                output_projection_pre=True,
            )
            for key, layout in build_model_registry_2b(self.control).items()
        }
        self.olmo_configs = {
            model.key: normalize_config(read(self.snapshots / model.key / "config.json"))
            for model in self.base.models
        }
        self.layout_by_model.update(
            {
                model.key: olmo_layout(
                    model.key,
                    model.model_id,
                    model.revision,
                    self.olmo_configs[model.key],
                    self.base.selected_layers,
                )
                for model in self.base.models
            }
        )
        if tuple(self.layout_by_model) != ORDER:
            raise ValueError("C.1 source order changed")

    @property
    def fingerprint(self):
        return digest(self.settings)

    def config_for(self, arm, run_dir=None):
        order = ARMS[arm]
        main = self.base
        runtime = dict(main.runtime)
        runtime["model_only_milestone_steps"] = []
        return SimpleNamespace(
            experiment_family=FAMILY,
            architecture=SimpleNamespace(**(main.architecture | {"model_order": list(order)})),
            optimization=main.optimization,
            objective=main.objective,
            data=SimpleNamespace(
                **(
                    main.data
                    | {
                        "optimizer_steps": STEPS,
                        "planned_accepted_anchor_exposures": EXPOSURES,
                        "target_accepted_anchor_exposures": 10_000_000,
                    }
                )
            ),
            monitoring=SimpleNamespace(
                **(
                    main.monitoring
                    | {
                        "expected_gate_groups": 4,
                        "expected_activation_fvu_metrics": 32,
                        "expected_internal_fvu_metrics": 112,
                        "expected_gradient_reports": 2,
                        "staged_milestone_exposures": [EXPOSURES],
                    }
                )
            ),
            runtime=SimpleNamespace(
                **(
                    runtime
                    | {
                        "output_root": str(self.output_root(arm)),
                        "preflight_evidence": str(run_dir / "preflight_report.json")
                        if run_dir
                        else None,
                    }
                )
            ),
            fingerprint=lambda: digest({"matched_config_sha256": self.fingerprint, "arm": arm}),
            models=[
                SimpleNamespace(key=key, revision=layout.revision, selected_layers=layout.layers)
                for key in order
                for layout in (self.layout_by_model[key],)
            ],
        )

    def output_root(self, arm):
        return Path(self.base.runtime["output_root"]).parent.parent / "experiment-c1-matched" / arm

    def tokenizers(self):
        return {
            key: load_olmo_tokenizer(self.snapshots / key)
            if key in self.olmo_configs
            else load_v3_tokenizer(self.layout_by_model[key], local_files_only=True)
            for key in ORDER
        }

    def verify_weights(self, key):
        if key in self.olmo_configs:
            source = next(model for model in self.base.models if model.key == key)
            source.verify_payload(self.snapshots / key)
            return {source.weight_file: source.weight_sha256}
        layout = self.layout_by_model[key]
        for filename, expected in A_WEIGHTS[key].items():
            path = try_to_load_from_cache(layout.model_id, filename, revision=layout.revision)
            if not isinstance(path, str) or sha256(Path(path)) != expected:
                raise ValueError(f"C.1 source digest mismatch for {key}/{filename}")
        return A_WEIGHTS[key]

    def common_stream(self, run_dir, tokenizers):
        return manifest_mixed_stream(
            self.base,
            run_dir,
            EvidenceRef.model_validate(self.dataset["general_stream"]),
            EvidenceRef.model_validate(self.dataset["related_stream"]),
            tokenizers,
            {key: self.layout_by_model[key].tokenizer_revision for key in ORDER},
            alignment_order=ORDER,
        )

    def checkpoint_bytes(self, arm):
        config = self.config_for(arm)
        registry = {key: self.layout_by_model[key] for key in ARMS[arm]}
        counts = model_owned_parameter_counts(config, registry)
        # Include both owner's FP32 parameters and Adam moments, including shared replicas.
        parameters = sum(sum(groups.values()) for groups in counts["per_model"].values())
        return 12 * parameters + LIVE_LEDGER_BYTES + 2 * GIB

    def storage_plan(self, arms=tuple(ARMS), *, ceiling=None):
        roots = self.base.runtime["project_storage_roots"]
        root = Path(roots[0])
        used = int(
            subprocess.check_output(
                ["du", "-x", "-s", "-c", "-B1", *roots],
                text=True,
            )
            .splitlines()[-1]
            .split()[0]
        )
        cap = self.base.runtime["storage_ceiling_bytes"] if ceiling is None else ceiling
        previous, peak = 0, 0
        by_arm = {}
        for arm in arms:
            checkpoint = self.checkpoint_bytes(arm)
            stage = previous + 2 * checkpoint + LIVE_LEDGER_BYTES
            by_arm[arm] = {"checkpoint_bytes": checkpoint, "incremental_peak_bytes": stage}
            peak = max(peak, stage)
            previous += checkpoint + LIVE_LEDGER_BYTES
        additional = peak + SAFETY_BYTES + 8 * GIB
        free_after = shutil.disk_usage(root).free - additional
        return {
            "classification": "allocated_byte_audit_with_conservative_projection",
            "ready": used + additional <= cap
            and free_after >= self.base.monitoring["storage_reserve_bytes"],
            "used_bytes": used,
            "peak_bytes": used + additional,
            "ceiling_bytes": cap,
            "deficit_bytes": max(used + additional - cap, 0),
            "filesystem_free_after_bytes": free_after,
            "by_arm": by_arm,
        }


def tokenizer_identities(spec, tokenizers):
    # Fast tokenizers serialize mutable truncation settings. Apply the same
    # settings at certification and at training admission before hashing.
    align_canonical_text(
        "ASPD exact-prefix tokenizer probe.",
        document_id="tokenizer-identity-probe",
        source_group="engineering",
        tokenizers=tokenizers,
        model_order=ORDER,
        max_length=spec.base.data["sequence_length"],
    )
    return {
        key: {
            "revision": spec.layout_by_model[key].tokenizer_revision,
            "serialization_sha256": hashlib.sha256(
                tokenizers[key].backend_tokenizer.to_str().encode()
            ).hexdigest(),
        }
        for key in ORDER
    }


def match_pool_digest(pool):
    return digest(pool.to_payload())


def certify(spec, git_sha, pool_count=POOLS):
    if not 1 <= pool_count <= POOLS:
        raise ValueError("C.1 canary or complete training certification required")
    tokenizers = spec.tokenizers()
    documents = {}
    pool_digests = []
    with TemporaryDirectory(prefix="aspd-c1-align-") as tmp:
        mixed = spec.common_stream(Path(tmp), tokenizers)
        try:
            for ordinal in range(pool_count):
                pool = mixed.next_pool()
                for observation in pool.source_observations:
                    doc, domain = observation["document_id"], observation["domain"]
                    if documents.setdefault(doc, domain) != domain:
                        raise ValueError("C.1 shared prefix has a cross-domain duplicate")
                pool_digests.append(match_pool_digest(pool))
                if (ordinal + 1) % 512 == 0:
                    print(f"Certified {ordinal + 1}/{pool_count} common pools", flush=True)
            cursors = {
                domain: getattr(mixed, domain).state_dict() | {"pending": None}
                for domain in ("general", "related")
            }
        finally:
            mixed.close()
    return {
        "schema_version": 1,
        "experiment": FAMILY,
        "git_sha": git_sha,
        "configuration_sha256": spec.fingerprint,
        "dataset_sha256": spec.dataset_ref.sha256,
        "status": "PASS" if pool_count == POOLS else "CANARY",
        "tokenizers": tokenizer_identities(spec, tokenizers),
        "pool_count": pool_count,
        "accepted_anchors": {
            "related": pool_count * POOL_SIZE // 10,
            "general": pool_count * POOL_SIZE - pool_count * POOL_SIZE // 10,
        },
        "pool_digests": pool_digests,
        "ordered_pools_sha256": digest(pool_digests),
        "unique_documents": {
            domain: sum(value == domain for value in documents.values())
            for domain in ("general", "related")
        },
        "domain_cursors": cursors,
    }


class ArmStream:
    """Verify each full canonical pool before projecting to the two training owners."""

    def __init__(self, stream, order, pool_digests):
        self.stream = stream
        self.order = order
        self.pool_digests = pool_digests

    def next_pool(self, *, pool_anchors):
        ordinal = self.stream.pool_index
        pool = self.stream.next_pool(pool_anchors=pool_anchors)
        if match_pool_digest(pool) != self.pool_digests[ordinal]:
            raise ValueError(f"C.1 ordered pool {ordinal} differs from the common certificate")
        observed = sum(
            1
            for index in pool.models[ORDER[0]].anchor_document_indices
            if pool.source_observations[index]["domain"] == "related"
        )
        if observed != related_count(ordinal, pool_anchors):
            raise ValueError("C.1 anchor mixture differs from its frozen cumulative schedule")
        return replace(
            pool,
            models={key: pool.models[key] for key in self.order},
            source_observations=tuple(
                {**row, "raw_tokens": {key: row["raw_tokens"][key] for key in self.order}}
                for row in pool.source_observations
            ),
        )

    def close(self):
        self.stream.close()

    def state_dict(self):
        return self.stream.state_dict()

    def load_state_dict(self, state):
        self.stream.load_state_dict(state)

    def recovery_databases(self):
        return self.stream.recovery_databases()


class MatchedTrainingBridge(TrainingBridge):
    """Use the Experiment C checkpoint and monitoring path without reusing its authorization."""

    source_spec = MatchedSources

    def __init__(self, path, args, git_sha):
        if (
            args.mode != "pilot"
            or args.max_steps != STEPS
            or args.skip_checkpoint
            or args.strategy != "model_owned"
            or args.resume_checkpoint is not None
            or args.experiment_c_authorization is not None
            or args.experiment_c_evidence is not None
            or args.experiment_c1_arm not in ARMS
            or not args.experiment_c1_alignment
            or not args.experiment_c1_auxk_receipt
        ):
            raise PermissionError(
                "C.1 needs explicit fresh matched-arm execution at exactly 1,221 steps"
            )
        self.matched = spec = self.source_spec(path)
        self.arm = args.experiment_c1_arm
        self.order = ARMS[self.arm]
        self.alignment = EvidenceRef.model_validate(
            {
                "path": args.experiment_c1_alignment[0],
                "sha256": args.experiment_c1_alignment[1],
            }
        ).load()
        self.pool_digests = self.alignment["pool_digests"]
        measurement_commit = self.alignment["git_sha"]
        receipt_identity = (
            measurement_commit,
            args.experiment_c1_alignment[1],
            args.experiment_c1_auxk_receipt[1],
        )
        if measurement_commit != git_sha and receipt_identity != CERTIFIED_RECEIPTS:
            raise PermissionError("C.1 receipts must come from this commit or the pinned measurements")
        expected = {
            "status": "PASS",
            "experiment": FAMILY,
            "configuration_sha256": spec.fingerprint,
            "dataset_sha256": spec.dataset_ref.sha256,
            "ordered_pools_sha256": digest(self.pool_digests),
            "pool_count": POOLS,
            "accepted_anchors": CAPACITY,
        }
        if len(self.pool_digests) != POOLS or any(
            self.alignment.get(key) != value for key, value in expected.items()
        ):
            raise PermissionError("C.1 four-tokenizer training alignment was not qualified")
        receipt = EvidenceRef.model_validate(
            {
                "path": args.experiment_c1_auxk_receipt[0],
                "sha256": args.experiment_c1_auxk_receipt[1],
            }
        )
        validate_auxk_receipt(receipt.load(), measurement_commit)
        self.auxk_canary_sha256 = receipt.sha256
        self.config = spec.config_for(self.arm, args.run_dir)
        self.spec = spec.base
        self.dataset = spec.dataset
        self.evidence = {
            "dataset": {"sha256": spec.dataset_ref.sha256},
            "alignment": {"sha256": args.experiment_c1_alignment[1]},
        }
        self.ledger_dataset_sha256 = self.predecessor_dataset_sha256 = spec.dataset_ref.sha256
        self.prefix_dataset = self.predecessor = None
        self.output_root = spec.output_root(self.arm)
        if (
            args.run_dir.parent.resolve() != self.output_root.resolve()
            or not args.run_dir.name.startswith("job_")
            or args.run_dir.exists()
        ):
            raise PermissionError("C.1 must start in a new arm-specific job namespace")
        ceiling = args.experiment_c1_storage_ceiling
        if ceiling is None:
            ceiling = self.spec.runtime["storage_ceiling_bytes"]
        if ceiling < self.spec.runtime["storage_ceiling_bytes"]:
            raise PermissionError("invalid C.1 storage contract")
        self.storage = {
            "project_root": self.spec.runtime["project_storage_roots"][0],
            "project_ceiling_bytes": ceiling,
            "one_full_checkpoint_estimate_bytes": spec.checkpoint_bytes(self.arm),
        }

    def verify_initial_storage(self):
        return self.matched.storage_plan((self.arm,), ceiling=self.storage["project_ceiling_bytes"])

    def layouts(self):
        return {key: self.matched.layout_by_model[key] for key in self.order}

    def load_sources(self, rank, registry, device):
        spec = self.matched
        key = self.order[rank]
        weights = spec.verify_weights(key)
        tokenizer = (
            load_olmo_tokenizer(spec.snapshots / key)
            if key in spec.olmo_configs
            else load_v3_tokenizer(registry[key], local_files_only=True)
        )
        alignment = spec.tokenizers() if rank == 0 else None
        if (
            alignment is not None
            and tokenizer_identities(spec, alignment) != self.alignment["tokenizers"]
        ):
            raise PermissionError("C.1 loaded tokenizer serializations differ from the certificate")
        if key in spec.olmo_configs:
            native = load_frozen_olmo(
                spec.snapshots / key, registry[key], spec.olmo_configs[key], device=str(device)
            )
        else:
            native = load_frozen_v3_model(
                registry[key], device, local_files_only=True
            ).forward_model
        return (
            key,
            tokenizer,
            SimpleNamespace(forward_model=native, weight_sha256=weights),
            alignment,
        )

    def mixed_stream(self, run_dir, registry, tokenizers):
        return ArmStream(
            self.matched.common_stream(run_dir, tokenizers), self.order, self.pool_digests
        )


def validate_auxk_receipt(receipt, git_sha):
    if receipt.get("git_sha") != git_sha or set(receipt.get("widths", {})) != {"2048", "2304"}:
        raise PermissionError("C.1 requires both decoder-shape B200 canaries")
    for width, report_ref in receipt["widths"].items():
        report = EvidenceRef.model_validate(report_ref).load()
        if (
            report.get("classification") != "synthetic_auxk_forward_backward"
            or report.get("passes_relative_l2_1e-5") is not True
            or "B200" not in report.get("device", "")
            or report.get("decoder_width") != int(width)
            or report.get("anchors") != POOL_SIZE
            or report.get("features") != 8192
            or report.get("dead_features") != 2719
            or any(
                not 0 <= report["parity"][name]["relative_l2_difference"] <= 1e-5
                for name in ("loss", "score_gradient", "decoder_gradient")
            )
        ):
            raise PermissionError(f"C.1 FP32 AuxK canary failed for width {width}")
