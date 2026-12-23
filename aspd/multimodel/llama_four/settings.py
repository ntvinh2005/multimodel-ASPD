"""Portable configuration and exact launch identities."""

import hashlib
import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

PRODUCTION = "experiment_f_llama_four_main100m"
EXPLORATORY = "experiment_f_llama_four_main100m_exploratory"
MAIN_PROTOCOLS = (PRODUCTION, EXPLORATORY)
FULL = "experiment_f_full_capacity_qualification"
REDUCED = "experiment_f_reduced_gpu_qualification"
CPU = "synthetic_cpu"
LEGACY = "legacy_review_only"
PROTOCOLS = {*MAIN_PROTOCOLS, FULL, REDUCED, CPU, LEGACY}

UNIFIED = "unified_batchtopk_no_delta_v1"
PARTITIONED = "partitioned_dualk_delta_v1"

DOMAINS = ("general", "medical", "financial", "sports", "instruction")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprint(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_name(f".{path.name}.incomplete")
    with staging.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.flush()
        import os

        os.fsync(stream.fileno())
    staging.replace(path)


@dataclass(frozen=True)
class Settings:
    protocol: str | None = None
    source_manifest: str = "configs/multimodel/llama_four_em_screen.json"
    synthetic: bool = False
    layer_start: int = 12
    pool: int = 2048
    pools_per_update: int = 4
    sequence_length: int = 512
    native_documents_per_forward: int = 16
    components: int = 8192
    objective_variant: str | None = None
    top_k: int = 32
    shared_k: int = 24
    delta_k: int = 8
    aux_k: int = 2048
    dead_pools: int = 320
    warmup_updates: int = 128
    sparse_updates: int = 12208
    checkpoint_every: int = 1000
    milestones: tuple[int, ...] = ()
    retained_snapshots: tuple[int, ...] = ()
    validation_every: int = 1000
    calibration_pools: int = 4
    validation_pools: int = 4
    bus_width: int = 3072
    trunk_blocks: int = 2
    temperature: float = 0.07
    cross_weight: float = 1.0
    nce_weight: float = 0.1
    difference_weight: float = 0.1
    normalizer_relative_floor: float = 0.001
    zscore_epsilon: float = 1e-5
    aux_coefficient: float = 0.03125
    rank_one_lr: float = 3e-4
    activation_lr: float = 3e-4
    encoder_lr: float = 1e-4
    seed: int = 0
    shares: tuple[int, ...] = (80, 5, 5, 5, 5)
    reserve_bytes: int = 16 * 2**30
    project_ceiling_bytes: int = 1_000_000_000_000

    @classmethod
    def read(cls, path):
        values = json.loads(Path(path).read_text())
        if set(values) - {item.name for item in fields(cls)}:
            raise ValueError("Unknown experiment settings")
        for key in ("shares", "milestones", "retained_snapshots"):
            if key in values:
                values[key] = tuple(values[key])
        if values.get("protocol") not in PROTOCOLS:
            raise ValueError("Explicit supported protocol is required")
        if values["protocol"] in (*MAIN_PROTOCOLS, FULL, REDUCED) and (
            values.get("objective_variant") not in (UNIFIED, PARTITIONED)
        ):
            raise ValueError(
                "Experiment F execution requires an explicit architecture/objective variant"
            )
        if values.get("objective_variant") == UNIFIED and (
            "top_k" not in values or {"shared_k", "delta_k"} & values.keys()
        ):
            raise ValueError("Unified dictionary requires one explicit top_k and no Dual-K fields")
        if values.get("objective_variant") != UNIFIED and "top_k" in values:
            raise ValueError("Legacy partitioned dictionary uses Dual-K fields")
        result = cls(**values)
        result.validate()
        return result

    def validate(self):
        if self.objective_variant not in (None, PARTITIONED, UNIFIED):
            raise ValueError("Unknown architecture/objective variant")
        if self.protocol is not None and self.protocol not in PROTOCOLS:
            raise ValueError("Unknown protocol")
        if self.protocol is not None and self.synthetic != (self.protocol == CPU):
            raise ValueError("Protocol and native/synthetic model mode disagree")
        if self.synthetic and (self.components > 64 or self.pool > 128 or self.bus_width > 128):
            raise ValueError("Synthetic protocol is restricted to tiny CPU fixtures")
        if tuple(sorted(set(self.retained_snapshots))) != self.retained_snapshots or any(
            type(step) is not int or step not in self.milestones for step in self.retained_snapshots
        ):
            raise ValueError("Retained snapshots must be distinct configured sparse milestones")
        profiles = {
            **dict.fromkeys(MAIN_PROTOCOLS, (128, 12208, 8192, 2048, 4, 3072)),
            FULL: (2, 4, 8192, 2048, 4, 3072),
            REDUCED: (2, 4, 2048, 128, 1, 3072),
        }
        shape = (
            self.warmup_updates,
            self.sparse_updates,
            self.components,
            self.pool,
            self.pools_per_update,
            self.bus_width,
        )
        if self.protocol in profiles and shape != profiles[self.protocol]:
            raise ValueError("Unreviewed stage budget, dictionary or pool shape for protocol")
        self._validate_values()

    def require(self, *protocols):
        if self.protocol not in protocols:
            raise ValueError(f"Operation requires explicit protocol in {protocols}")

    def resolved(self):
        values = asdict(self)
        values.pop("source_manifest")
        if self.unified:
            values.pop("shared_k")
            values.pop("delta_k")
        else:
            values.pop("top_k")
            if self.objective_variant is None:  # Preserve the historical fingerprint.
                values.pop("objective_variant")
        return values

    @property
    def variant(self):
        return self.objective_variant or PARTITIONED

    @property
    def unified(self):
        return self.variant == UNIFIED

    def _validate_values(self):
        integers = (
            self.pool,
            self.pools_per_update,
            self.sequence_length,
            self.native_documents_per_forward,
            self.components,
            *((self.top_k,) if self.unified else (self.shared_k, self.delta_k)),
            self.aux_k,
            self.dead_pools,
            self.warmup_updates,
            self.sparse_updates,
            self.checkpoint_every,
            self.validation_every,
            self.calibration_pools,
            self.validation_pools,
            self.bus_width,
            self.trunk_blocks,
        )
        if any(type(value) is not int or value < 1 for value in integers):
            raise ValueError("Positive integer capacities, counts and intervals are required")
        if any(
            type(step) is not int or not 1 <= step <= self.sparse_updates
            for step in self.milestones
        ):
            raise ValueError("Sparse milestones must be valid stage-local update numbers")
        if tuple(sorted(set(self.milestones))) != self.milestones:
            raise ValueError("Sparse milestones must be unique and increasing")
        if not 0 <= self.layer_start <= (0 if self.synthetic else 24):
            raise ValueError("Invalid contiguous window")
        if self.bus_width % 8 or (not self.unified and self.components % 4) or self.pool < 2:
            raise ValueError(
                "A per-layer latent slice, four-way capacity and at least two anchors are required"
            )
        if self.unified and self.top_k > self.components:
            raise ValueError("BatchTopK exceeds dictionary capacity")
        if not self.unified and (
            self.shared_k > self.components * 3 // 4 or self.delta_k > self.components // 4
        ):
            raise ValueError("Dual-K exceeds the corresponding partition capacity")
        if self.aux_k > self.components:
            raise ValueError("AuxK must fit the full dictionary")
        if len(self.shares) != len(DOMAINS) or any(
            type(v) is not int or v < 0 for v in self.shares
        ):
            raise ValueError("Invalid domain weights")
        if sum(self.shares) != 100:
            raise ValueError("Domain shares must sum to 100")
        if not self.synthetic and (
            self.reserve_bytes < 0 or self.project_ceiling_bytes <= self.reserve_bytes
        ):
            raise ValueError("Invalid storage limits")
        for key, value in asdict(self).items():
            if isinstance(value, float) and not 0 < value < float("inf"):
                raise ValueError(f"Invalid positive floating-point setting {key}")

    @property
    def batch(self):
        return self.pool * self.pools_per_update

    @property
    def layers(self):
        return tuple(range(self.layer_start, self.layer_start + 8))
