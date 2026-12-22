"""Resource sizing without allocating a model or Factor bank."""

from .native import PROJECTIONS

NATIVE_COUNT = 8_030_261_248


def resource_estimate(config):
    width = config.bus_width
    owners = len(config.model_order)
    hidden = 8 if config.synthetic else 4096
    projected = width // 8
    c = config.components
    shared = 4 * config.trunk_blocks * (2 * width**2 + 4 * width)
    private_encoder = 16 * (hidden + 1) * projected
    private_decoder = 16 * (projected + 1) * hidden
    private = private_encoder + private_decoder
    readout = 2 * (owners * width + 1) * c
    activation = 16 * hidden * (c + 1)
    per_layer = sum(sum(shape) for shape in PROJECTIONS.values()) if not config.synthetic else 116
    factor = 8 * c * per_layer
    dense = private + shared
    sparse = readout + activation + factor
    norms = 4 * 32 * hidden + 2
    ages = 16 * c
    native = 2 * NATIVE_COUNT
    reference_slice = 0 if config.synthetic else 16 * sum(o * i for o, i in PROJECTIONS.values())
    pool_capture = 2 * config.pool * (16 * hidden + 8 * per_layer)
    # Frozen source forward peak depends on pool length distribution and attention backend.
    # Bound the retained rows and explicitly provision temporary arithmetic separately.
    temporary = 4 * config.pool * (7 * c + owners * width + 4 * hidden)
    communication = 4 * config.pool * (owners * width + 2 * (hidden if config.synthetic else 14336))
    return {
        "parameters": {
            "frozen_native_per_owner": NATIVE_COUNT if not config.synthetic else None,
            "frozen_native_total": owners * NATIVE_COUNT if not config.synthetic else None,
            "private_encoder_per_owner": private_encoder,
            "private_decoder_per_owner": private_decoder,
            "shared_trunks_unique": shared,
            "stage_a_unique": owners * private + shared,
            "shared_readout_unique": readout,
            "activation_per_owner": activation,
            "factors_per_owner": factor,
            "stage_b_unique": readout + owners * (activation + factor),
        },
        "bytes": {
            "stage_a_master_per_rank": 4 * dense,
            "stage_b_master_per_rank": 4 * sparse,
            "stage_a_gradients_per_rank": 4 * dense,
            "stage_b_gradients_per_rank": 4 * sparse,
            "stage_a_adam_per_rank": 8 * dense,
            "stage_b_adam_per_rank": 8 * sparse,
            "stage_b_frozen_bus_per_rank": 4 * dense + norms,
            "stage_b_age_buffers_per_rank": ages,
            "frozen_native_per_rank": native if not config.synthetic else None,
            "target_reference_selected_weights_per_rank": reference_slice,
            "native_pool_capture_per_rank": pool_capture,
            "illustrative_gate_temporaries_per_rank": temporary,
            "illustrative_tensor_communication_workspace_per_rank": communication,
            "stage_a_payload": owners * (12 * dense + norms),
            "stage_b_payload": owners * (12 * sparse + 4 * dense + norms + ages),
            "model_only_payload": owners * (4 * (sparse + dense) + norms + ages),
            "two_stage_b_slots": 2 * owners * (12 * sparse + 4 * dense + norms + ages),
        },
    }
