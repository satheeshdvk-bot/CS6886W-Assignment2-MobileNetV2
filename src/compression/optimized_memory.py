
from src.compression.memory import (
    measure_model_storage,
    measure_activation_storage
)


def get_zero_point_bytes(model):
    """Measure registered activation zero-point storage."""

    return sum(
        module.activation_zero_point.numel()
        * module.activation_zero_point.element_size()
        for module in model.modules()
        if hasattr(
            module,
            "activation_zero_point"
        )
    )


def measure_optimized_storage(model):
    """Measure model storage including affine metadata."""

    storage = measure_model_storage(model)

    zero_point_bytes = get_zero_point_bytes(
        model
    )

    # Zero-point buffers are already included in
    # measure_model_storage's total tensor bytes.
    storage["activation_zero_point_bytes"] = (
        zero_point_bytes
    )

    storage["total_overhead_bytes"] = (
        storage["weight_scale_bytes"]
        + storage["activation_scale_bytes"]
        + zero_point_bytes
        + storage["metadata_bytes_estimated"]
    )

    storage["overhead_pct"] = (
        100.0
        * storage["total_overhead_bytes"]
        / storage["model_bytes"]
    )

    return storage


def measure_optimized_activations(model):
    """Measure activation representation compression."""

    storage = measure_activation_storage(model)

    zero_point_bytes = get_zero_point_bytes(
        model
    )

    storage["activation_zero_point_bytes"] = (
        zero_point_bytes
    )

    compressed_bytes = (
        storage["packed_activation_bytes"]
        + storage["activation_scale_bytes"]
        + zero_point_bytes
    )

    storage["activation_compression_ratio"] = (
        storage["original_activation_bytes"]
        / compressed_bytes
        if compressed_bytes else 1.0
    )

    return storage
