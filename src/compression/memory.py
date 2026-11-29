
from src.compression.layers import CompressedLayer


def tensor_bytes(tensor):
    """Return the physical tensor payload size."""

    return tensor.numel() * tensor.element_size()


def measure_model_storage(model):
    """Measure persistent model tensor storage."""

    parameter_bytes = sum(
        tensor_bytes(parameter)
        for parameter in model.parameters()
    )

    buffer_bytes = sum(
        tensor_bytes(buffer)
        for buffer in model.buffers()
    )

    packed_weight_bytes = 0

    fp32_weight_bytes = 0

    weight_scale_bytes = 0

    activation_scale_bytes = 0

    metadata_bytes = 0

    original_weight_bytes = 0

    compressed_layers = 0

    for module in model.modules():

        if not isinstance(module, CompressedLayer):
            continue

        compressed_layers += 1

        original_elements = 1

        for dimension in module.weight_shape:
            original_elements *= dimension

        original_weight_bytes += (
            original_elements * 4
        )

        if module.weight_bits == 32:

            fp32_weight_bytes += tensor_bytes(
                module.fp32_weight
            )

        else:

            packed_weight_bytes += tensor_bytes(
                module.packed_weight
            )

            weight_scale_bytes += tensor_bytes(
                module.weight_scale
            )

        if hasattr(module, "activation_scale"):

            activation_scale_bytes += tensor_bytes(
                module.activation_scale
            )

        # Estimate a compact metadata representation:
        # two uint8 precision fields, one uint8 rank,
        # and one uint32 value per tensor dimension.
        metadata_bytes += (
            3 + 4 * len(module.weight_shape)
        )

    total_tensor_bytes = (
        parameter_bytes + buffer_bytes
    )

    total_model_bytes = (
        total_tensor_bytes + metadata_bytes
    )

    compressed_weight_bytes = (
        packed_weight_bytes
        + fp32_weight_bytes
        + weight_scale_bytes
    )

    return {
        "compressed_layers": compressed_layers,
        "parameter_bytes": parameter_bytes,
        "buffer_bytes": buffer_bytes,
        "packed_weight_bytes": packed_weight_bytes,
        "fp32_weight_bytes": fp32_weight_bytes,
        "weight_scale_bytes": weight_scale_bytes,
        "activation_scale_bytes": activation_scale_bytes,
        "metadata_bytes_estimated": metadata_bytes,
        "total_tensor_bytes": total_tensor_bytes,
        "model_bytes": total_model_bytes,
        "model_size_mb": total_model_bytes / 1_000_000,
        "original_weight_bytes": original_weight_bytes,
        "compressed_weight_bytes": compressed_weight_bytes,
        "weight_compression_ratio": (
            original_weight_bytes / compressed_weight_bytes
            if compressed_weight_bytes else 1.0
        )
    }


def measure_activation_storage(model):
    """Measure observed activation representations."""

    original_bytes = 0

    packed_bytes = 0

    scale_bytes = 0

    peak_original_bytes = 0

    peak_packed_bytes = 0

    for module in model.modules():

        if not isinstance(module, CompressedLayer):
            continue

        original_bytes += (
            module.original_activation_bytes
        )

        packed_bytes += (
            module.packed_activation_bytes
        )

        peak_original_bytes = max(
            peak_original_bytes,
            module.peak_original_activation_bytes
        )

        peak_packed_bytes = max(
            peak_packed_bytes,
            module.peak_packed_activation_bytes
        )

        if hasattr(module, "activation_scale"):

            scale_bytes += tensor_bytes(
                module.activation_scale
            )

    compressed_bytes = packed_bytes + scale_bytes

    return {
        "original_activation_bytes": original_bytes,
        "packed_activation_bytes": packed_bytes,
        "activation_scale_bytes": scale_bytes,
        "peak_original_layer_activation_bytes": (
            peak_original_bytes
        ),
        "peak_packed_layer_activation_bytes": (
            peak_packed_bytes
        ),
        "activation_compression_ratio": (
            original_bytes / compressed_bytes
            if compressed_bytes else 1.0
        )
    }
