
import copy
import torch.nn as nn

from src.compression.layers import (
    CompressedConv2d,
    CompressedLinear
)


def compress_model(
    baseline_model,
    config,
    calibration_ranges
):
    """Construct a packed inference model."""

    # Preserve the trained FP32 reference model.
    compressed_model = copy.deepcopy(
        baseline_model
    ).cpu()

    compressible_layers = [
        name
        for name, module in compressed_model.named_modules()
        if isinstance(module, (nn.Conv2d, nn.Linear))
    ]

    if not compressible_layers:
        raise ValueError("No compressible layers found")

    first_layer = compressible_layers[0]

    last_layer = compressible_layers[-1]

    layer_details = []

    for name in compressible_layers:

        original_layer = compressed_model.get_submodule(
            name
        )

        weight_bits = config.weight_bits

        activation_bits = config.activation_bits

        if (
            name == first_layer
            and config.keep_first_layer_high_precision
        ) or (
            name == last_layer
            and config.keep_last_layer_high_precision
        ):

            weight_bits = max(
                weight_bits,
                config.sensitive_layer_bits
            )

            activation_bits = max(
                activation_bits,
                config.sensitive_layer_bits
            )

        weight_bits = config.weight_overrides.get(
            name,
            weight_bits
        )

        activation_bits = config.activation_overrides.get(
            name,
            activation_bits
        )

        if (
            activation_bits != 32
            and name not in calibration_ranges
        ):
            raise KeyError(
                f"Missing activation calibration for {name}"
            )

        activation_max = calibration_ranges.get(
            name,
            0.0
        )

        layer_class = (
            CompressedConv2d
            if isinstance(original_layer, nn.Conv2d)
            else CompressedLinear
        )

        replacement = layer_class(
            original_layer=original_layer,
            weight_bits=weight_bits,
            activation_bits=activation_bits,
            activation_max=activation_max,
            per_channel=config.per_channel_weights
        )

        parent_name, _, child_name = name.rpartition(".")

        parent = (
            compressed_model.get_submodule(parent_name)
            if parent_name
            else compressed_model
        )

        setattr(
            parent,
            child_name,
            replacement
        )

        layer_details.append({
            "layer": name,
            "layer_type": type(original_layer).__name__,
            "weight_bits": weight_bits,
            "activation_bits": activation_bits,
            "weight_elements": original_layer.weight.numel()
        })

    compressed_model.eval()

    return compressed_model, layer_details
