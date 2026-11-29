
import copy
import math

import torch
import torch.nn as nn

from src.compression.layers import (
    CompressedConv2d,
    CompressedLinear
)

from src.compression.optimized_packing import (
    unpack_unsigned,
    compress_affine_chunked,
    reconstruct_affine_chunked
)


def calculate_affine_parameters(lower, upper, bits):
    """Calculate the activation scale and zero point."""

    qmax = (1 << bits) - 1

    scale = max(
        (upper - lower) / qmax,
        1e-12
    )

    zero_point = max(
        0,
        min(qmax, round(-lower / scale))
    )

    return scale, zero_point


class AdaptiveActivationMixin:
    """Memory-efficient weight and activation reconstruction."""

    def configure_activation(self, bounds):

        if self.activation_bits == 32:
            return

        scale, zero_point = calculate_affine_parameters(
            bounds["min"],
            bounds["max"],
            self.activation_bits
        )

        self.activation_scale = torch.tensor(
            scale,
            dtype=torch.float32
        )

        self.register_buffer(
            "activation_zero_point",
            torch.tensor(
                zero_point,
                dtype=torch.float32
            )
        )

    def reconstruct_weight(self):

        if self.weight_bits == 32:
            return self.fp32_weight

        count = math.prod(
            self.weight_shape
        )

        # Existing symmetric packed weights store codes
        # using an offset of qmax.
        qmax = (
            1 << (self.weight_bits - 1)
        ) - 1

        codes = unpack_unsigned(
            self.packed_weight,
            self.weight_bits,
            count
        )

        weight = codes.float().reshape(
            self.weight_shape
        )

        # Use in-place arithmetic to avoid additional
        # full-size floating-point weight tensors.
        weight.sub_(qmax)
        weight.mul_(self.weight_scale)

        return weight

    def prepare_activation(self, activation):

        if self.activation_bits == 32:

            return super().prepare_activation(
                activation
            )

        original_bytes = (
            activation.numel()
            * activation.element_size()
        )

        packed = compress_affine_chunked(
            activation,
            self.activation_bits,
            self.activation_scale,
            self.activation_zero_point
        )

        packed_bytes = (
            packed.numel()
            * packed.element_size()
        )

        reconstructed = reconstruct_affine_chunked(
            packed,
            self.activation_bits,
            activation.shape,
            self.activation_scale,
            self.activation_zero_point
        )

        # Track actual representation payload sizes.
        self.original_activation_bytes += original_bytes

        self.packed_activation_bytes += packed_bytes

        self.peak_original_activation_bytes = max(
            self.peak_original_activation_bytes,
            original_bytes
        )

        self.peak_packed_activation_bytes = max(
            self.peak_packed_activation_bytes,
            packed_bytes
        )

        return reconstructed


class AdaptiveConv2d(
    AdaptiveActivationMixin,
    CompressedConv2d
):
    """Convolution with adaptive packed activations."""

    pass


class AdaptiveLinear(
    AdaptiveActivationMixin,
    CompressedLinear
):
    """Linear layer with adaptive packed activations."""

    pass


def build_optimized_model(
    baseline_model,
    config,
    adaptive_bounds,
    percentile=99.9
):
    """Build a mixed-precision packed inference model."""

    percentile_key = str(float(percentile))

    model = copy.deepcopy(
        baseline_model
    ).cpu()

    layer_names = [
        name
        for name, module in model.named_modules()
        if isinstance(module, (nn.Conv2d, nn.Linear))
    ]

    layer_details = []

    for index, name in enumerate(layer_names):

        original = model.get_submodule(name)

        weight_bits = config.weight_bits
        activation_bits = config.activation_bits

        keep_high = (
            index == 0
            and config.keep_first_layer_high_precision
        ) or (
            index == len(layer_names) - 1
            and config.keep_last_layer_high_precision
        )

        if keep_high:

            weight_bits = max(
                weight_bits,
                config.sensitive_layer_bits
            )

            activation_bits = max(
                activation_bits,
                config.sensitive_layer_bits
            )

        weight_bits = config.weight_overrides.get(
            name, weight_bits
        )

        activation_bits = config.activation_overrides.get(
            name, activation_bits
        )

        layer_class = (
            AdaptiveConv2d
            if isinstance(original, nn.Conv2d)
            else AdaptiveLinear
        )

        replacement = layer_class(
            original_layer=original,
            weight_bits=weight_bits,
            activation_bits=activation_bits,
            activation_max=1.0,
            per_channel=config.per_channel_weights
        )

        if activation_bits != 32:

            replacement.configure_activation(
                adaptive_bounds[name][percentile_key]
            )

        parent_name, _, child_name = name.rpartition(".")

        parent = (
            model.get_submodule(parent_name)
            if parent_name
            else model
        )

        setattr(
            parent,
            child_name,
            replacement
        )

        layer_details.append({
            "layer": name,
            "layer_type": type(original).__name__,
            "weight_bits": weight_bits,
            "activation_bits": activation_bits,
            "weight_elements": original.weight.numel()
        })

    model.eval()

    return model, layer_details
