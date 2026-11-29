
import copy

import torch
import torch.nn as nn

from torch.nn.utils import parametrize

from src.compression.quantization import (
    quantize_symmetric,
    dequantize_symmetric
)

from src.compression.optimized_layers import (
    calculate_affine_parameters
)


class WeightSTE(nn.Module):
    """Simulate weight quantization during fine-tuning."""

    def __init__(self, bits, per_channel=True):

        super().__init__()

        self.bits = bits
        self.per_channel = per_channel

    def forward(self, weight):

        with torch.no_grad():

            quantized, scale = quantize_symmetric(
                weight,
                self.bits,
                self.per_channel
            )

            reconstructed = dequantize_symmetric(
                quantized,
                scale
            )

        # Forward uses reconstructed quantized weights.
        # Backward passes gradients to master weights.
        return reconstructed + (
            weight - weight.detach()
        )


def make_activation_hook(bits, scale, zero_point):
    """Apply affine fake quantization with clipping-aware STE."""

    qmax = (1 << bits) - 1

    lower_bound = -zero_point * scale

    upper_bound = (
        qmax - zero_point
    ) * scale

    def hook(module, inputs):

        activation = inputs[0]

        with torch.no_grad():

            codes = (
                activation.detach()
                .clone()
                .div_(scale)
                .round_()
                .add_(zero_point)
                .clamp_(0, qmax)
            )

            reconstructed = (
                codes.sub_(zero_point)
                .mul_(scale)
            )

        # Pass gradients only through the representable
        # activation range to limit saturation effects.
        clipped = activation.clamp(
            lower_bound,
            upper_bound
        )

        fake_quantized = reconstructed + (
            clipped - clipped.detach()
        )

        return (
            fake_quantized,
            *inputs[1:]
        )

    return hook


def prepare_qat_model(
    baseline_model,
    config,
    adaptive_bounds,
    percentile=99.9
):
    """Create a trainable mixed-precision QAT model."""

    model = copy.deepcopy(
        baseline_model
    ).cpu()

    layers = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(
            module,
            (nn.Conv2d, nn.Linear)
        )
    ]

    hooks = []

    percentile_key = str(float(percentile))

    for index, (name, module) in enumerate(layers):

        weight_bits = config.weight_bits

        activation_bits = config.activation_bits

        keep_high = (
            index == 0
            and config.keep_first_layer_high_precision
        ) or (
            index == len(layers) - 1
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
            name,
            weight_bits
        )

        activation_bits = config.activation_overrides.get(
            name,
            activation_bits
        )

        if weight_bits != 32:

            parametrize.register_parametrization(
                module,
                "weight",
                WeightSTE(
                    weight_bits,
                    config.per_channel_weights
                )
            )

        if activation_bits != 32:

            bounds = adaptive_bounds[name][
                percentile_key
            ]

            scale, zero_point = (
                calculate_affine_parameters(
                    bounds["min"],
                    bounds["max"],
                    activation_bits
                )
            )

            hooks.append(
                module.register_forward_pre_hook(
                    make_activation_hook(
                        activation_bits,
                        scale,
                        zero_point
                    )
                )
            )

    return model, hooks


def remove_qat_wrappers(model, hooks):
    """Recover trained FP32 master weights."""

    for hook in hooks:

        hook.remove()

    for module in list(model.modules()):

        if parametrize.is_parametrized(
            module,
            "weight"
        ):

            parametrize.remove_parametrizations(
                module,
                "weight",
                leave_parametrized=False
            )

    return model
