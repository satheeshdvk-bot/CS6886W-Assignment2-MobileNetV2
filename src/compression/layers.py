
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.compression.quantization import (
    quantize_symmetric
)

from src.compression.packing import (
    pack_bits,
    unpack_bits
)

from src.compression.activation import (
    compress_activation,
    reconstruct_activation
)


class CompressedLayer(nn.Module):
    """Shared storage and reconstruction logic."""

    def __init__(
        self,
        original_layer,
        weight_bits,
        activation_bits,
        activation_max,
        per_channel=True
    ):

        super().__init__()

        self.weight_bits = weight_bits

        self.activation_bits = activation_bits

        self.weight_shape = tuple(
            original_layer.weight.shape
        )

        weight = original_layer.weight.detach().cpu()

        if weight_bits == 32:

            self.register_buffer(
                "fp32_weight",
                weight.clone()
            )

        else:

            quantized, scales = quantize_symmetric(
                weight,
                weight_bits,
                per_channel=per_channel
            )

            packed = pack_bits(
                quantized,
                weight_bits
            )

            self.register_buffer(
                "packed_weight",
                packed
            )

            self.register_buffer(
                "weight_scale",
                scales
            )

        if original_layer.bias is not None:

            self.register_buffer(
                "bias",
                original_layer.bias.detach().cpu().clone()
            )

        else:

            self.register_buffer("bias", None)

        if activation_bits != 32:

            qmax = (
                2 ** (activation_bits - 1)
            ) - 1

            scale = max(
                activation_max / qmax,
                1e-12
            )

            self.register_buffer(
                "activation_scale",
                torch.tensor(
                    scale,
                    dtype=torch.float32
                )
            )

        # Counters track the size of observed representations.
        self.original_activation_bytes = 0

        self.packed_activation_bytes = 0

        self.peak_original_activation_bytes = 0

        self.peak_packed_activation_bytes = 0

    def reconstruct_weight(self):

        if self.weight_bits == 32:
            return self.fp32_weight

        quantized = unpack_bits(
            self.packed_weight,
            self.weight_bits,
            self.weight_shape
        )

        return quantized.float() * self.weight_scale

    def prepare_activation(self, activation):

        original_bytes = (
            activation.numel()
            * activation.element_size()
        )

        if self.activation_bits == 32:

            packed_bytes = original_bytes

            reconstructed = activation

        else:

            packed = compress_activation(
                activation,
                self.activation_bits,
                self.activation_scale
            )

            packed_bytes = (
                packed.numel()
                * packed.element_size()
            )

            reconstructed = reconstruct_activation(
                packed,
                self.activation_bits,
                activation.shape,
                self.activation_scale
            )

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


class CompressedConv2d(CompressedLayer):
    """Convolution with physically packed weights."""

    def __init__(
        self,
        original_layer,
        weight_bits,
        activation_bits,
        activation_max,
        per_channel=True
    ):

        super().__init__(
            original_layer,
            weight_bits,
            activation_bits,
            activation_max,
            per_channel
        )

        self.stride = original_layer.stride
        self.padding = original_layer.padding
        self.dilation = original_layer.dilation
        self.groups = original_layer.groups

        if original_layer.padding_mode != "zeros":
            raise ValueError(
                "Only zero-padding convolutions are supported"
            )

    def forward(self, activation):

        activation = self.prepare_activation(
            activation
        )

        weight = self.reconstruct_weight()

        return F.conv2d(
            activation,
            weight,
            self.bias,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups
        )


class CompressedLinear(CompressedLayer):
    """Linear classifier with physically packed weights."""

    def forward(self, activation):

        activation = self.prepare_activation(
            activation
        )

        weight = self.reconstruct_weight()

        return F.linear(
            activation,
            weight,
            self.bias
        )
