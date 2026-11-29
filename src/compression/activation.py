
import torch

from src.compression.packing import (
    pack_bits,
    unpack_bits
)

from src.compression.quantization import (
    get_quantization_range
)


def compress_activation(activation, bits, scale):
    """Quantize and physically pack an activation tensor."""

    qmin, qmax = get_quantization_range(bits)

    quantized = torch.round(
        activation.float() / scale
    ).clamp(
        qmin,
        qmax
    ).to(torch.int8)

    return pack_bits(quantized, bits)


def reconstruct_activation(
    packed,
    bits,
    original_shape,
    scale
):
    """Recover an approximate floating-point activation."""

    quantized = unpack_bits(
        packed,
        bits,
        original_shape
    )

    return quantized.float() * scale
