
import math

import torch


# Keep the chunk size divisible by four to preserve
# byte alignment for all supported precision levels.
CHUNK_VALUES = 262144


def pack_unsigned(values, bits):
    """Pack unsigned integer codes into physical bytes."""

    if bits not in (2, 4, 8):
        raise ValueError(f"Unsupported bit-width: {bits}")

    values = values.reshape(-1).to(torch.uint8)

    if bits == 8:
        return values.clone()

    values_per_byte = 8 // bits

    padding = (-values.numel()) % values_per_byte

    if padding:

        values = torch.cat([
            values,
            values.new_zeros(padding)
        ])

    values = values.reshape(
        -1, values_per_byte
    )

    packed = values.new_zeros(
        values.shape[0]
    )

    for position in range(values_per_byte):

        packed |= (
            values[:, position]
            << (position * bits)
        )

    return packed


def unpack_unsigned(packed, bits, count):
    """Recover unsigned codes without INT32 expansion."""

    if bits not in (2, 4, 8):
        raise ValueError(f"Unsupported bit-width: {bits}")

    if packed.dtype != torch.uint8:
        raise TypeError("Packed tensor must use uint8")

    expected_bytes = (count * bits + 7) // 8

    if packed.numel() != expected_bytes:
        raise ValueError("Packed tensor size mismatch")

    if bits == 8:
        return packed.reshape(-1)[:count]

    values_per_byte = 8 // bits
    mask = (1 << bits) - 1

    restored = packed.new_empty(
        (packed.numel(), values_per_byte)
    )

    for position in range(values_per_byte):

        restored[:, position] = (
            packed >> (position * bits)
        ) & mask

    return restored.reshape(-1)[:count]


def compress_affine_chunked(
    activation,
    bits,
    scale,
    zero_point
):
    """Quantize and physically pack bounded activation chunks."""

    flat = activation.reshape(-1)

    packed = torch.empty(
        (flat.numel() * bits + 7) // 8,
        dtype=torch.uint8,
        device=flat.device
    )

    qmax = (1 << bits) - 1

    for start in range(
        0, flat.numel(), CHUNK_VALUES
    ):

        stop = min(
            start + CHUNK_VALUES,
            flat.numel()
        )

        # Preserve the original activation tensor.
        codes = flat[start:stop].float().clone()

        codes.div_(scale)
        codes.round_()
        codes.add_(zero_point)
        codes.clamp_(0, qmax)

        encoded = pack_unsigned(
            codes.to(torch.uint8),
            bits
        )

        byte_start = start * bits // 8

        packed[
            byte_start:byte_start + encoded.numel()
        ] = encoded

    return packed


def reconstruct_affine_chunked(
    packed,
    bits,
    shape,
    scale,
    zero_point
):
    """Reconstruct floating-point activations in bounded chunks."""

    count = math.prod(shape)

    output = torch.empty(
        count,
        dtype=torch.float32,
        device=packed.device
    )

    for start in range(
        0, count, CHUNK_VALUES
    ):

        stop = min(
            start + CHUNK_VALUES,
            count
        )

        byte_start = start * bits // 8

        byte_stop = (stop * bits + 7) // 8

        codes = unpack_unsigned(
            packed[byte_start:byte_stop],
            bits,
            stop - start
        )

        # Copy directly into the preallocated output.
        target = output[start:stop]

        target.copy_(codes)

        target.sub_(zero_point)
        target.mul_(scale)

    return output.reshape(shape)
