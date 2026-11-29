
import math
import torch


def pack_bits(values, bits):
    """Pack signed quantized values into unsigned bytes."""

    if bits not in (2, 4, 8):
        raise ValueError(f"Unsupported bit-width: {bits}")

    qmax = (2 ** (bits - 1)) - 1

    values = values.detach().reshape(-1).to(torch.int32)

    if values.numel() == 0:
        raise ValueError("Cannot pack an empty tensor")

    if (values < -qmax).any() or (values > qmax).any():
        raise ValueError("Values outside quantization range")

    # Convert signed integers to non-negative codes.
    unsigned_values = values + qmax

    values_per_byte = 8 // bits

    original_count = unsigned_values.numel()

    padding = (
        -original_count
    ) % values_per_byte

    # Pad only when the final byte is incomplete.
    if padding:

        unsigned_values = torch.cat([
            unsigned_values,
            torch.zeros(
                padding,
                dtype=torch.int32,
                device=values.device
            )
        ])

    unsigned_values = unsigned_values.reshape(
        -1,
        values_per_byte
    )

    packed = torch.zeros(
        unsigned_values.shape[0],
        dtype=torch.uint8,
        device=values.device
    )

    for position in range(values_per_byte):

        shifted = (
            unsigned_values[:, position]
            << (position * bits)
        ).to(torch.uint8)

        packed = packed | shifted

    return packed


def unpack_bits(packed, bits, original_shape):
    """Restore signed integers from packed storage."""

    if bits not in (2, 4, 8):
        raise ValueError(f"Unsupported bit-width: {bits}")

    if packed.dtype != torch.uint8:
        raise TypeError("Packed tensor must use uint8 storage")

    values_per_byte = 8 // bits

    mask = (1 << bits) - 1

    qmax = (2 ** (bits - 1)) - 1

    original_count = math.prod(original_shape)

    expected_bytes = (
        original_count * bits + 7
    ) // 8

    if packed.numel() != expected_bytes:
        raise ValueError("Packed tensor size mismatch")

    packed = packed.reshape(-1).to(torch.int32)

    restored = torch.empty(
        packed.numel(),
        values_per_byte,
        dtype=torch.int32,
        device=packed.device
    )

    for position in range(values_per_byte):

        restored[:, position] = (
            packed >> (position * bits)
        ) & mask

    restored = restored.reshape(-1)

    # Remove padding and recover the signed representation.
    restored = restored[:original_count] - qmax

    return restored.to(torch.int8).reshape(
        original_shape
    )
