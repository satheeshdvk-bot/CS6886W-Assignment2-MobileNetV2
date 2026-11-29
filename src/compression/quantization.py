
import torch


SUPPORTED_BITS = (2, 4, 8)


def get_quantization_range(bits):
    """Return the integer range for symmetric quantization."""

    if bits not in SUPPORTED_BITS:
        raise ValueError(f"Unsupported bit-width: {bits}")

    qmax = (2 ** (bits - 1)) - 1

    return -qmax, qmax


def quantize_symmetric(tensor, bits, per_channel=False):
    """Convert floating-point values into signed integers."""

    qmin, qmax = get_quantization_range(bits)

    tensor = tensor.detach().float()

    if per_channel:

        if tensor.ndim < 2:
            raise ValueError(
                "Per-channel quantization requires at least two dimensions"
            )

        # Output channel corresponds to dimension zero.
        reduction_dims = tuple(
            range(1, tensor.ndim)
        )

        maximum = tensor.abs().amax(
            dim=reduction_dims,
            keepdim=True
        )

    else:

        maximum = tensor.abs().amax()

    # Avoid division by zero for all-zero channels.
    scale = (maximum / qmax).clamp_min(1e-12)

    quantized = torch.round(
        tensor / scale
    ).clamp(
        qmin,
        qmax
    ).to(torch.int8)

    return quantized, scale


def dequantize_symmetric(quantized, scale):
    """Reconstruct floating-point values."""

    return quantized.float() * scale
