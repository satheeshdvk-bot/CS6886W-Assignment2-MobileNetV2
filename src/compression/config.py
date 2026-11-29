
from dataclasses import dataclass, field
from typing import Dict


@dataclass
class CompressionConfig:
    """Configuration for custom model compression."""

    weight_bits: int = 8
    activation_bits: int = 8

    per_channel_weights: bool = True

    calibration_batches: int = 32

    # Optional higher precision for sensitive layers.
    keep_first_layer_high_precision: bool = False
    keep_last_layer_high_precision: bool = False

    sensitive_layer_bits: int = 8

    # Layer-specific precision overrides.
    weight_overrides: Dict[str, int] = field(
        default_factory=dict
    )

    activation_overrides: Dict[str, int] = field(
        default_factory=dict
    )

    def __post_init__(self):

        supported_bits = (2, 4, 8, 32)

        if self.weight_bits not in supported_bits:
            raise ValueError("Unsupported weight bit-width")

        if self.activation_bits not in supported_bits:
            raise ValueError("Unsupported activation bit-width")

        if self.sensitive_layer_bits not in supported_bits:
            raise ValueError("Unsupported sensitive layer precision")

        if self.calibration_batches < 1:
            raise ValueError("Calibration batches must be positive")

        for overrides in (
            self.weight_overrides,
            self.activation_overrides
        ):

            for bits in overrides.values():
                if bits not in supported_bits:
                    raise ValueError("Unsupported layer precision")
