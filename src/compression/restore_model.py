
from dataclasses import fields

import torch

from src.model import build_model

from src.compression.config import CompressionConfig

from src.compression.compress_model import compress_model

from src.compression.optimized_layers import (
    build_optimized_model
)


def restore_experimental_model(
    result,
    baseline_model,
    calibration_ranges,
    adaptive_bounds,
    qat_master_path=None
):
    """Reconstruct a frozen compressed inference model."""

    config_fields = {
        field.name
        for field in fields(CompressionConfig)
    }

    config = CompressionConfig(**{
        key: value
        for key, value in result["config"].items()
        if key in config_fields
    })

    # EXP-18 uses the fine-tuned master checkpoint.
    if result["experiment"] == "exp-18-qat-optimized":

        if qat_master_path is None:

            raise ValueError(
                "Fine-tuned master checkpoint is required"
            )

        source_model = build_model()

        source_model.load_state_dict(
            torch.load(
                qat_master_path,
                map_location="cpu",
                weights_only=True
            )
        )

        source_model.eval()

    else:

        # EXP-01 through EXP-17 use the original baseline.
        source_model = baseline_model.cpu()

    if result["compression_method"] == (
        "adaptive_affine_chunked_bitpacking"
    ):

        model, details = build_optimized_model(
            source_model,
            config,
            adaptive_bounds,
            result["config"]["activation_percentile"]
        )

    else:

        model, details = compress_model(
            source_model,
            config,
            calibration_ranges
        )

    model.eval()

    return model, details
