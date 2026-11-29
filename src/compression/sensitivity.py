
import gc

import torch
import torch.nn as nn

from src.evaluate import evaluate_model

from src.compression.compress_model import compress_model
from src.compression.memory import measure_model_storage


def get_compressible_layers(model):
    """Return convolution and linear layers in execution order."""

    return [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, (nn.Conv2d, nn.Linear))
    ]


@torch.inference_mode()
def evaluate_configuration(
    baseline_model,
    config,
    calibration_ranges,
    data_loader,
    device
):
    """Evaluate one precision configuration for sensitivity analysis."""

    candidate, _ = compress_model(
        baseline_model,
        config,
        calibration_ranges
    )

    candidate = candidate.to(device)
    candidate.eval()

    try:

        metrics = evaluate_model(
            candidate,
            data_loader,
            device
        )

        storage = measure_model_storage(candidate)

        return {
            "accuracy": float(metrics["accuracy"]),
            "loss": float(metrics["loss"]),
            "model_bytes": storage["model_bytes"]
        }

    finally:

        del candidate

        gc.collect()

        if device.type == "cuda":
            torch.cuda.empty_cache()
