
import gc
import json
import time

from dataclasses import asdict

import torch

from src.evaluate import evaluate_model

from src.compression.optimized_layers import (
    build_optimized_model
)

from src.compression.optimized_memory import (
    measure_optimized_storage,
    measure_optimized_activations
)

from src.compression.profiling import (
    profile_inference_memory
)

from src.compression.experiment import (
    save_experiment_json
)


def run_optimized_experiment(
    experiment_name,
    config,
    percentile,
    baseline_model,
    baseline_reference,
    adaptive_bounds,
    val_loader,
    profile_images,
    device,
    output_dir
):
    """Evaluate an adaptive mixed-precision configuration."""

    result_path = output_dir / (
        experiment_name + ".json"
    )

    experiment_config = {
        **asdict(config),

        "activation_percentile": percentile,

        "activation_method": "affine_chunked"
    }

    # Reuse completed experiments after an interruption.
    if result_path.is_file():

        with result_path.open() as file:

            saved = json.load(file)

        if saved["config"] != experiment_config:

            raise ValueError(
                f"Saved configuration mismatch: {experiment_name}"
            )

        print("Using saved results:", experiment_name)

        return saved

    baseline_model.cpu()

    model, layer_details = build_optimized_model(
        baseline_model,
        config,
        adaptive_bounds,
        percentile
    )

    model.to(device)
    model.eval()

    try:

        storage = measure_optimized_storage(
            model
        )

        if device.type == "cuda":

            torch.cuda.synchronize(device)

        start_time = time.perf_counter()

        with torch.inference_mode():

            metrics = evaluate_model(
                model,
                val_loader,
                device
            )

        if device.type == "cuda":

            torch.cuda.synchronize(device)

        elapsed = (
            time.perf_counter() - start_time
        )

        activation_storage = (
            measure_optimized_activations(
                model
            )
        )

        # Measure activation payloads before profiling,
        # because profiling executes another forward pass.
        memory_profile = (

            profile_inference_memory(
                model,
                profile_images,
                device
            )

            if device.type == "cuda"

            else {}
        )

        baseline_bytes = (
            baseline_reference["model_bytes"]
        )

        accuracy = float(
            metrics["accuracy"]
        )

        total_weight_elements = sum(
            layer["weight_elements"]
            for layer in layer_details
        )

        effective_weight_bits = sum(
            layer["weight_bits"]
            * layer["weight_elements"]
            for layer in layer_details
        ) / total_weight_elements

        results = {

            "experiment": experiment_name,

            "compression_method": (
                "adaptive_affine_chunked_bitpacking"
            ),

            "config": experiment_config,

            "weight_bits": config.weight_bits,

            "activation_bits": config.activation_bits,

            "effective_weight_bits": (
                effective_weight_bits
            ),

            "activation_percentile": percentile,

            "baseline_validation_accuracy": (
                baseline_reference["best_validation_accuracy"]
            ),

            "validation_accuracy": accuracy,

            "validation_loss": float(metrics["loss"]),

            "validation_accuracy_drop_pp": (
                baseline_reference["best_validation_accuracy"]
                - accuracy
            ),

            "validation_samples": (
                len(val_loader.dataset)
            ),

            "evaluation_time_seconds": elapsed,

            "baseline_model_bytes": baseline_bytes,

            "model_compression_ratio": (
                baseline_bytes
                / storage["model_bytes"]
            ),

            "model_storage_reduction_pct": (
                100.0 * (
                    1.0
                    - storage["model_bytes"]
                    / baseline_bytes
                )
            ),

            **storage,

            **activation_storage,

            **memory_profile,

            "layer_details": layer_details
        }

        save_experiment_json(
            results,
            result_path
        )

        return results

    finally:

        model.cpu()

        del model

        gc.collect()

        if device.type == "cuda":

            torch.cuda.empty_cache()
