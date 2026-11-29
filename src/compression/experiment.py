
import gc
import json
import time

from dataclasses import asdict

import torch
import wandb

from src.evaluate import evaluate_model

from src.compression.compress_model import (
    compress_model
)

from src.compression.memory import (
    measure_model_storage,
    measure_activation_storage
)

from src.compression.profiling import (
    profile_inference_memory
)


def save_experiment_json(results, file_path):
    """Save experiment results using atomic replacement."""

    file_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_path = file_path.with_suffix(".tmp")

    with temporary_path.open("w") as file:

        json.dump(
            results,
            file,
            indent=4,
            allow_nan=False
        )

    temporary_path.replace(file_path)


def reset_activation_counters(model):
    """Reset activation measurement counters."""

    from src.compression.layers import CompressedLayer

    for module in model.modules():

        if isinstance(module, CompressedLayer):

            module.original_activation_bytes = 0

            module.packed_activation_bytes = 0

            module.peak_original_activation_bytes = 0

            module.peak_packed_activation_bytes = 0


def run_compression_experiment(
    experiment_name,
    compression_config,
    baseline_model,
    baseline_reference,
    calibration_ranges,
    val_loader,
    profile_images,
    device,
    output_dir
):
    """Evaluate one independent compression configuration."""

    result_path = output_dir / (
        experiment_name + ".json"
    )

    config_dict = asdict(compression_config)

    # Avoid repeating an experiment that has already completed.
    if result_path.is_file():

        with result_path.open("r") as file:
            existing_results = json.load(file)

        if existing_results["config"] != config_dict:

            raise ValueError(
                f"Configuration mismatch: {experiment_name}"
            )

        print(
            f"Using saved results: {experiment_name}"
        )

        return existing_results

    compressed_model = None

    # Avoid holding both complete models in GPU memory.
    baseline_model.cpu()

    gc.collect()

    if device.type == "cuda":
        torch.cuda.empty_cache()

    try:

        compressed_model, layer_details = compress_model(
            baseline_model,
            compression_config,
            calibration_ranges
        )

        compressed_model = compressed_model.to(device)

        compressed_model.eval()

        model_storage = measure_model_storage(
            compressed_model
        )

        reset_activation_counters(
            compressed_model
        )

        if device.type == "cuda":
            torch.cuda.synchronize(device)

        start_time = time.perf_counter()

        # Use validation data for compression development.
        with torch.inference_mode():

            validation_metrics = evaluate_model(
                compressed_model,
                val_loader,
                device
            )

        if device.type == "cuda":
            torch.cuda.synchronize(device)

        evaluation_time = (
            time.perf_counter() - start_time
        )

        activation_storage = measure_activation_storage(
            compressed_model
        )

        # Preserve activation measurements before profiling,
        # since profiling performs an additional forward pass.
        if device.type == "cuda":

            memory_profile = profile_inference_memory(
                compressed_model,
                profile_images,
                device
            )

        else:

            memory_profile = {}

        baseline_bytes = baseline_reference["model_bytes"]

        compressed_bytes = model_storage["model_bytes"]

        validation_accuracy = float(
            validation_metrics["accuracy"]
        )

        baseline_accuracy = float(
            baseline_reference["best_validation_accuracy"]
        )

        results = {
            "experiment": experiment_name,

            "compression_method": (
                "custom_symmetric_bitpacking"
            ),

            "config": config_dict,

            "weight_bits": compression_config.weight_bits,

            "activation_bits": (
                compression_config.activation_bits
            ),

            "baseline_validation_accuracy": (
                baseline_accuracy
            ),

            "validation_accuracy": validation_accuracy,

            "validation_loss": float(
                validation_metrics["loss"]
            ),

            "validation_accuracy_drop_pp": (
                baseline_accuracy - validation_accuracy
            ),

            "validation_samples": len(
                val_loader.dataset
            ),

            "evaluation_time_seconds": evaluation_time,

            "baseline_model_bytes": baseline_bytes,

            "model_compression_ratio": (
                baseline_bytes / compressed_bytes
            ),

            "model_storage_reduction_pct": (
                100.0 * (
                    1.0 - compressed_bytes / baseline_bytes
                )
            ),

            **model_storage,

            **activation_storage,

            **memory_profile,

            "layer_details": layer_details
        }

        # Preserve results before attempting cloud logging.
        save_experiment_json(
            results,
            result_path
        )

        return results

    finally:

        if compressed_model is not None:

            compressed_model.cpu()

            del compressed_model

        gc.collect()

        if device.type == "cuda":
            torch.cuda.empty_cache()


def log_experiment_to_wandb(
    results,
    project,
    output_dir
):
    """Log experiment metrics and preserve result artifact."""

    experiment_name = results["experiment"]

    result_path = output_dir / (
        experiment_name + ".json"
    )

    marker_path = output_dir / (
        experiment_name + ".logged"
    )

    # Skip cloud logging if the result was already uploaded.
    if marker_path.is_file():

        print(
            f"W&B upload already completed: {experiment_name}"
        )

        return

    with wandb.init(
        project=project,
        name=experiment_name,
        job_type="compression",
        group="compression-comparison",
        mode="online",
        config={
            "architecture": "MobileNetV2",
            "dataset": "CIFAR-10",
            "compression_method": (
                results["compression_method"]
            ),
            **results["config"]
        },
        tags=[
            "compression",
            "custom-quantization",
            "bit-packing"
        ]
    ) as run:

        # Log numeric metrics using consistent metric names.
        metrics = {
            key: value
            for key, value in results.items()
            if isinstance(value, (int, float))
            and not isinstance(value, bool)
        }

        run.log(metrics)

        run.summary.update(metrics)

        # Preserve the small JSON result outside Kaggle.
        artifact = wandb.Artifact(
            name=f"{experiment_name}-result",
            type="compression-result"
        )

        artifact.add_file(
            str(result_path)
        )

        uploaded_artifact = run.log_artifact(
            artifact
        )

        uploaded_artifact.wait()

        print(
            "Cloud result uploaded:",
            uploaded_artifact.name
        )

    # Mark the experiment only after successful cloud logging.
    marker_path.write_text("completed\n")

    print(
        f"W&B logging completed: {experiment_name}"
    )
