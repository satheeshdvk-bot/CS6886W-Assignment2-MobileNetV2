
import gc
import torch


@torch.inference_mode()
def profile_inference_memory(
    model,
    sample_images,
    device
):
    """Measure incremental GPU tensor allocations."""

    if device.type != "cuda":
        raise ValueError("CUDA device is required")

    # Start with the model and input batch on the CPU.
    model.cpu()

    sample_images = sample_images.cpu()

    gc.collect()

    torch.cuda.empty_cache()

    torch.cuda.synchronize(device)

    initial_bytes = torch.cuda.memory_allocated(
        device
    )

    try:

        model.to(device)

        model.eval()

        torch.cuda.synchronize(device)

        model_resident_bytes = (
            torch.cuda.memory_allocated(device)
            - initial_bytes
        )

        gpu_images = sample_images.to(device)

        torch.cuda.synchronize(device)

        before_inference_bytes = (
            torch.cuda.memory_allocated(device)
        )

        torch.cuda.reset_peak_memory_stats(
            device
        )

        outputs = model(gpu_images)

        torch.cuda.synchronize(device)

        peak_bytes = torch.cuda.max_memory_allocated(
            device
        )

        results = {
            "profile_batch_size": sample_images.shape[0],

            "gpu_model_resident_mb": (
                model_resident_bytes / 1_000_000
            ),

            "gpu_input_mb": (
                gpu_images.numel()
                * gpu_images.element_size()
                / 1_000_000
            ),

            "gpu_peak_inference_mb": (
                peak_bytes - initial_bytes
            ) / 1_000_000,

            "gpu_temporary_inference_mb": (
                peak_bytes - before_inference_bytes
            ) / 1_000_000
        }

        del outputs
        del gpu_images

        return results

    finally:

        # Release model allocations before the next run.
        model.cpu()

        gc.collect()

        torch.cuda.empty_cache()

        torch.cuda.synchronize(device)
