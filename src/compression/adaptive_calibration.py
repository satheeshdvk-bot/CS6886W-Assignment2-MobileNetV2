
import torch
import torch.nn as nn


@torch.inference_mode()
def collect_activation_bounds(
    model,
    data_loader,
    device,
    max_batches=32,
    samples_per_batch=2048
):
    """Estimate activation bounds using bounded integer sampling."""

    if max_batches < 1 or samples_per_batch < 1:

        raise ValueError(
            "Invalid calibration configuration"
        )

    samples = {}
    hooks = []

    processed_batches = 0

    def create_hook(name):

        def collect(module, inputs):

            activation = inputs[0].detach().reshape(-1)

            total_elements = activation.numel()

            if total_elements == 0:
                return

            count = min(
                total_elements,
                samples_per_batch
            )

            # Generate exact integer indices on the CPU.
            # This avoids floating-point index rounding.
            indices = torch.arange(
                count,
                dtype=torch.int64
            )

            indices = (
                indices * total_elements
            ) // count

            # Explicitly enforce valid tensor boundaries.
            indices.clamp_(
                min=0,
                max=total_elements - 1
            )

            # Transfer only the bounded index tensor.
            indices = indices.to(
                activation.device
            )

            selected = activation.index_select(
                0,
                indices
            ).float().cpu()

            samples.setdefault(
                name, []
            ).append(selected)

        return collect

    # Register hooks only on layers targeted for compression.
    for name, module in model.named_modules():

        if isinstance(
            module,
            (nn.Conv2d, nn.Linear)
        ):

            hooks.append(
                module.register_forward_pre_hook(
                    create_hook(name)
                )
            )

    try:

        model.to(device)

        model.eval()

        for batch_index, (images, _) in enumerate(
            data_loader
        ):

            if batch_index >= max_batches:
                break

            images = images.to(
                device,
                non_blocking=True
            )

            model(images)

            processed_batches += 1

            if (
                processed_batches == 1
                or processed_batches % 8 == 0
            ):

                print(
                    f"Calibration batch "
                    f"[{processed_batches}/{max_batches}]",
                    flush=True
                )

    finally:

        # Remove hooks regardless of execution outcome.
        for hook in hooks:
            hook.remove()

    if processed_batches == 0:

        raise ValueError(
            "No calibration batches processed"
        )

    bounds = {}

    for name, layer_samples in samples.items():

        values = torch.cat(layer_samples)

        if not torch.isfinite(values).all():

            raise ValueError(
                f"Non-finite activation values: {name}"
            )

        percentiles = {}

        for percentile in (99.0, 99.9, 100.0):

            tail = (
                100.0 - percentile
            ) / 200.0

            lower = torch.quantile(
                values,
                tail
            ).item()

            upper = torch.quantile(
                values,
                1.0 - tail
            ).item()

            # Include zero in the representable range.
            percentiles[str(percentile)] = {

                "min": min(lower, 0.0),

                "max": max(upper, 0.0)
            }

        bounds[name] = percentiles

    # Transfer the model only after successful execution.
    model.cpu()

    return bounds
