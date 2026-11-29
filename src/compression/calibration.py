
import torch
import torch.nn as nn


@torch.inference_mode()
def calibrate_activations(
    model,
    data_loader,
    device,
    max_batches=32
):
    """Collect maximum absolute input activation values."""

    activation_ranges = {}

    activation_elements = {}

    hooks = []

    def create_hook(layer_name):

        def collect_statistics(module, inputs):

            activation = inputs[0].detach()

            maximum = activation.abs().amax().item()

            previous = activation_ranges.get(
                layer_name,
                0.0
            )

            activation_ranges[layer_name] = max(
                previous,
                maximum
            )

            # Record the largest activation tensor observed.
            activation_elements[layer_name] = max(
                activation_elements.get(layer_name, 0),
                activation.numel()
            )

        return collect_statistics

    for name, module in model.named_modules():

        if isinstance(module, (nn.Conv2d, nn.Linear)):

            hooks.append(
                module.register_forward_pre_hook(
                    create_hook(name)
                )
            )

    model.eval()

    processed_batches = 0

    try:

        for batch_index, (images, _) in enumerate(data_loader):

            if batch_index >= max_batches:
                break

            images = images.to(
                device,
                non_blocking=True
            )

            model(images)

            processed_batches += 1

    finally:

        # Hooks must not remain attached after calibration.
        for hook in hooks:
            hook.remove()

    if processed_batches == 0:
        raise ValueError("No calibration batches processed")

    return {
        "ranges": activation_ranges,
        "elements": activation_elements,
        "calibration_batches": processed_batches
    }
