
import time

import torch
import torch.nn as nn


def train_qat_epoch(
    model,
    data_loader,
    optimizer,
    criterion,
    device
):
    """Fine-tune the QAT model with numerical safeguards."""

    model.train()

    # Preserve pretrained BatchNorm running statistics.
    for module in model.modules():

        if isinstance(module, nn.BatchNorm2d):

            module.eval()

    trainable_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    running_loss = 0.0
    correct = 0
    total = 0

    start_time = time.perf_counter()

    for batch_index, (images, labels) in enumerate(
        data_loader,
        start=1
    ):

        images = images.to(
            device,
            non_blocking=True
        )

        labels = labels.to(
            device,
            non_blocking=True
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        outputs = model(images)

        # Reject non-finite model outputs.
        if not torch.isfinite(
            outputs.detach()
        ).all().item():

            raise FloatingPointError(
                f"Non-finite output at batch {batch_index}"
            )

        loss = criterion(
            outputs,
            labels
        )

        # Detach before performing numerical validation.
        if not torch.isfinite(
            loss.detach()
        ).item():

            raise FloatingPointError(
                f"Non-finite loss at batch {batch_index}"
            )

        loss.backward()

        # Limit the gradient norm before updating weights.
        gradient_norm = torch.nn.utils.clip_grad_norm_(
            trainable_parameters,
            max_norm=1.0,
            error_if_nonfinite=True
        )

        optimizer.step()

        batch_size = labels.size(0)

        running_loss += (
            loss.item() * batch_size
        )

        correct += (
            outputs.argmax(dim=1) == labels
        ).sum().item()

        total += batch_size

        if (
            batch_index == 1
            or batch_index % 50 == 0
            or batch_index == len(data_loader)
        ):

            print(
                f"Batch [{batch_index:03d}/"
                f"{len(data_loader):03d}] | "
                f"Loss: {running_loss / total:.4f} | "
                f"Accuracy: {100.0 * correct / total:.2f}% | "
                f"Gradient norm: {gradient_norm.item():.4f}",
                flush=True
            )

    # Validate all model tensors before checkpointing.
    with torch.no_grad():

        for name, tensor in model.state_dict().items():

            if not torch.isfinite(
                tensor.detach()
            ).all().item():

                raise FloatingPointError(
                    f"Non-finite model tensor: {name}"
                )

    if total == 0:

        raise ValueError(
            "No training samples processed"
        )

    return {

        "train_loss": running_loss / total,

        "train_accuracy": (
            100.0 * correct / total
        ),

        "training_time_seconds": (
            time.perf_counter() - start_time
        )
    }
