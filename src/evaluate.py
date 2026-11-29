
import torch
import torch.nn as nn


@torch.inference_mode()
def evaluate_model(model, data_loader, device):
    """Evaluate classification loss and top-1 accuracy."""

    model.eval()

    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    correct_predictions = 0
    total_samples = 0

    for images, labels in data_loader:

        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        outputs = model(images)
        loss = criterion(outputs, labels)

        batch_size = labels.size(0)

        total_loss += loss.item() * batch_size

        predictions = outputs.argmax(dim=1)

        correct_predictions += (
            predictions == labels
        ).sum().item()

        total_samples += batch_size

    return {
        "loss": total_loss / total_samples,
        "accuracy": 100.0 * correct_predictions / total_samples
    }
