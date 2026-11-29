
import json
import random
from pathlib import Path

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Initialize random number generators for reproducibility."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Reduce variability caused by cuDNN algorithm selection.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Select the available computation device."""

    if torch.cuda.is_available():
        return torch.device("cuda:0")

    return torch.device("cpu")


def seed_worker(worker_id: int) -> None:
    """Initialize random seeds for data loader workers."""

    worker_seed = torch.initial_seed() % (2 ** 32)

    np.random.seed(worker_seed)
    random.seed(worker_seed)


def save_json(data: dict, file_path: Path) -> None:
    """Save experiment configuration or results as JSON."""

    file_path.parent.mkdir(parents=True, exist_ok=True)

    with file_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)


def count_parameters(model: torch.nn.Module) -> int:
    """Return the total number of model parameters."""

    return sum(parameter.numel()
               for parameter in model.parameters())
