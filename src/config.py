
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TrainingConfig:
    """Configuration for MobileNetV2 baseline training."""

    # Dataset configuration
    num_classes: int = 10
    image_size: int = 32
    validation_size: int = 5000

    # Model configuration
    width_multiplier: float = 1.0
    dropout: float = 0.2
    bn_momentum: float = 0.1
    bn_eps: float = 1e-5

    # Training configuration
    epochs: int = 150
    batch_size: int = 128
    num_workers: int = 2

    # Optimizer configuration
    learning_rate: float = 0.1
    min_learning_rate: float = 1e-5
    momentum: float = 0.9
    weight_decay: float = 5e-4
    label_smoothing: float = 0.1
    warmup_epochs: int = 5

    # Reproducibility
    seed: int = 42


# Resolve paths relative to the project root.
ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT_DIR / "data"
CHECKPOINT_DIR = ROOT_DIR / "checkpoints"
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"

WANDB_PROJECT = "CS6886W-Assignment2"

CONFIG = TrainingConfig()
