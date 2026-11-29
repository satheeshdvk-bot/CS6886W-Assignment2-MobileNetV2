
import argparse
import csv
import math
import random
import shutil
import tempfile
import time

from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import wandb

from src.config import (
    CONFIG,
    CHECKPOINT_DIR,
    RESULTS_DIR,
    WANDB_PROJECT
)
from src.dataset import build_dataloaders
from src.evaluate import evaluate_model
from src.model import build_model
from src.utils import get_device, set_seed


def train_one_epoch(model, data_loader, optimizer,
                    criterion, device):
    """Train the model for one epoch."""

    model.train()

    total_loss = 0.0
    correct_predictions = 0
    total_samples = 0

    for images, labels in data_loader:

        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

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


def get_learning_rate(epoch, total_epochs):
    """Apply linear warm-up followed by cosine decay."""

    warmup_epochs = min(
        CONFIG.warmup_epochs,
        max(1, total_epochs - 1)
    )

    if epoch < warmup_epochs:
        return CONFIG.learning_rate * (
            (epoch + 1) / warmup_epochs
        )

    decay_epochs = max(
        1,
        total_epochs - warmup_epochs - 1
    )

    progress = (epoch - warmup_epochs) / decay_epochs
    progress = min(progress, 1.0)

    cosine_factor = (
        1.0 + math.cos(math.pi * progress)
    ) / 2.0

    return (
        CONFIG.min_learning_rate
        + (
            CONFIG.learning_rate
            - CONFIG.min_learning_rate
        ) * cosine_factor
    )


def update_learning_rate(optimizer, learning_rate):
    """Update the learning rate for all parameter groups."""

    for group in optimizer.param_groups:
        group["lr"] = learning_rate


def save_checkpoint(checkpoint, file_path):
    """Write a checkpoint before replacing the previous copy."""

    temp_path = file_path.with_suffix(".tmp")

    torch.save(checkpoint, temp_path)

    # Avoid leaving a partially written checkpoint.
    temp_path.replace(file_path)


def capture_random_state(train_loader):
    """Capture random states required for epoch-level recovery."""

    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": (
            torch.cuda.get_rng_state_all()
            if torch.cuda.is_available()
            else None
        ),
        "loader": train_loader.generator.get_state()
    }


def restore_random_state(state, train_loader):
    """Restore random states from a training checkpoint."""

    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])

    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all(state["cuda"])

    train_loader.generator.set_state(state["loader"])


def save_history(history, file_path):
    """Store epoch metrics in a reproducible CSV file."""

    if not history:
        return

    with file_path.open("w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=history[0].keys()
        )

        writer.writeheader()
        writer.writerows(history)


WANDB_ENTITY = "cs25m534-iitm"
BACKUP_INTERVAL = 5


def backup_checkpoint(run, run_name, checkpoint_dir, result_dir, epoch):
    """Publish a complete, versioned recovery snapshot and wait for upload."""
    artifact = wandb.Artifact(
        name=f"{run_name}-checkpoint",
        type="model",
        metadata={"epoch": epoch}
    )
    for name in ("latest.pt", "best.pt"):
        artifact.add_file(str(checkpoint_dir / name), name=name)
    artifact.add_file(
        str(result_dir / "training_history.csv"),
        name="training_history.csv"
    )
    logged = run.log_artifact(artifact, aliases=["latest", f"epoch-{epoch}"])
    logged.wait()
    print(f"Cloud checkpoint uploaded: {logged.name} (epoch {epoch})", flush=True)


def restore_cloud_checkpoint(run_name, checkpoint_dir, result_dir):
    """Download our own checkpoint from the last committed artifact."""
    reference = f"{WANDB_ENTITY}/{WANDB_PROJECT}/{run_name}-checkpoint:latest"
    artifact = wandb.Api().artifact(reference, type="model")
    with tempfile.TemporaryDirectory(dir=checkpoint_dir) as temp_dir:
        downloaded = Path(artifact.download(root=temp_dir))
        for name in ("latest.pt", "best.pt", "training_history.csv"):
            if not (downloaded / name).is_file():
                raise FileNotFoundError(downloaded / name)
        # Install latest.pt last so it acts as the local completion marker.
        shutil.copy2(downloaded / "training_history.csv", result_dir / "training_history.csv")
        for name in ("best.pt", "latest.pt"):
            (downloaded / name).replace(checkpoint_dir / name)
    print(f"Cloud checkpoint restored: {reference}", flush=True)


def train(epochs, run_name, resume, wandb_mode, stop_after=None):
    """Execute baseline training and checkpoint management."""

    set_seed(CONFIG.seed)

    device = get_device()

    train_loader, val_loader, _ = build_dataloaders()

    model = build_model().to(device)

    criterion = nn.CrossEntropyLoss(
        label_smoothing=CONFIG.label_smoothing
    )

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=CONFIG.learning_rate,
        momentum=CONFIG.momentum,
        weight_decay=CONFIG.weight_decay
    )

    checkpoint_dir = CHECKPOINT_DIR / run_name
    result_dir = RESULTS_DIR / run_name

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)

    latest_checkpoint = checkpoint_dir / "latest.pt"
    best_checkpoint = checkpoint_dir / "best.pt"

    start_epoch = 0
    best_accuracy = -1.0
    history = []
    run_id = None
    checkpoint = None
    end_epoch = epochs if stop_after is None else stop_after

    # Keep the smoke test and full training runs independent.
    if latest_checkpoint.exists() and not resume:
        raise FileExistsError(
            f"Checkpoint already exists: {latest_checkpoint}. "
            "Use --resume or choose another run name."
        )

    if resume:

        if not latest_checkpoint.is_file() or not best_checkpoint.is_file():
            if wandb_mode != "online":
                raise FileNotFoundError("Local checkpoint incomplete; cloud recovery requires online mode.")
            restore_cloud_checkpoint(run_name, checkpoint_dir, result_dir)

        # Only load checkpoints created by our own program.
        checkpoint = torch.load(
            latest_checkpoint,
            map_location="cpu",
            weights_only=False
        )

        if checkpoint["total_epochs"] != epochs:
            raise ValueError(
                "Resume with the original epoch count."
            )

        if checkpoint["config"] != asdict(CONFIG):
            raise ValueError(
                "Training configuration has changed."
            )

        model.load_state_dict(
            checkpoint["model_state"]
        )

        optimizer.load_state_dict(
            checkpoint["optimizer_state"]
        )

        start_epoch = checkpoint["epoch"] + 1

        best_accuracy = checkpoint["best_accuracy"]
        history = checkpoint["history"]
        run_id = checkpoint["wandb_run_id"]

        print(
            f"Resuming from epoch {start_epoch + 1}"
        )

    if start_epoch >= epochs:
        save_history(history, result_dir / "training_history.csv")
        print("Training has already completed.")
        return

    if end_epoch <= start_epoch:
        raise ValueError("--stop-after must exceed the completed epoch count.")

    run_config = {
        **asdict(CONFIG),
        "epochs": epochs,
        "architecture": "MobileNetV2",
        "weight_bits": 32,
        "activation_bits": 32,
        "precision": "FP32",
        "resumed_from_run_id": run_id,
        "resumed_from_epoch": start_epoch
    }

    run = wandb.init(
        entity=WANDB_ENTITY,
        project=WANDB_PROJECT,
        name=run_name if not resume else f"{run_name}-resume-{start_epoch}",
        group=run_name,
        config=run_config,
        mode=wandb_mode,
        dir=str(result_dir),
        tags=["baseline", "mobilenetv2", "cifar10"]
    )

    print("Device:", device)
    print("Training epochs:", epochs)
    print("Training samples:", len(train_loader.dataset))
    print("Validation samples:", len(val_loader.dataset))

    try:

        # A recovery run gets its own ID: the crashed run may contain
        # metrics beyond the last durable checkpoint. Replay only saved history.
        if checkpoint is not None:
            for record in history:
                run.log(record, step=record["epoch"])
            restore_random_state(checkpoint["random_state"], train_loader)

        for epoch in range(start_epoch, end_epoch):

            start_time = time.perf_counter()

            learning_rate = get_learning_rate(
                epoch, epochs
            )

            update_learning_rate(
                optimizer, learning_rate
            )

            train_metrics = train_one_epoch(
                model,
                train_loader,
                optimizer,
                criterion,
                device
            )

            val_metrics = evaluate_model(
                model,
                val_loader,
                device
            )

            elapsed_time = (
                time.perf_counter() - start_time
            )

            metrics = {
                "epoch": epoch + 1,
                "learning_rate": learning_rate,
                "train_loss": train_metrics["loss"],
                "train_accuracy": train_metrics["accuracy"],
                "val_loss": val_metrics["loss"],
                "val_accuracy": val_metrics["accuracy"],
                "epoch_time_seconds": elapsed_time
            }

            history.append(metrics)

            # Select the best checkpoint using validation
            # accuracy rather than test accuracy.
            improved = (
                val_metrics["accuracy"] > best_accuracy
            )

            if improved:
                best_accuracy = val_metrics["accuracy"]

            checkpoint = {
                "epoch": epoch,
                "total_epochs": epochs,
                "config": asdict(CONFIG),
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "best_accuracy": best_accuracy,
                "history": history,
                "wandb_run_id": run.id,
                "random_state": capture_random_state(
                    train_loader
                )
            }

            if improved:

                save_checkpoint(
                    {
                        "epoch": epoch,
                        "model_state": model.state_dict(),
                        "val_accuracy": best_accuracy,
                        "config": asdict(CONFIG)
                    },
                    best_checkpoint
                )

            save_checkpoint(
                checkpoint,
                latest_checkpoint
            )

            save_history(
                history,
                result_dir / "training_history.csv"
            )

            run.log(metrics, step=epoch + 1)

            print(
                f"Epoch [{epoch + 1:03d}/{epochs:03d}] | "
                f"LR: {learning_rate:.6f} | "
                f"Train Loss: {metrics['train_loss']:.4f} | "
                f"Train Acc: {metrics['train_accuracy']:.2f}% | "
                f"Val Loss: {metrics['val_loss']:.4f} | "
                f"Val Acc: {metrics['val_accuracy']:.2f}% | "
                f"Best: {best_accuracy:.2f}% | "
                f"Time: {elapsed_time:.1f}s",
                flush=True
            )

            completed_epoch = epoch + 1
            if wandb_mode == "online" and (
                completed_epoch == 1
                or completed_epoch % BACKUP_INTERVAL == 0
                or completed_epoch == end_epoch
            ):
                backup_checkpoint(
                    run, run_name, checkpoint_dir, result_dir, completed_epoch
                )

        run.summary["best_val_accuracy"] = best_accuracy

        print(
            f"\nBest validation accuracy: "
            f"{best_accuracy:.2f}%"
        )

        print("Best model:", best_checkpoint)

    finally:
        run.finish()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train MobileNetV2 on CIFAR-10"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=CONFIG.epochs
    )

    parser.add_argument(
        "--run-name",
        default="baseline"
    )

    parser.add_argument(
        "--resume",
        action="store_true"
    )

    parser.add_argument(
        "--wandb-mode",
        choices=["online", "offline", "disabled"],
        default="online"
    )

    parser.add_argument(
        "--stop-after", type=int, default=None,
        help="Stop after this absolute epoch without changing the LR schedule."
    )

    return parser.parse_args()


if __name__ == "__main__":

    args = parse_args()

    if args.epochs < 1:
        raise ValueError("Epoch count must be positive.")

    if args.stop_after is not None and not 1 <= args.stop_after <= args.epochs:
        raise ValueError("--stop-after must be between 1 and --epochs.")

    train(
        epochs=args.epochs,
        run_name=args.run_name,
        resume=args.resume,
        wandb_mode=args.wandb_mode,
        stop_after=args.stop_after
    )
