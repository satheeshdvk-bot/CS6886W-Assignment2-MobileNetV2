
import torch

from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from src.config import CONFIG, DATA_DIR
from src.utils import seed_worker


# Reference CIFAR-10 channel statistics.
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


def build_transforms():
    """Define training and evaluation image transforms."""

    train_transform = transforms.Compose([
        transforms.RandomCrop(
            CONFIG.image_size,
            padding=4
        ),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(
            CIFAR10_MEAN,
            CIFAR10_STD
        )
    ])

    eval_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            CIFAR10_MEAN,
            CIFAR10_STD
        )
    ])

    return train_transform, eval_transform


def build_dataloaders(batch_size=None):
    """Create training, validation and test data loaders."""

    batch_size = batch_size or CONFIG.batch_size

    train_transform, eval_transform = build_transforms()

    train_data = datasets.CIFAR10(
        root=str(DATA_DIR),
        train=True,
        download=True,
        transform=train_transform
    )

    # Use a separate dataset instance so that validation
    # images are not subjected to random augmentation.
    val_data = datasets.CIFAR10(
        root=str(DATA_DIR),
        train=True,
        download=False,
        transform=eval_transform
    )

    test_data = datasets.CIFAR10(
        root=str(DATA_DIR),
        train=False,
        download=True,
        transform=eval_transform
    )

    # Generate a fixed training and validation split.
    split_generator = torch.Generator()
    split_generator.manual_seed(CONFIG.seed)

    indices = torch.randperm(
        len(train_data),
        generator=split_generator
    ).tolist()

    val_indices = indices[:CONFIG.validation_size]
    train_indices = indices[CONFIG.validation_size:]

    train_subset = Subset(train_data, train_indices)
    val_subset = Subset(val_data, val_indices)

    loader_generator = torch.Generator()
    loader_generator.manual_seed(CONFIG.seed)

    loader_options = {
        "batch_size": batch_size,
        "num_workers": CONFIG.num_workers,
        "pin_memory": torch.cuda.is_available(),
        "worker_init_fn": seed_worker
    }

    train_loader = DataLoader(
        train_subset,
        shuffle=True,
        generator=loader_generator,
        **loader_options
    )

    val_loader = DataLoader(
        val_subset,
        shuffle=False,
        **loader_options
    )

    test_loader = DataLoader(
        test_data,
        shuffle=False,
        **loader_options
    )

    return train_loader, val_loader, test_loader
