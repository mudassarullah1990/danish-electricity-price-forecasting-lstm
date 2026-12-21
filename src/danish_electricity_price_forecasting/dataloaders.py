"""Create PyTorch DataLoaders for electricity price forecasting."""

import torch
from torch.utils.data import DataLoader, TensorDataset


def create_dataloaders(
    splits: dict,
    *,
    batch_size: int,
    num_workers: int,
) -> dict[str, DataLoader]:
    """Create training, validation, and test DataLoaders."""
    loaders = {}

    for name, (X, y, _) in splits.items():
        dataset = TensorDataset(
            torch.from_numpy(X),
            torch.from_numpy(y),
        )

        loaders[name] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(name == "train"),
            num_workers=num_workers,
        )

    return loaders
