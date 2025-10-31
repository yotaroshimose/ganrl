"""Data loading utilities for MNIST excluding digit 5."""

from typing import List, Tuple

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms


class FilteredMNISTDataset(Dataset):
    """MNIST dataset filtered by digit labels with label remapping."""

    def __init__(
        self,
        base_dataset: datasets.MNIST,
        allowed_digits: List[int],
        remap_labels: bool = True,
    ) -> None:
        """
        Initialize filtered MNIST dataset.

        Args:
            base_dataset: Base MNIST dataset
            allowed_digits: List of digit labels to include (e.g., [0,1,2,3,4,6,7,8,9])
            remap_labels: If True, remap labels to consecutive indices [0,1,2,...,N-1]
        """
        self.base_dataset: datasets.MNIST = base_dataset
        self.allowed_digits: List[int] = allowed_digits
        self.remap_labels: bool = remap_labels

        # Create label mapping: original_label -> new_label
        # e.g., {0:0, 1:1, 2:2, 3:3, 4:4, 6:5, 7:6, 8:7, 9:8}
        if remap_labels:
            self.label_map: dict[int, int] = {
                digit: idx for idx, digit in enumerate(allowed_digits)
            }
        else:
            self.label_map = {digit: digit for digit in allowed_digits}

        # Filter indices by allowed digits
        self.indices: List[int] = []
        for idx in range(len(base_dataset)):
            _, label = base_dataset[idx]
            if label in allowed_digits:
                self.indices.append(idx)

    def __len__(self) -> int:
        """Return the size of the filtered dataset."""
        return len(self.indices)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """
        Get a sample from the filtered dataset.

        Returns:
            Tuple of (image, remapped_label)
        """
        actual_idx: int = self.indices[idx]
        image, original_label = self.base_dataset[actual_idx]

        # Remap label to consecutive indices
        remapped_label = self.label_map[original_label]

        return image, remapped_label


def get_mnist_dataset(train: bool = True, download: bool = True) -> datasets.MNIST:
    """
    Get the MNIST dataset with appropriate transformations.

    Args:
        train: If True, load training dataset, else load test dataset
        download: If True, download the dataset if not present

    Returns:
        MNIST dataset object
    """
    # Define transformations: convert to tensor and normalize
    transform: transforms.Compose = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),  # MNIST mean and std
        ]
    )

    # Load the dataset
    dataset: datasets.MNIST = datasets.MNIST(
        root="./data", train=train, download=download, transform=transform
    )

    return dataset


def get_filtered_mnist_no5(
    train: bool = True,
    download: bool = True,
) -> FilteredMNISTDataset:
    """
    Get MNIST dataset excluding digit 5.

    This ensures the discriminator has no knowledge of digit 5.

    Args:
        train: If True, load training dataset, else load test dataset
        download: If True, download the dataset if not present

    Returns:
        FilteredMNISTDataset excluding digit 5
    """
    # Get base MNIST dataset
    base_dataset: datasets.MNIST = get_mnist_dataset(train=train, download=download)

    # Create filtered dataset excluding digit 5
    dataset: FilteredMNISTDataset = FilteredMNISTDataset(
        base_dataset=base_dataset,
        allowed_digits=[0, 1, 2, 3, 4, 6, 7, 8, 9],  # Exclude 5
    )

    return dataset


def get_filtered_mnist_only5(
    train: bool = True,
    download: bool = True,
) -> FilteredMNISTDataset:
    """
    Get MNIST dataset with ONLY digit 5.

    This is used for training GAN to generate digit 5.

    Args:
        train: If True, load training dataset, else load test dataset
        download: If True, download the dataset if not present

    Returns:
        FilteredMNISTDataset with only digit 5
    """
    # Get base MNIST dataset
    base_dataset: datasets.MNIST = get_mnist_dataset(train=train, download=download)

    # Create filtered dataset with only digit 5
    dataset: FilteredMNISTDataset = FilteredMNISTDataset(
        base_dataset=base_dataset,
        allowed_digits=[5],  # Only digit 5
        remap_labels=False,  # Keep original label 5
    )

    return dataset


class GeneratedSamplesDataset(Dataset):
    """Dataset wrapper for pre-generated samples (e.g., from diffusion model)."""

    def __init__(self, samples: torch.Tensor, label: int = 0) -> None:
        """
        Initialize dataset from pre-generated samples.

        Args:
            samples: Tensor of shape [N, C, H, W] containing generated images
            label: Label to assign to all samples (default: 0 for "fake")
        """
        self.samples = samples
        self.label = label

    def __len__(self) -> int:
        """Return the number of samples."""
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """
        Get a sample from the dataset.

        Returns:
            Tuple of (image, label)
        """
        return self.samples[idx], self.label


class OversampledDataset(Dataset):
    """Dataset wrapper that oversamples the base dataset by repeating samples."""

    def __init__(self, base_dataset: Dataset, oversample_factor: int = 1) -> None:
        """
        Initialize oversampled dataset.

        Args:
            base_dataset: Base dataset to oversample
            oversample_factor: Number of times to repeat the dataset (default: 1, no oversampling)
        """
        self.base_dataset = base_dataset
        self.oversample_factor = oversample_factor
        self.base_length = len(base_dataset)  # type: ignore

    def __len__(self) -> int:
        """Return the oversampled length."""
        return self.base_length * self.oversample_factor

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """
        Get a sample from the oversampled dataset.

        Maps the oversampled index back to the base dataset using modulo.

        Args:
            idx: Index in the oversampled dataset

        Returns:
            Tuple of (image, label)
        """
        # Map oversampled index back to base dataset
        base_idx = idx % self.base_length
        return self.base_dataset[base_idx]


class CombinedDataset(Dataset):
    """Dataset that combines two datasets (e.g., real digit 5 + fake non-5)."""

    def __init__(
        self,
        dataset1: Dataset,
        dataset2: Dataset,
        balance: bool = True,
        label1: int | None = None,
        label2: int | None = None,
    ) -> None:
        """
        Initialize combined dataset.

        Args:
            dataset1: First dataset (e.g., real digit 5)
            dataset2: Second dataset (e.g., generated non-5)
            balance: If True, balance the datasets to have equal size
            label1: If provided, override labels from dataset1 with this value
            label2: If provided, override labels from dataset2 with this value
        """
        self.dataset1 = dataset1
        self.dataset2 = dataset2
        self.len1 = len(dataset1)  # type: ignore
        self.len2 = len(dataset2)  # type: ignore
        self.label1 = label1
        self.label2 = label2

        if balance:
            # Use the minimum length to balance
            self.length = min(self.len1, self.len2) * 2
        else:
            self.length = self.len1 + self.len2

    def __len__(self) -> int:
        """Return the total size of the combined dataset."""
        return self.length

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """
        Get a sample from the combined dataset.

        Alternates between dataset1 and dataset2.

        Returns:
            Tuple of (image, label)
        """
        # Alternate between datasets
        if idx % 2 == 0:
            # Get from dataset1
            actual_idx = (idx // 2) % self.len1
            image, label = self.dataset1[actual_idx]
            # Override label if specified
            if self.label1 is not None:
                label = self.label1
            return image, label
        else:
            # Get from dataset2
            actual_idx = (idx // 2) % self.len2
            image, label = self.dataset2[actual_idx]
            # Override label if specified
            if self.label2 is not None:
                label = self.label2
            return image, label


def create_dataloader(
    dataset: Dataset, batch_size: int = 64, shuffle: bool = True, num_workers: int = 2
) -> DataLoader:
    """
    Create a DataLoader from a dataset.

    Args:
        dataset: PyTorch dataset
        batch_size: Number of samples per batch
        shuffle: Whether to shuffle the data

    Returns:
        DataLoader object
    """
    dataloader: DataLoader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
    )

    return dataloader


def main() -> None:
    """Test data loading."""
    print("=" * 60)
    print("MNIST Dataset (Excluding Digit 5)")
    print("=" * 60)

    # Create datasets
    print("\nLoading MNIST datasets...")
    train_dataset = get_filtered_mnist_no5(train=True, download=True)
    test_dataset = get_filtered_mnist_no5(train=False, download=True)

    print(f"\nTrain dataset: {len(train_dataset)} samples")
    print(f"Test dataset: {len(test_dataset)} samples")

    # Create dataloaders
    train_loader = create_dataloader(train_dataset, batch_size=64, shuffle=True)
    test_loader = create_dataloader(test_dataset, batch_size=64, shuffle=False)

    # Display sample batch
    print("\n" + "-" * 60)
    print("Sample Batch:")
    print("-" * 60)
    batch_images, batch_labels = next(iter(train_loader))
    print(f"Images shape: {batch_images.shape}")
    print(f"Labels: {batch_labels[:10].tolist()}")
    print(f"Unique labels in batch: {sorted(batch_labels.unique().tolist())}")
    print(f"Label 5 present: {5 in batch_labels}")

    print("\n" + "-" * 60)
    print("Label Mapping:")
    print("-" * 60)
    print("Original MNIST digit -> Remapped class index")
    for orig, new in train_dataset.label_map.items():
        print(f"  {orig} -> {new}")
    print(f"\nTotal classes: {len(train_dataset.label_map)}")
    print("=" * 60)


if __name__ == "__main__":
    main()
