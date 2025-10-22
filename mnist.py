from typing import List, Optional, Tuple

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms


def add_gaussian_noise(tensor: torch.Tensor, noise_std: float = 0.1) -> torch.Tensor:
    """
    Add Gaussian noise to normalized tensor.

    Args:
        tensor: Input image tensor (assumed to be normalized with variance ~1)
        noise_std: Standard deviation of Gaussian noise (default: 0.1 for 10x smaller than unit variance)

    Returns:
        Noisy image tensor
    """
    # Generate and add Gaussian noise
    noise: torch.Tensor = torch.randn_like(tensor) * noise_std
    noisy_tensor: torch.Tensor = tensor + noise

    return noisy_tensor


class FilteredMNISTDataset(Dataset):
    """MNIST dataset filtered by digit labels."""

    def __init__(
        self,
        base_dataset: datasets.MNIST,
        allowed_digits: List[int],
        max_samples: Optional[int] = None,
    ) -> None:
        """
        Initialize filtered MNIST dataset.

        Args:
            base_dataset: Base MNIST dataset
            allowed_digits: List of digit labels to include (e.g., [0,1,2,3,4,5,6])
            max_samples: Maximum number of samples to include (for small-sample scenarios)
        """
        self.base_dataset: datasets.MNIST = base_dataset
        self.allowed_digits: List[int] = allowed_digits

        # Filter indices by allowed digits
        self.indices: List[int] = []
        for idx in range(len(base_dataset)):
            _, label = base_dataset[idx]
            if label in allowed_digits:
                self.indices.append(idx)

        # Limit to max_samples if specified
        if max_samples is not None and max_samples < len(self.indices):
            self.indices = self.indices[:max_samples]

    def __len__(self) -> int:
        """Return the size of the filtered dataset."""
        return len(self.indices)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """Get a sample from the filtered dataset."""
        actual_idx: int = self.indices[idx]
        return self.base_dataset[actual_idx]


class NoisySegmentationDataset(Dataset):
    """Paired dataset of noisy images and clean segmentation masks."""

    def __init__(
        self,
        base_dataset: Dataset,
        noise_std: float = 0.1,
        threshold: float = 0.5,
    ) -> None:
        """
        Initialize the noisy segmentation dataset.

        Args:
            base_dataset: Base MNIST dataset (should be normalized)
            noise_std: Standard deviation of Gaussian noise to add
            threshold: Threshold value for binarizing the clean image
        """
        self.base_dataset: Dataset = base_dataset
        self.noise_std: float = noise_std
        self.threshold: float = threshold

    def __len__(self) -> int:
        """Return the size of the dataset."""
        return len(self.base_dataset)  # type: ignore

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        """
        Get a sample from the dataset.

        Args:
            idx: Index of the sample

        Returns:
            Tuple of (noisy_image, segmentation_mask, label)
        """
        # Get the clean image and label from base dataset
        clean_image: torch.Tensor
        label: int
        clean_image, label = self.base_dataset[idx]

        # Create noisy image
        noisy_image: torch.Tensor = add_gaussian_noise(
            clean_image, noise_std=self.noise_std
        )

        # Create binary segmentation mask by thresholding the clean image
        mask: torch.Tensor = (clean_image > self.threshold).float()

        return noisy_image, mask, label


def get_mnist_dataset(
    train: bool = True, download: bool = True, add_noise: bool = True
) -> datasets.MNIST:
    """
    Get the MNIST dataset with appropriate transformations.

    Args:
        train: If True, load training dataset, else load test dataset
        download: If True, download the dataset if not present
        add_noise: If True, add Gaussian noise to images

    Returns:
        MNIST dataset object
    """
    # Define transformations: convert to tensor and normalize
    transform_list: list = [
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),  # MNIST mean and std
    ]

    # Don't add noise here - we'll handle it in NoisySegmentationDataset
    transform: transforms.Compose = transforms.Compose(transform_list)

    # Load the dataset
    dataset: datasets.MNIST = datasets.MNIST(
        root="./data", train=train, download=download, transform=transform
    )

    return dataset


def get_filtered_mnist_datasets(
    train: bool = True,
    download: bool = True,
    digits_0_6_samples: Optional[int] = None,
    digits_7_9_samples: Optional[int] = None,
) -> Tuple[FilteredMNISTDataset, FilteredMNISTDataset]:
    """
    Get MNIST datasets filtered for 0-6 and 7-9 digits separately.

    Args:
        train: If True, load training dataset, else load test dataset
        download: If True, download the dataset if not present
        digits_0_6_samples: Maximum samples for 0-6 dataset (None = all samples)
        digits_7_9_samples: Maximum samples for 7-9 dataset (None = all samples)

    Returns:
        Tuple of (dataset_0_6, dataset_7_9)
    """
    # Get base MNIST dataset
    base_dataset: datasets.MNIST = get_mnist_dataset(
        train=train, download=download, add_noise=False
    )

    # Create filtered datasets
    dataset_0_6: FilteredMNISTDataset = FilteredMNISTDataset(
        base_dataset=base_dataset,
        allowed_digits=[0, 1, 2, 3, 4, 5, 6],
        max_samples=digits_0_6_samples,
    )

    dataset_7_9: FilteredMNISTDataset = FilteredMNISTDataset(
        base_dataset=base_dataset,
        allowed_digits=[7, 8, 9],
        max_samples=digits_7_9_samples,
    )

    return dataset_0_6, dataset_7_9


def create_balanced_small_sample(
    base_dataset: datasets.MNIST,
    samples_per_digit: int,
    allowed_digits: List[int],
) -> FilteredMNISTDataset:
    """
    Create a balanced small sample dataset with exactly N samples per digit.

    This ensures balanced representation across digits for few-shot learning.

    Args:
        base_dataset: Base MNIST dataset
        samples_per_digit: Number of samples per digit (e.g., 4)
        allowed_digits: List of digits to include (e.g., [7, 8, 9])

    Returns:
        FilteredMNISTDataset with balanced samples

    Example:
        >>> dataset = create_balanced_small_sample(mnist_train, 4, [7, 8, 9])
        >>> len(dataset)  # 12 samples (4 per digit × 3 digits)
        12
    """
    # Collect indices for each digit
    digit_indices: dict[int, List[int]] = {digit: [] for digit in allowed_digits}

    for idx in range(len(base_dataset)):
        _, label = base_dataset[idx]
        if label in allowed_digits:
            digit_indices[label].append(idx)

    # Select exactly samples_per_digit from each digit
    selected_indices: List[int] = []
    for digit in allowed_digits:
        indices: List[int] = digit_indices[digit][:samples_per_digit]
        if len(indices) < samples_per_digit:
            raise ValueError(
                f"Not enough samples for digit {digit}. "
                f"Requested {samples_per_digit}, found {len(indices)}"
            )
        selected_indices.extend(indices)

    # Create filtered dataset with selected indices
    filtered_dataset: FilteredMNISTDataset = FilteredMNISTDataset.__new__(
        FilteredMNISTDataset
    )
    filtered_dataset.base_dataset = base_dataset
    filtered_dataset.allowed_digits = allowed_digits
    filtered_dataset.indices = selected_indices

    return filtered_dataset


def create_split_datasets(
    noise_std: float = 0.1,
    threshold: float = 0.5,
    train: bool = True,
    download: bool = True,
    small_sample_size: Optional[int] = 100,
) -> Tuple[NoisySegmentationDataset, NoisySegmentationDataset]:
    """
    Create training datasets for domain adaptation scenario.

    Returns datasets for:
    - Full 0-6 digits (source domain)
    - Small sample 7-9 digits (target domain for adaptation)

    Args:
        noise_std: Standard deviation of Gaussian noise
        threshold: Threshold for binarizing segmentation masks
        train: If True, use training set, else use test set
        download: If True, download dataset if not present
        small_sample_size: Number of samples for 7-9 adaptation set (None = all samples)

    Returns:
        Tuple of (dataset_0_6_full, dataset_7_9_small)
    """
    # Get filtered base datasets
    base_0_6, base_7_9 = get_filtered_mnist_datasets(
        train=train,
        download=download,
        digits_0_6_samples=None,  # Full dataset for 0-6
        digits_7_9_samples=small_sample_size,  # Limited samples for 7-9
    )

    # Wrap in noisy segmentation datasets
    dataset_0_6: NoisySegmentationDataset = NoisySegmentationDataset(
        base_dataset=base_0_6, noise_std=noise_std, threshold=threshold
    )

    dataset_7_9: NoisySegmentationDataset = NoisySegmentationDataset(
        base_dataset=base_7_9, noise_std=noise_std, threshold=threshold
    )

    return dataset_0_6, dataset_7_9


class SegmentationCollator:
    """Custom collator for segmentation dataset."""

    def __init__(self) -> None:
        """Initialize the collator."""
        pass

    def __call__(
        self, batch: List[Tuple[torch.Tensor, torch.Tensor, int]]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Collate a batch of samples.

        Args:
            batch: List of tuples (noisy_image, mask, label)

        Returns:
            Tuple of (batched_noisy_images, batched_masks, batched_labels)
        """
        # Separate the batch into components
        noisy_images: List[torch.Tensor] = []
        masks: List[torch.Tensor] = []
        labels: List[int] = []

        for noisy_img, mask, label in batch:
            noisy_images.append(noisy_img)
            masks.append(mask)
            labels.append(label)

        # Stack tensors into batches
        batched_noisy_images: torch.Tensor = torch.stack(noisy_images, dim=0)
        batched_masks: torch.Tensor = torch.stack(masks, dim=0)
        batched_labels: torch.Tensor = torch.tensor(labels, dtype=torch.long)

        return batched_noisy_images, batched_masks, batched_labels


def create_dataloader(
    dataset: Dataset, batch_size: int = 64, shuffle: bool = True
) -> DataLoader:
    """
    Create a DataLoader from a dataset with custom collator.

    Args:
        dataset: PyTorch dataset
        batch_size: Number of samples per batch
        shuffle: Whether to shuffle the data

    Returns:
        DataLoader object
    """
    collator: SegmentationCollator = SegmentationCollator()

    dataloader: DataLoader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=2,
        pin_memory=True,
        collate_fn=collator,
    )

    return dataloader


def visualize_samples(dataset: NoisySegmentationDataset, num_samples: int = 5) -> None:
    """
    Visualize noisy images and their corresponding segmentation masks.

    Args:
        dataset: NoisySegmentationDataset to visualize
        num_samples: Number of samples to visualize
    """
    fig, axes = plt.subplots(num_samples, 2, figsize=(8, num_samples * 4))

    if num_samples == 1:
        axes = axes.reshape(1, -1)

    for i in range(num_samples):
        noisy_image: torch.Tensor
        mask: torch.Tensor
        label: int
        noisy_image, mask, label = dataset[i]

        # Convert tensors to numpy and remove channel dimension
        noisy_np = noisy_image.squeeze().numpy()
        mask_np = mask.squeeze().numpy()

        # Plot noisy image
        axes[i, 0].imshow(noisy_np, cmap="gray")
        axes[i, 0].set_title(f"Noisy Image (Label: {label})")
        axes[i, 0].axis("off")

        # Plot segmentation mask
        axes[i, 1].imshow(mask_np, cmap="gray")
        axes[i, 1].set_title("Segmentation Mask (Binary)")
        axes[i, 1].axis("off")

    plt.tight_layout()
    plt.savefig("noisy_segmentation_samples.png", dpi=150, bbox_inches="tight")
    print("\nVisualization saved to 'noisy_segmentation_samples.png'")
    plt.close()


def main() -> None:
    print("=" * 60)
    print("MNIST Dataset Split Demo: 0-6 (source) vs 7-9 (target)")
    print("=" * 60)

    # Create split datasets for domain adaptation
    print("\nCreating split datasets...")
    dataset_0_6, dataset_7_9 = create_split_datasets(
        noise_std=0.1,
        threshold=0.5,
        train=True,
        download=True,
        small_sample_size=100,  # Only 100 samples for 7-9 adaptation
    )

    print(f"\n[Source Domain] Digits 0-6 dataset: {len(dataset_0_6)} samples")
    print(
        f"[Target Domain] Digits 7-9 dataset: {len(dataset_7_9)} samples (small sample)"
    )

    # Create dataloaders
    loader_0_6: DataLoader = create_dataloader(dataset_0_6, batch_size=64, shuffle=True)
    loader_7_9: DataLoader = create_dataloader(dataset_7_9, batch_size=32, shuffle=True)

    # Display sample batches from each dataset
    print("\n" + "-" * 60)
    print("Source Domain (0-6) Sample Batch:")
    print("-" * 60)
    batch_0_6 = next(iter(loader_0_6))
    noisy_images_0_6, masks_0_6, labels_0_6 = batch_0_6
    print(f"Noisy images shape: {noisy_images_0_6.shape}")
    print(f"Masks shape: {masks_0_6.shape}")
    print(f"Labels: {labels_0_6[:10].tolist()}")
    print(f"Unique labels in batch: {sorted(labels_0_6.unique().tolist())}")

    print("\n" + "-" * 60)
    print("Target Domain (7-9) Sample Batch:")
    print("-" * 60)
    batch_7_9 = next(iter(loader_7_9))
    noisy_images_7_9, masks_7_9, labels_7_9 = batch_7_9
    print(f"Noisy images shape: {noisy_images_7_9.shape}")
    print(f"Masks shape: {masks_7_9.shape}")
    print(f"Labels: {labels_7_9[:10].tolist()}")
    print(f"Unique labels in batch: {sorted(labels_7_9.unique().tolist())}")

    # Visualize samples from both domains
    print("\n" + "-" * 60)
    print("Visualizing samples...")
    print("-" * 60)
    visualize_samples(dataset_0_6, num_samples=3)
    print("\nUse case:")
    print("1. Train model on full 0-6 dataset (source domain)")
    print("2. Adapt model to 7-9 digits using only 100 samples (target domain)")
    print("3. Evaluate on full 7-9 test set to measure adaptation performance")
    print("=" * 60)


if __name__ == "__main__":
    main()
