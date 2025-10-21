from typing import List, Tuple

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader, Dataset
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


class NoisySegmentationDataset(Dataset):
    """Paired dataset of noisy images and clean segmentation masks."""

    def __init__(
        self,
        base_dataset: datasets.MNIST,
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
        self.base_dataset: datasets.MNIST = base_dataset
        self.noise_std: float = noise_std
        self.threshold: float = threshold

    def __len__(self) -> int:
        """Return the size of the dataset."""
        return len(self.base_dataset)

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
    print("Loading MNIST dataset...")

    # Get base MNIST dataset (normalized, no noise added yet)
    base_train_dataset: datasets.MNIST = get_mnist_dataset(train=True, add_noise=False)
    print(f"Base training dataset loaded: {len(base_train_dataset)} samples")

    # Create paired noisy segmentation dataset
    train_dataset: NoisySegmentationDataset = NoisySegmentationDataset(
        base_dataset=base_train_dataset, noise_std=0.1, threshold=0.5
    )
    print(f"Noisy segmentation dataset created: {len(train_dataset)} samples")

    # Visualize 5 samples
    print("\nVisualizing 5 sample pairs...")
    visualize_samples(train_dataset, num_samples=5)

    # Create dataloader for batch processing
    train_loader: DataLoader = create_dataloader(
        train_dataset, batch_size=64, shuffle=True
    )

    # Display a sample batch
    noisy_images: torch.Tensor
    masks: torch.Tensor
    labels: torch.Tensor
    batch_data = next(iter(train_loader))
    noisy_images, masks, labels = batch_data
    print(f"\nSample batch - Noisy images shape: {noisy_images.shape}")
    print(f"Sample batch - Masks shape: {masks.shape}")
    print(f"Sample batch - Labels shape: {labels.shape}")
    print(f"Sample labels: {labels[:10].tolist()}")


if __name__ == "__main__":
    main()
