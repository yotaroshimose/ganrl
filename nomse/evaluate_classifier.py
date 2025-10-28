"""Evaluation script for classifier - can evaluate real or generated samples."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from nomse.data import get_filtered_mnist_no5
from nomse.lm_classifier import ClassifierModule


def evaluate_on_dataset(
    checkpoint_path: str,
    use_real_data: bool = True,
    generated_samples_path: str | None = None,
) -> dict[str, float]:
    """
    Evaluate classifier on real or generated data.

    Args:
        checkpoint_path: Path to classifier checkpoint
        use_real_data: If True, evaluate on real MNIST validation set
        generated_samples_path: Path to generated samples (if use_real_data=False)

    Returns:
        Dictionary with accuracy and loss
    """
    print("=" * 60)
    print("Classifier Evaluation")
    print("=" * 60)

    # Load classifier
    print(f"\nLoading classifier from: {checkpoint_path}")
    model = ClassifierModule.load_from_checkpoint(checkpoint_path)
    model.eval()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    print(f"Model loaded on device: {device}")

    # Load data
    if use_real_data:
        print("\nEvaluating on REAL MNIST validation set...")
        val_dataset = get_filtered_mnist_no5(train=False, download=True)
        dataloader = DataLoader(val_dataset, batch_size=128, shuffle=False)
    else:
        if generated_samples_path is None:
            raise ValueError("Must provide generated_samples_path when use_real_data=False")

        print(f"\nEvaluating on GENERATED samples from: {generated_samples_path}")
        # Load generated samples (assumed to be a .pt or .npy file)
        if generated_samples_path.endswith(".pt"):
            data = torch.load(generated_samples_path)
        elif generated_samples_path.endswith(".npy"):
            data = torch.from_numpy(np.load(generated_samples_path))
        else:
            raise ValueError("Generated samples must be .pt or .npy file")

        # Create dataset (no labels for generated data)
        if isinstance(data, tuple):
            images, labels = data
        else:
            images = data
            # Create dummy labels (will be predicted)
            labels = torch.zeros(len(images), dtype=torch.long)

        dataset = TensorDataset(images, labels)
        dataloader = DataLoader(dataset, batch_size=128, shuffle=False)

    # Evaluate
    print("\nRunning evaluation...")
    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for batch in dataloader:
            images, labels = batch
            images = images.to(device)

            # Get predictions
            logits = model(images)
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(logits, dim=1)

            all_preds.append(preds.cpu())
            all_labels.append(labels.cpu())
            all_probs.append(probs.cpu())

    # Concatenate results
    all_preds = torch.cat(all_preds)
    all_labels = torch.cat(all_labels)
    all_probs = torch.cat(all_probs)

    # Compute metrics
    if use_real_data:
        accuracy = (all_preds == all_labels).float().mean().item()
        print(f"\nAccuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    else:
        print("\nPrediction distribution for generated samples:")

    # Print class distribution
    print("\nPredicted class distribution:")
    print("-" * 60)
    # Map back to original digits (0,1,2,3,4,6,7,8,9)
    # Class index -> Original digit
    digit_mapping = [0, 1, 2, 3, 4, 6, 7, 8, 9]  # Remapped: 0->0, 1->1, 2->2, 3->3, 4->4, 5->6, 6->7, 7->8, 8->9
    for class_idx in range(model.num_classes):
        count = (all_preds == class_idx).sum().item()
        percentage = count / len(all_preds) * 100
        digit = digit_mapping[class_idx]
        print(f"Class {class_idx} (Digit {digit}): {count:5d} samples ({percentage:5.2f}%)")

    # Compute confidence statistics
    max_probs, _ = all_probs.max(dim=1)
    mean_confidence = max_probs.mean().item()
    print(f"\nMean prediction confidence: {mean_confidence:.4f}")

    results = {
        "accuracy": accuracy if use_real_data else None,
        "mean_confidence": mean_confidence,
        "predictions": all_preds.numpy(),
        "probabilities": all_probs.numpy(),
    }

    return results


def visualize_predictions(
    checkpoint_path: str,
    generated_samples_path: str,
    num_samples: int = 64,
    save_path: str | None = None,
) -> None:
    """
    Visualize generated samples with classifier predictions.

    Args:
        checkpoint_path: Path to classifier checkpoint
        generated_samples_path: Path to generated samples
        num_samples: Number of samples to visualize
        save_path: Optional path to save visualization
    """
    print("=" * 60)
    print("Visualizing Predictions on Generated Samples")
    print("=" * 60)

    # Load classifier
    print(f"\nLoading classifier from: {checkpoint_path}")
    model = ClassifierModule.load_from_checkpoint(checkpoint_path)
    model.eval()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    # Load generated samples
    print(f"Loading samples from: {generated_samples_path}")
    if generated_samples_path.endswith(".pt"):
        images = torch.load(generated_samples_path)
    elif generated_samples_path.endswith(".npy"):
        images = torch.from_numpy(np.load(generated_samples_path))
    else:
        raise ValueError("Samples must be .pt or .npy file")

    if isinstance(images, tuple):
        images = images[0]

    # Take subset
    images = images[:num_samples]

    # Get predictions
    print("\nRunning classifier...")
    with torch.no_grad():
        images_device = images.to(device)
        logits = model(images_device)
        probs = torch.softmax(logits, dim=1)
        preds = torch.argmax(logits, dim=1)
        confidences, _ = probs.max(dim=1)

    # Move to CPU for visualization
    images = images.cpu()
    preds = preds.cpu()
    confidences = confidences.cpu()

    # Denormalize images (MNIST normalization: mean=0.1307, std=0.3081)
    images_np = images.squeeze(1).numpy()
    images_np = images_np * 0.3081 + 0.1307
    images_np = np.clip(images_np, 0, 1)

    # Create visualization
    grid_size = int(np.sqrt(num_samples))
    fig, axes = plt.subplots(grid_size, grid_size, figsize=(12, 12))
    fig.suptitle("Generated Samples with Classifier Predictions", fontsize=14)

    # Map back to original digits
    digit_mapping = [0, 1, 2, 3, 4, 6, 7, 8, 9]

    for i in range(grid_size):
        for j in range(grid_size):
            idx = i * grid_size + j
            if idx < len(images_np):
                ax = axes[i, j]
                ax.imshow(images_np[idx], cmap="gray", vmin=0, vmax=1)

                # Add prediction label
                pred_digit = digit_mapping[preds[idx].item()]
                conf = confidences[idx].item()
                ax.set_title(f"{pred_digit} ({conf:.2f})", fontsize=10)
                ax.axis("off")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"\nVisualization saved to: {save_path}")
    else:
        print("\nDisplaying visualization...")
        plt.show()


def main() -> None:
    """Main evaluation function."""
    parser = argparse.ArgumentParser(description="Evaluate MNIST digit classifier")
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to classifier checkpoint",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["eval", "visualize"],
        default="eval",
        help="Mode: 'eval' for evaluation, 'visualize' for visualization",
    )
    parser.add_argument(
        "--real-data",
        action="store_true",
        help="Evaluate on real MNIST validation set",
    )
    parser.add_argument(
        "--generated-samples",
        type=str,
        default=None,
        help="Path to generated samples (.pt or .npy)",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=64,
        help="Number of samples to visualize",
    )
    parser.add_argument(
        "--save",
        type=str,
        default=None,
        help="Path to save visualization",
    )

    args = parser.parse_args()

    if args.mode == "eval":
        results = evaluate_on_dataset(
            checkpoint_path=args.checkpoint,
            use_real_data=args.real_data,
            generated_samples_path=args.generated_samples,
        )
    elif args.mode == "visualize":
        if args.generated_samples is None:
            raise ValueError("Must provide --generated-samples for visualization")
        visualize_predictions(
            checkpoint_path=args.checkpoint,
            generated_samples_path=args.generated_samples,
            num_samples=args.num_samples,
            save_path=args.save,
        )


if __name__ == "__main__":
    main()
