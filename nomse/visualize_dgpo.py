"""Visualization script for trained DGPO Model."""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import torch

from nomse.lm_dgpo import DGPOModule


def visualize_dgpo_comparison(
    checkpoint_path: str,
    num_samples: int = 64,
    grid_size: int = 8,
    save_path: str | None = None,
) -> None:
    """
    Load a trained DGPO model and compare online vs reference model generations.

    Args:
        checkpoint_path: Path to DGPO checkpoint
        num_samples: Number of samples to generate from each model
        grid_size: Grid size for visualization (grid_size x grid_size)
        save_path: Optional path to save the visualization
    """
    print("=" * 60)
    print("DGPO Model Visualization")
    print("=" * 60)
    print(f"\nLoading checkpoint from: {checkpoint_path}")

    # Load DGPO model from checkpoint
    model = DGPOModule.load_from_checkpoint(checkpoint_path)
    model.eval()

    # Move to GPU if available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    print(f"Model loaded on device: {device}")

    # Generate samples from online model
    print(f"\nGenerating {num_samples} samples from ONLINE model...")
    print(f"Using {model.num_sampling_steps} denoising steps...")

    with torch.no_grad():
        online_samples = model.generate_samples(
            batch_size=num_samples,
            use_online=True,
            num_steps=model.num_sampling_steps,
        )
        online_rewards = model.compute_reward(online_samples)

    print(f"Online model - Mean reward: {online_rewards.mean().item():.4f}")

    # Generate samples from reference model
    print(f"\nGenerating {num_samples} samples from REFERENCE model...")

    with torch.no_grad():
        reference_samples = model.generate_samples(
            batch_size=num_samples,
            use_online=False,
            num_steps=model.num_sampling_steps,
        )
        reference_rewards = model.compute_reward(reference_samples)

    print(f"Reference model - Mean reward: {reference_rewards.mean().item():.4f}")

    # Convert to numpy and denormalize
    online_images_np = online_samples.cpu().squeeze(1).numpy()
    reference_images_np = reference_samples.cpu().squeeze(1).numpy()

    # Denormalize: img = img * std + mean (MNIST normalization)
    online_images_np = online_images_np * 0.3081 + 0.1307
    online_images_np = np.clip(online_images_np, 0, 1)

    reference_images_np = reference_images_np * 0.3081 + 0.1307
    reference_images_np = np.clip(reference_images_np, 0, 1)

    online_rewards_np = online_rewards.cpu().numpy()
    reference_rewards_np = reference_rewards.cpu().numpy()

    # Create comparison visualization
    print(f"\nCreating comparison visualization...")

    fig, axes = plt.subplots(2, grid_size, figsize=(grid_size * 2, 5))
    fig.suptitle(
        f"DGPO: Online Model vs Reference Model (Digit 5 Generation)\n"
        f"Online Reward: {online_rewards.mean().item():.4f} ± {online_rewards.std().item():.4f} | "
        f"Reference Reward: {reference_rewards.mean().item():.4f} ± {reference_rewards.std().item():.4f}",
        fontsize=12,
    )

    # Top row: Online model
    axes[0, 0].set_ylabel("Online\n(RL-trained)", fontsize=10, rotation=0, ha="right", va="center")
    for j in range(grid_size):
        idx = j
        if idx < len(online_images_np):
            axes[0, j].imshow(online_images_np[idx], cmap="gray", vmin=0, vmax=1)
            axes[0, j].set_title(f"R={online_rewards_np[idx]:.3f}", fontsize=8)
        axes[0, j].axis("off")

    # Bottom row: Reference model
    axes[1, 0].set_ylabel("Reference\n(Baseline)", fontsize=10, rotation=0, ha="right", va="center")
    for j in range(grid_size):
        idx = j
        if idx < len(reference_images_np):
            axes[1, j].imshow(reference_images_np[idx], cmap="gray", vmin=0, vmax=1)
            axes[1, j].set_title(f"R={reference_rewards_np[idx]:.3f}", fontsize=8)
        axes[1, j].axis("off")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Visualization saved to: {save_path}")
    else:
        print("Displaying visualization...")
        plt.show()

    print("\n" + "=" * 60)
    print("Visualization complete!")
    print("=" * 60)


def visualize_dgpo_grid(
    checkpoint_path: str,
    num_samples: int = 64,
    grid_size: int = 8,
    use_online: bool = True,
    save_path: str | None = None,
) -> None:
    """
    Load a trained DGPO model and visualize generated samples in a grid.

    Args:
        checkpoint_path: Path to DGPO checkpoint
        num_samples: Number of samples to generate
        grid_size: Grid size for visualization (grid_size x grid_size)
        use_online: If True, use online model; otherwise use reference model
        save_path: Optional path to save the visualization
    """
    print("=" * 60)
    print("DGPO Sample Grid Visualization")
    print("=" * 60)
    print(f"\nLoading checkpoint from: {checkpoint_path}")

    # Load DGPO model from checkpoint
    model = DGPOModule.load_from_checkpoint(checkpoint_path)
    model.eval()

    # Move to GPU if available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    print(f"Model loaded on device: {device}")

    model_name = "ONLINE (RL-trained)" if use_online else "REFERENCE (Baseline)"
    print(f"\nGenerating {num_samples} samples from {model_name} model...")
    print(f"Using {model.num_sampling_steps} denoising steps...")

    with torch.no_grad():
        samples = model.generate_samples(
            batch_size=num_samples,
            use_online=use_online,
            num_steps=model.num_sampling_steps,
        )
        rewards = model.compute_reward(samples)

    print(f"Mean reward: {rewards.mean().item():.4f} ± {rewards.std().item():.4f}")
    print(f"Min reward: {rewards.min().item():.4f}")
    print(f"Max reward: {rewards.max().item():.4f}")

    # Convert to numpy and denormalize
    samples_np = samples.cpu().squeeze(1).numpy()
    samples_np = samples_np * 0.3081 + 0.1307
    samples_np = np.clip(samples_np, 0, 1)

    rewards_np = rewards.cpu().numpy()

    # Create grid visualization
    print(f"\nCreating {grid_size}x{grid_size} grid visualization...")

    fig, axes = plt.subplots(grid_size, grid_size, figsize=(12, 12))
    fig.suptitle(
        f"DGPO Generated Digit 5 Samples ({model_name})\n"
        f"Mean Reward: {rewards.mean().item():.4f} ± {rewards.std().item():.4f}",
        fontsize=14,
    )

    for i in range(grid_size):
        for j in range(grid_size):
            idx = i * grid_size + j
            if idx < len(samples_np):
                axes[i, j].imshow(samples_np[idx], cmap="gray", vmin=0, vmax=1)
                axes[i, j].set_title(f"R={rewards_np[idx]:.3f}", fontsize=8)
            axes[i, j].axis("off")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Visualization saved to: {save_path}")
    else:
        print("Displaying visualization...")
        plt.show()

    print("\n" + "=" * 60)
    print("Visualization complete!")
    print("=" * 60)


def visualize_reward_distribution(
    checkpoint_path: str,
    num_samples: int = 1000,
    save_path: str | None = None,
) -> None:
    """
    Visualize reward distribution for online vs reference models.

    Args:
        checkpoint_path: Path to DGPO checkpoint
        num_samples: Number of samples to generate from each model
        save_path: Optional path to save the visualization
    """
    print("=" * 60)
    print("DGPO Reward Distribution Analysis")
    print("=" * 60)
    print(f"\nLoading checkpoint from: {checkpoint_path}")

    # Load DGPO model
    model = DGPOModule.load_from_checkpoint(checkpoint_path)
    model.eval()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    print(f"Model loaded on device: {device}")

    # Generate samples from both models
    print(f"\nGenerating {num_samples} samples from each model...")

    with torch.no_grad():
        online_samples = model.generate_samples(
            batch_size=num_samples,
            use_online=True,
            num_steps=model.num_sampling_steps,
        )
        online_rewards = model.compute_reward(online_samples).cpu().numpy()

        reference_samples = model.generate_samples(
            batch_size=num_samples,
            use_online=False,
            num_steps=model.num_sampling_steps,
        )
        reference_rewards = model.compute_reward(reference_samples).cpu().numpy()

    print(f"\nOnline model statistics:")
    print(f"  Mean: {online_rewards.mean():.4f}")
    print(f"  Std:  {online_rewards.std():.4f}")
    print(f"  Min:  {online_rewards.min():.4f}")
    print(f"  Max:  {online_rewards.max():.4f}")

    print(f"\nReference model statistics:")
    print(f"  Mean: {reference_rewards.mean():.4f}")
    print(f"  Std:  {reference_rewards.std():.4f}")
    print(f"  Min:  {reference_rewards.min():.4f}")
    print(f"  Max:  {reference_rewards.max():.4f}")

    # Create reward distribution plot
    print("\nCreating reward distribution plot...")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Histogram
    axes[0].hist(online_rewards, bins=50, alpha=0.7, label="Online (RL-trained)", color="blue")
    axes[0].hist(reference_rewards, bins=50, alpha=0.7, label="Reference (Baseline)", color="orange")
    axes[0].axvline(online_rewards.mean(), color="blue", linestyle="--", linewidth=2, label=f"Online Mean: {online_rewards.mean():.3f}")
    axes[0].axvline(reference_rewards.mean(), color="orange", linestyle="--", linewidth=2, label=f"Reference Mean: {reference_rewards.mean():.3f}")
    axes[0].set_xlabel("Reward (Probability of Real)", fontsize=12)
    axes[0].set_ylabel("Frequency", fontsize=12)
    axes[0].set_title("Reward Distribution", fontsize=14)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Box plot
    axes[1].boxplot(
        [online_rewards, reference_rewards],
        labels=["Online\n(RL-trained)", "Reference\n(Baseline)"],
        showmeans=True,
        patch_artist=True,
    )
    axes[1].set_ylabel("Reward (Probability of Real)", fontsize=12)
    axes[1].set_title("Reward Comparison", fontsize=14)
    axes[1].grid(True, alpha=0.3, axis="y")

    fig.suptitle(
        f"DGPO Reward Analysis ({num_samples} samples each)\n"
        f"Online: {online_rewards.mean():.4f} ± {online_rewards.std():.4f} | "
        f"Reference: {reference_rewards.mean():.4f} ± {reference_rewards.std():.4f}",
        fontsize=12,
    )

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Visualization saved to: {save_path}")
    else:
        print("Displaying visualization...")
        plt.show()

    print("\n" + "=" * 60)
    print("Analysis complete!")
    print("=" * 60)


def main() -> None:
    """Main visualization function."""
    parser = argparse.ArgumentParser(description="Visualize trained DGPO Model")
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to DGPO checkpoint",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["comparison", "grid", "rewards"],
        default="comparison",
        help="Visualization mode: 'comparison' (online vs reference), 'grid' (single model), 'rewards' (distribution)",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=64,
        help="Number of samples to generate",
    )
    parser.add_argument(
        "--grid-size",
        type=int,
        default=8,
        help="Grid size for visualization",
    )
    parser.add_argument(
        "--use-online",
        action="store_true",
        default=True,
        help="Use online model (for 'grid' mode)",
    )
    parser.add_argument(
        "--save",
        type=str,
        default=None,
        help="Path to save visualization (if not provided, will display)",
    )

    args = parser.parse_args()

    if args.mode == "comparison":
        visualize_dgpo_comparison(
            checkpoint_path=args.checkpoint,
            num_samples=args.num_samples,
            grid_size=args.grid_size,
            save_path=args.save,
        )
    elif args.mode == "grid":
        visualize_dgpo_grid(
            checkpoint_path=args.checkpoint,
            num_samples=args.num_samples,
            grid_size=args.grid_size,
            use_online=args.use_online,
            save_path=args.save,
        )
    elif args.mode == "rewards":
        visualize_dgpo_grid(
            checkpoint_path=args.checkpoint,
            num_samples=args.num_samples,
            save_path=args.save,
        )


if __name__ == "__main__":
    main()
