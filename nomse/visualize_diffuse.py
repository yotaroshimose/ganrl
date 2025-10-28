"""Visualization script for trained Diffusion Model."""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import torch

from nomse.lm_diffuse import DiffusionModule


def visualize_generated_samples(
    checkpoint_path: str,
    num_samples: int = 64,
    grid_size: int = 8,
    save_path: str | None = None,
) -> None:
    """
    Load a trained diffusion model and visualize generated samples.

    Args:
        checkpoint_path: Path to model checkpoint
        num_samples: Number of samples to generate
        grid_size: Grid size for visualization (grid_size x grid_size)
        save_path: Optional path to save the visualization
    """
    print("=" * 60)
    print("Diffusion Model Visualization")
    print("=" * 60)
    print(f"\nLoading checkpoint from: {checkpoint_path}")

    # Load model from checkpoint
    model = DiffusionModule.load_from_checkpoint(checkpoint_path)
    model.eval()

    # Move to GPU if available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    print(f"Model loaded on device: {device}")

    # Generate samples
    print(f"\nGenerating {num_samples} samples...")
    print(f"Using {model.num_sampling_steps} denoising steps...")

    with torch.no_grad():
        fake_images = model(
            shape=(num_samples, 1, 28, 28),
            device=device,
        )

    print("Generation complete!")

    # Convert to numpy and denormalize
    fake_images_np = fake_images.cpu().squeeze(1).numpy()

    # Denormalize: img = img * std + mean (MNIST normalization)
    fake_images_np = fake_images_np * 0.3081 + 0.1307
    fake_images_np = np.clip(fake_images_np, 0, 1)

    # Create grid visualization
    print(f"\nCreating {grid_size}x{grid_size} grid visualization...")

    fig, axes = plt.subplots(grid_size, grid_size, figsize=(12, 12))
    fig.suptitle(
        f"Generated MNIST Samples (Diffusion Model)\n"
        f"{model.ddpm.num_timesteps} training steps, "
        f"{model.num_sampling_steps} sampling steps",
        fontsize=14,
    )

    for i in range(grid_size):
        for j in range(grid_size):
            idx = i * grid_size + j
            if idx < len(fake_images_np):
                axes[i, j].imshow(fake_images_np[idx], cmap="gray", vmin=0, vmax=1)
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


def visualize_denoising_process(
    checkpoint_path: str,
    num_steps_to_show: int = 10,
    num_samples: int = 8,
    save_path: str | None = None,
) -> None:
    """
    Visualize the denoising process of the diffusion model.

    Shows intermediate steps of the reverse diffusion process.

    Args:
        checkpoint_path: Path to model checkpoint
        num_steps_to_show: Number of intermediate steps to show
        num_samples: Number of samples to generate
        save_path: Optional path to save the visualization
    """
    print("=" * 60)
    print("Diffusion Denoising Process Visualization")
    print("=" * 60)
    print(f"\nLoading checkpoint from: {checkpoint_path}")

    # Load model
    model = DiffusionModule.load_from_checkpoint(checkpoint_path)
    model.eval()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    print(f"Model loaded on device: {device}")

    print(f"\nGenerating {num_samples} samples with {num_steps_to_show} intermediate steps...")

    # Generate samples and capture intermediate steps
    intermediate_images = []

    with torch.no_grad():
        # Start from pure noise
        x = torch.randn((num_samples, 1, 28, 28), device=device)

        # Store initial noise
        intermediate_images.append(x.cpu().clone())

        # Set timesteps
        model.ddpm.scheduler.set_timesteps(model.num_sampling_steps)

        # Calculate which steps to save
        total_steps = len(model.ddpm.scheduler.timesteps)
        step_indices = np.linspace(0, total_steps - 1, num_steps_to_show - 1, dtype=int)

        # Iterative denoising
        for i, t in enumerate(model.ddpm.scheduler.timesteps):
            t_batch = torch.full((num_samples,), t, device=device, dtype=torch.long)

            # Predict noise
            noise_pred = model.ddpm.model(x, t_batch).sample

            # Compute previous sample
            x = model.ddpm.scheduler.step(noise_pred, t, x).prev_sample

            # Save intermediate steps
            if i in step_indices:
                intermediate_images.append(x.cpu().clone())

    print("Denoising complete!")

    # Create visualization
    print(f"\nCreating visualization...")

    fig, axes = plt.subplots(
        num_samples, len(intermediate_images), figsize=(len(intermediate_images) * 2, num_samples * 2)
    )
    fig.suptitle("Diffusion Denoising Process (Noise → Clean Image)", fontsize=14)

    for sample_idx in range(num_samples):
        for step_idx, img_batch in enumerate(intermediate_images):
            # Get image and denormalize
            img = img_batch[sample_idx, 0].numpy()
            img = img * 0.3081 + 0.1307
            img = np.clip(img, 0, 1)

            if num_samples == 1:
                ax = axes[step_idx]
            else:
                ax = axes[sample_idx, step_idx]

            ax.imshow(img, cmap="gray", vmin=0, vmax=1)
            ax.axis("off")

            # Add title for first row
            if sample_idx == 0:
                if step_idx == 0:
                    ax.set_title("Noise", fontsize=10)
                elif step_idx == len(intermediate_images) - 1:
                    ax.set_title("Final", fontsize=10)
                else:
                    step_num = step_indices[step_idx - 1]
                    ax.set_title(f"Step {step_num}", fontsize=10)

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


def main() -> None:
    """Main visualization function."""
    parser = argparse.ArgumentParser(description="Visualize trained Diffusion Model")
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to model checkpoint",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["samples", "process"],
        default="samples",
        help="Visualization mode: 'samples' for grid of samples, 'process' for denoising steps",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=64,
        help="Number of samples to generate (for 'samples' mode)",
    )
    parser.add_argument(
        "--grid-size",
        type=int,
        default=8,
        help="Grid size for visualization (for 'samples' mode)",
    )
    parser.add_argument(
        "--num-steps",
        type=int,
        default=10,
        help="Number of denoising steps to show (for 'process' mode)",
    )
    parser.add_argument(
        "--save",
        type=str,
        default=None,
        help="Path to save visualization (if not provided, will display)",
    )

    args = parser.parse_args()

    if args.mode == "samples":
        visualize_generated_samples(
            checkpoint_path=args.checkpoint,
            num_samples=args.num_samples,
            grid_size=args.grid_size,
            save_path=args.save,
        )
    elif args.mode == "process":
        visualize_denoising_process(
            checkpoint_path=args.checkpoint,
            num_steps_to_show=args.num_steps,
            num_samples=min(args.num_samples, 8),  # Limit for readability
            save_path=args.save,
        )


if __name__ == "__main__":
    main()
