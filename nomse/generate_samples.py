"""Generate samples from trained diffusion model and save them."""

import argparse

import torch

from nomse.lm_diffuse import DiffusionModule


def generate_samples(
    checkpoint_path: str,
    num_samples: int = 1000,
    save_path: str = "generated_samples.pt",
) -> None:
    """
    Generate samples from trained diffusion model.

    Args:
        checkpoint_path: Path to diffusion model checkpoint
        num_samples: Number of samples to generate
        save_path: Path to save generated samples
    """
    print("=" * 60)
    print("Generating Samples from Diffusion Model")
    print("=" * 60)

    # Load model
    print(f"\nLoading diffusion model from: {checkpoint_path}")
    model = DiffusionModule.load_from_checkpoint(checkpoint_path)
    model.eval()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    print(f"Model loaded on device: {device}")
    print(f"Using {model.num_sampling_steps} denoising steps")

    # Generate samples in batches to avoid memory issues
    batch_size = 100
    num_batches = (num_samples + batch_size - 1) // batch_size

    print(f"\nGenerating {num_samples} samples in {num_batches} batches...")

    all_samples = []

    with torch.no_grad():
        for i in range(num_batches):
            current_batch_size = min(batch_size, num_samples - i * batch_size)

            print(f"Batch {i+1}/{num_batches}: Generating {current_batch_size} samples...")

            samples = model(
                shape=(current_batch_size, 1, 28, 28),
                device=device,
            )

            all_samples.append(samples.cpu())

    # Concatenate all samples
    all_samples = torch.cat(all_samples, dim=0)

    print(f"\nTotal samples generated: {len(all_samples)}")
    print(f"Sample shape: {all_samples.shape}")

    # Save samples
    torch.save(all_samples, save_path)
    print(f"\nSamples saved to: {save_path}")

    # Print statistics
    print("\nSample statistics:")
    print(f"  Mean: {all_samples.mean().item():.4f}")
    print(f"  Std:  {all_samples.std().item():.4f}")
    print(f"  Min:  {all_samples.min().item():.4f}")
    print(f"  Max:  {all_samples.max().item():.4f}")

    print("\n" + "=" * 60)
    print("Generation complete!")
    print("=" * 60)
    print(f"\nYou can now evaluate these samples with:")
    print(f"  python -m nomse.evaluate_classifier \\")
    print(f"    --checkpoint <classifier_checkpoint> \\")
    print(f"    --mode eval \\")
    print(f"    --generated-samples {save_path}")


def main() -> None:
    """Main generation function."""
    parser = argparse.ArgumentParser(
        description="Generate samples from trained diffusion model"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to diffusion model checkpoint",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=1000,
        help="Number of samples to generate",
    )
    parser.add_argument(
        "--save",
        type=str,
        default="generated_samples.pt",
        help="Path to save generated samples",
    )

    args = parser.parse_args()

    generate_samples(
        checkpoint_path=args.checkpoint,
        num_samples=args.num_samples,
        save_path=args.save,
    )


if __name__ == "__main__":
    main()
