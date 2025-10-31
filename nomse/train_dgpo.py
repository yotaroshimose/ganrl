"""Training script for DGPO (Denoising Guided Policy Optimization)."""

import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger
from torch.utils.data import DataLoader, Dataset

from nomse.callbacks import DGPOProgressVisualizationCallback, DGPOVisualizationCallback
from nomse.lm_dgpo import DGPOModule


class DummyDataset(Dataset):
    """
    Dummy dataset for RL training.

    DGPO doesn't need real data - it generates samples and gets reward feedback.
    This is just a placeholder to satisfy PyTorch Lightning's training loop.
    """

    def __init__(self, num_samples: int = 1000) -> None:
        """
        Initialize dummy dataset.

        Args:
            num_samples: Number of "samples" (arbitrary, just for iteration)
        """
        self.num_samples = num_samples

    def __len__(self) -> int:
        """Return dataset size."""
        return self.num_samples

    def __getitem__(self, idx: int) -> int:
        """
        Get dummy item (not actually used in training).

        Args:
            idx: Index

        Returns:
            Dummy value (just returns idx)
        """
        return idx


def main() -> None:
    """Main training function for DGPO."""
    print("=" * 60)
    print("DGPO Training: RL-based Diffusion for Digit 5 Generation")
    print("=" * 60)

    # Checkpoint paths
    diffusion_checkpoint: str = (
        "checkpoints/nomse-diffuse/diffusion-epoch=26-val_loss=0.0274.ckpt"
    )
    # discriminator_checkpoint: str = "checkpoints/nomse-discriminator-digit5/discriminator-digit5-epoch=47-val_acc=0.9804.ckpt"
    discriminator_checkpoint: str = "/root/system2/checkpoints/nomse-discriminator-digit5-20shot/discriminator-digit5-20shot-epoch=23-val_acc=0.9624.ckpt"

    # Hyperparameters
    learning_rate: float = 1e-5
    num_sampling_steps: int = 250  # For validation (high quality)
    num_gen_steps: int = 10  # For training (fast generation)
    batch_size: int = 256
    t_min: int = 700  # Minimum timestep for noise addition
    t_max: int = 1000  # Maximum timestep for noise addition
    beta: float = (
        10.0  # Sigmoid scale parameter controlling the strength of regularization
    )
    max_epochs: int = 100
    num_dummy_samples: int = 10000  # Number of "samples" per epoch (increases batches)

    print("\nHyperparameters:")
    print("-" * 60)
    print(f"Learning rate: {learning_rate}")
    print(f"Sampling steps (val): {num_sampling_steps}")
    print(f"Generation steps (train): {num_gen_steps}")
    print(f"Batch size: {batch_size}")
    print(f"Timestep range: [{t_min}, {t_max})")
    print(f"Beta (sigmoid scale): {beta}")
    print(f"Max epochs: {max_epochs}")
    print(f"Batches per epoch: {num_dummy_samples // batch_size}")

    print("\nCheckpoints:")
    print("-" * 60)
    print(f"Diffusion model: {diffusion_checkpoint}")
    print(f"Discriminator: {discriminator_checkpoint}")

    print("\n" + "=" * 60)
    print("IMPORTANT: This is pure RL training!")
    print("=" * 60)
    print("  - NO real dataset is used")
    print("  - Model generates samples from noise")
    print("  - Discriminator provides reward signal")
    print("  - Goal: Generate digit 5 (high discriminator score)")
    print("=" * 60 + "\n")

    # Create dummy dataset (RL doesn't need real data)
    print("Creating dummy dataset...")
    train_dataset = DummyDataset(num_samples=num_dummy_samples)
    val_dataset = DummyDataset(num_samples=num_dummy_samples // 10)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=True,
    )
    print(f"  Train: {len(train_loader)} batches")
    print(f"  Val: {len(val_loader)} batches")

    # Initialize DGPO module
    print("\n" + "-" * 60)
    print("Initializing DGPO module...")
    print("-" * 60)

    model = DGPOModule(
        diffusion_checkpoint=diffusion_checkpoint,
        discriminator_checkpoint=discriminator_checkpoint,
        learning_rate=learning_rate,
        num_sampling_steps=num_sampling_steps,
        batch_size=batch_size,
        num_gen_steps=num_gen_steps,
        t_min=t_min,
        t_max=t_max,
        beta=beta,
    )

    # Setup callbacks
    print("\n" + "-" * 60)
    print("Setting up callbacks...")
    print("-" * 60)

    # Save to different directory for 20-shot experiment
    checkpoint_callback = ModelCheckpoint(
        dirpath="checkpoints/nomse-dgpo-20shot/",
        filename="dgpo-20shot-{epoch:02d}-{val_reward:.4f}",
        monitor="val_reward",
        mode="max",  # Maximize reward
        save_top_k=3,
        verbose=True,
    )
    # OLD SETTINGS (full dataset discriminator):
    # dirpath="checkpoints/nomse-dgpo/"
    # filename="dgpo-{epoch:02d}-{val_reward:.4f}"
    print("✓ ModelCheckpoint (saves top 3 by val_reward)")

    viz_callback = DGPOVisualizationCallback(
        num_samples=9,
    )
    print("✓ DGPOVisualizationCallback (9 samples each epoch)")

    progress_viz_callback = DGPOProgressVisualizationCallback(
        num_samples=16,
        log_frequency=5,
        grid_size=4,
    )
    print("✓ DGPOProgressVisualizationCallback (4x4 grid, every 5 epochs)")

    # Setup logger - 20-SHOT EXPERIMENT
    wandb_logger = WandbLogger(
        project="system2-nomse",
        name="dgpo-digit5-rl-20shot",
        log_model=False,
    )
    # OLD SETTINGS (full dataset discriminator):
    # name="dgpo-digit5-rl"
    print("✓ W&B Logger")

    # Create trainer
    print("\n" + "-" * 60)
    print("Setting up trainer...")
    print("-" * 60)

    trainer = L.Trainer(
        max_epochs=max_epochs,
        callbacks=[checkpoint_callback, viz_callback, progress_viz_callback],
        logger=wandb_logger,
        accelerator="auto",
        devices=1,
        log_every_n_steps=10,
        check_val_every_n_epoch=1,
    )
    print("✓ Trainer configured")

    # Train
    print("\n" + "=" * 60)
    print("Starting DGPO training...")
    print("=" * 60)
    print("\nTRAINING SETUP:")
    print("  Algorithm: DGPO (Denoising Guided Policy Optimization)")
    print("  Objective: Generate digit 5 (maximize discriminator score)")
    print("  Reference model: Frozen pre-trained diffusion (baseline)")
    print("  Online model: Trainable diffusion (policy being optimized)")
    print("  Reward model: Frozen discriminator (real 5 vs non-5)")
    print("  Training: Pure RL (no dataset, only reward signal)")
    print("\nALGORITHM:")
    print("  1. Generate samples (10 steps, fast)")
    print("  2. Compute reward from discriminator (P(real | sample))")
    print("  3. Calculate advantage (normalize by group)")
    print("  4. Sample timestep t ∈ [700, 1000)")
    print("  5. Add same noise to all samples")
    print("  6. Predict noise (online + reference)")
    print("  7. Compute weighted MSE difference:")
    print("     weighted_diff = |advantage| * (online_mse - reference_mse)")
    print(
        "  8. Loss = mean(log_sigmoid(pos_weighted)) - mean(log_sigmoid(neg_weighted))"
    )
    print("  9. Update online model\n")

    trainer.fit(model, train_loader, val_loader)

    print("\n" + "=" * 60)
    print("Training completed!")
    print("=" * 60)
    print(f"\nBest checkpoint: {checkpoint_callback.best_model_path}")
    print(f"Best val_reward: {checkpoint_callback.best_model_score:.4f}")


if __name__ == "__main__":
    main()
