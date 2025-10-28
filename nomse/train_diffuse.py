"""Training script for Diffusion Model (DDPM) on MNIST (excluding digit 5)."""

import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger

from nomse.callbacks import GANProgressVisualizationCallback, GANVisualizationCallback
from nomse.data import create_dataloader, get_filtered_mnist_no5
from nomse.lm_diffuse import DiffusionModule


def main() -> None:
    """Main training function."""
    print("=" * 60)
    print("Diffusion Model (DDPM) Training on MNIST (Excluding Digit 5)")
    print("=" * 60)

    # Hyperparameters
    in_channels: int = 1
    image_size: int = 28
    base_channels: int = 64
    learning_rate: float = 1e-4  # Diffusion model learning rate
    num_timesteps: int = 1000  # Number of diffusion timesteps for training
    beta_start: float = 0.0001  # Starting noise schedule
    beta_end: float = 0.02  # Ending noise schedule
    num_sampling_steps: int = 250  # Number of denoising steps (can be < num_timesteps)
    batch_size: int = 128
    max_epochs: int = 100

    print("\nHyperparameters:")
    print("-" * 60)
    print(f"In channels: {in_channels}")
    print(f"Image size: {image_size}")
    print(f"Base channels: {base_channels}")
    print(f"Learning rate: {learning_rate}")
    print(f"Training timesteps: {num_timesteps}")
    print(f"Beta start: {beta_start}")
    print(f"Beta end: {beta_end}")
    print(f"Sampling steps: {num_sampling_steps}")
    print(f"Batch size: {batch_size}")
    print(f"Max epochs: {max_epochs}")

    # Load datasets
    print("\n" + "-" * 60)
    print("Loading datasets...")
    print("-" * 60)
    train_dataset = get_filtered_mnist_no5(train=True, download=True)
    val_dataset = get_filtered_mnist_no5(train=False, download=True)

    print(f"Train dataset: {len(train_dataset)} samples")
    print(f"Val dataset: {len(val_dataset)} samples")
    print("Excluded digit: 5")

    # Create dataloaders
    train_loader = create_dataloader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = create_dataloader(val_dataset, batch_size=batch_size, shuffle=False)

    # Initialize model
    print("\n" + "-" * 60)
    print("Initializing Diffusion model...")
    print("-" * 60)
    model = DiffusionModule(
        in_channels=in_channels,
        image_size=image_size,
        base_channels=base_channels,
        learning_rate=learning_rate,
        num_timesteps=num_timesteps,
        beta_start=beta_start,
        beta_end=beta_end,
        num_sampling_steps=num_sampling_steps,
    )
    print("Diffusion model (using diffusers library) initialized")

    # Setup callbacks
    checkpoint_callback = ModelCheckpoint(
        dirpath="checkpoints/nomse-diffuse/",
        filename="diffusion-{epoch:02d}-{val_loss:.4f}",
        monitor="val_loss",
        mode="min",
        save_top_k=3,
        verbose=True,
    )

    # Visualization callbacks (reuse from GAN/Flow)
    viz_callback = GANVisualizationCallback(
        num_samples=16,
        fixed_noise=True,  # Use fixed noise to track progress
    )

    progress_viz_callback = GANProgressVisualizationCallback(
        num_samples=64,
        log_frequency=5,  # Log grid every 5 epochs
        grid_size=8,
    )

    # Setup logger
    wandb_logger = WandbLogger(
        project="system2-nomse",
        name="diffusion-mnist-no5",
        log_model=False,
    )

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

    # Train
    print("\n" + "=" * 60)
    print("Starting training...")
    print("=" * 60)
    print("\nIMPORTANT: Diffusion model is trained with DDPM denoising loss (stable)!")
    print("           Pure diffusion training - no adversarial component.")
    print("           This is much more stable than GAN training.\n")
    print("NOTE: Using diffusers library for robust DDPM implementation.\n")

    trainer.fit(model, train_loader, val_loader)

    print("\n" + "=" * 60)
    print("Training completed!")
    print("=" * 60)
    print(f"\nBest checkpoint: {checkpoint_callback.best_model_path}")
    print(f"Best val_loss: {checkpoint_callback.best_model_score:.4f}")


if __name__ == "__main__":
    main()
