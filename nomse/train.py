"""Training script for GAN on MNIST (excluding digit 5)."""

import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger

from nomse.callbacks import GANProgressVisualizationCallback, GANVisualizationCallback
from nomse.data import create_dataloader, get_filtered_mnist_no5
from nomse.lm import GANModule


def main() -> None:
    """Main training function."""
    print("=" * 60)
    print("GAN Training on MNIST (Excluding Digit 5)")
    print("=" * 60)

    # Hyperparameters
    latent_dim: int = 100
    base_channels: int = 64
    learning_rate_g: float = 2e-4  # Generator learning rate
    learning_rate_d: float = 1e-4  # Discriminator learning rate (slower)
    d_update_frequency: int = 3  # Update discriminator once every 3 steps
    beta1: float = 0.5
    batch_size: int = 128
    max_epochs: int = 50

    print("\nHyperparameters:")
    print("-" * 60)
    print(f"Latent dimension: {latent_dim}")
    print(f"Base channels: {base_channels}")
    print(f"Generator learning rate: {learning_rate_g}")
    print(f"Discriminator learning rate: {learning_rate_d} (slower)")
    print(f"Discriminator update frequency: 1/{d_update_frequency} steps")
    print(f"Beta1 (Adam): {beta1}")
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
    print("Initializing GAN model...")
    print("-" * 60)
    model = GANModule(
        latent_dim=latent_dim,
        base_channels=base_channels,
        learning_rate_g=learning_rate_g,
        learning_rate_d=learning_rate_d,
        beta1=beta1,
        d_update_frequency=d_update_frequency,
    )
    print("Generator and Discriminator initialized with DCGAN weights")

    # Setup callbacks
    checkpoint_callback = ModelCheckpoint(
        dirpath="checkpoints/nomse/",
        filename="gan-{epoch:02d}-{val_d_acc:.4f}",
        monitor="val_d_acc",
        mode="max",
        save_top_k=3,
        verbose=True,
    )

    # Visualization callbacks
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
        name="gan-mnist-no5",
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
    print("\nIMPORTANT: Generator is trained WITHOUT supervised loss!")
    print("           Only adversarial feedback from discriminator.\n")

    trainer.fit(model, train_loader, val_loader)

    print("\n" + "=" * 60)
    print("Training completed!")
    print("=" * 60)
    print(f"\nBest checkpoint: {checkpoint_callback.best_model_path}")
    print(f"Best val_d_acc: {checkpoint_callback.best_model_score:.4f}")


if __name__ == "__main__":
    main()
