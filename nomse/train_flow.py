"""Training script for Flow Matching on MNIST (excluding digit 5)."""

import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger

from nomse.callbacks import GANProgressVisualizationCallback, GANVisualizationCallback
from nomse.data import create_dataloader, get_filtered_mnist_no5
from nomse.lm_flow import FlowMatchingModule


def main() -> None:
    """Main training function."""
    print("=" * 60)
    print("Flow Matching Training on MNIST (Excluding Digit 5)")
    print("=" * 60)

    # Hyperparameters
    in_channels: int = 1
    time_emb_dim: int = 32
    base_channels: int = 64
    learning_rate_g: float = 1e-5  # Flow model learning rate (reduced by 10x)
    learning_rate_d: float = 1e-4  # Discriminator learning rate
    sigma_min: float = 0.001  # Minimum noise for flow matching
    num_sampling_steps: int = 100  # Number of ODE integration steps (increased)
    batch_size: int = 512
    max_epochs: int = 100

    print("\nHyperparameters:")
    print("-" * 60)
    print(f"In channels: {in_channels}")
    print(f"Time embedding dim: {time_emb_dim}")
    print(f"Base channels: {base_channels}")
    print(f"Flow model learning rate: {learning_rate_g}")
    print(f"Discriminator learning rate: {learning_rate_d}")
    print(f"Sigma min: {sigma_min}")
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
    print("Initializing Flow Matching model...")
    print("-" * 60)
    model = FlowMatchingModule(
        in_channels=in_channels,
        time_emb_dim=time_emb_dim,
        base_channels=base_channels,
        learning_rate_g=learning_rate_g,
        learning_rate_d=learning_rate_d,
        sigma_min=sigma_min,
        num_sampling_steps=num_sampling_steps,
    )
    print("Flow model and Discriminator initialized")

    # Setup callbacks
    checkpoint_callback = ModelCheckpoint(
        dirpath="checkpoints/nomse-flow/",
        filename="flow-{epoch:02d}-{val_flow_loss:.4f}",
        monitor="val_flow_loss",
        mode="min",
        save_top_k=3,
        verbose=True,
    )

    # Visualization callbacks (reuse from GAN)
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
        name="flow-matching-mnist-no5",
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
    print("\nIMPORTANT: Flow model is trained with Flow Matching (stable)!")
    print("           Discriminator is trained separately (not used for generator).")
    print("           This is much more stable than GAN training.\n")

    trainer.fit(model, train_loader, val_loader)

    print("\n" + "=" * 60)
    print("Training completed!")
    print("=" * 60)
    print(f"\nBest checkpoint: {checkpoint_callback.best_model_path}")
    print(f"Best val_flow_loss: {checkpoint_callback.best_model_score:.4f}")


if __name__ == "__main__":
    main()
