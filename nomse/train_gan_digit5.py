"""Training script for GAN to generate digit 5 using adapted binary classifier."""

import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger

from nomse.callbacks import (
    AccuracyThresholdCallback,
    DiscriminatorDigitTestCallback,
    GANProgressVisualizationCallback,
    GANVisualizationCallback,
)
from nomse.data import create_dataloader, get_filtered_mnist_only5
from nomse.lm_gan_digit5 import GANDigit5Module


def main() -> None:
    """Main training function."""
    print("=" * 60)
    print("GAN Training for Digit 5 Generation")
    print("Using Pre-trained Classifier as Binary Discriminator")
    print("=" * 60)

    # Hyperparameters
    latent_dim: int = 100
    base_channels: int = 64
    learning_rate_g: float = 2e-4  # Generator learning rate
    learning_rate_d: float = 1e-4  # Discriminator learning rate (only trains new FC layer)
    beta1: float = 0.5
    d_update_frequency: int = 1  # Update discriminator every step
    batch_size: int = 128
    max_epochs: int = 100
    accuracy_threshold: float = 0.99  # Stop when val_d_acc >= 99%
    classifier_checkpoint: str = "checkpoints/nomse-classifier/classifier-epoch=06-val_acc=0.9949.ckpt"

    print("\nHyperparameters:")
    print("-" * 60)
    print(f"Latent dim: {latent_dim}")
    print(f"Base channels: {base_channels}")
    print(f"Generator learning rate: {learning_rate_g}")
    print(f"Discriminator learning rate: {learning_rate_d}")
    print(f"Beta1: {beta1}")
    print(f"D update frequency: {d_update_frequency}")
    print(f"Batch size: {batch_size}")
    print(f"Max epochs: {max_epochs}")
    print(f"Accuracy threshold: {accuracy_threshold:.1%}")
    print(f"\nPre-trained classifier: {classifier_checkpoint}")

    # Load datasets (only digit 5)
    print("\n" + "-" * 60)
    print("Loading datasets...")
    print("-" * 60)
    train_dataset = get_filtered_mnist_only5(train=True, download=True)
    val_dataset = get_filtered_mnist_only5(train=False, download=True)

    print(f"Train dataset: {len(train_dataset)} samples (only digit 5)")
    print(f"Val dataset: {len(val_dataset)} samples (only digit 5)")

    # Create dataloaders
    train_loader = create_dataloader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = create_dataloader(val_dataset, batch_size=batch_size, shuffle=False)

    # Initialize GAN module (creates generator and loads discriminator internally)
    print("\n" + "-" * 60)
    print("Initializing GAN module...")
    print("-" * 60)

    model = GANDigit5Module(
        latent_dim=latent_dim,
        base_channels=base_channels,
        classifier_checkpoint=classifier_checkpoint,
        learning_rate_g=learning_rate_g,
        learning_rate_d=learning_rate_d,
        beta1=beta1,
        d_update_frequency=d_update_frequency,
    )
    print("✓ GAN module initialized (generator created, discriminator loaded)")

    # Setup callbacks
    print("\n" + "-" * 60)
    print("Setting up callbacks...")
    print("-" * 60)

    checkpoint_callback = ModelCheckpoint(
        dirpath="checkpoints/nomse-gan-digit5/",
        filename="gan-digit5-{epoch:02d}-{val_d_acc:.4f}",
        monitor="val_d_acc",
        mode="max",
        save_top_k=3,
        verbose=True,
    )
    print(f"✓ ModelCheckpoint (saves top 3 by val_d_acc)")

    accuracy_threshold_callback = AccuracyThresholdCallback(
        threshold=accuracy_threshold,
        metric="val_d_acc",
    )
    print(f"✓ AccuracyThresholdCallback (stops at {accuracy_threshold:.1%})")

    viz_callback = GANVisualizationCallback(
        num_samples=16,
        fixed_noise=True,
    )
    print(f"✓ GANVisualizationCallback (16 samples)")

    progress_viz_callback = GANProgressVisualizationCallback(
        num_samples=64,
        log_frequency=5,
        grid_size=8,
    )
    print(f"✓ GANProgressVisualizationCallback (64 samples, every 5 epochs)")

    digit_test_callback = DiscriminatorDigitTestCallback(
        num_samples_per_digit=100,
    )
    print("✓ DiscriminatorDigitTestCallback (tests on all digits 0-9)")

    # Setup logger
    wandb_logger = WandbLogger(
        project="system2-nomse",
        name="gan-digit5-binary-classifier",
        log_model=False,
    )
    print("✓ W&B Logger")

    # Create trainer
    print("\n" + "-" * 60)
    print("Setting up trainer...")
    print("-" * 60)
    trainer = L.Trainer(
        max_epochs=max_epochs,
        callbacks=[
            checkpoint_callback,
            accuracy_threshold_callback,
            viz_callback,
            progress_viz_callback,
            digit_test_callback,
        ],
        logger=wandb_logger,
        accelerator="auto",
        devices=1,
        log_every_n_steps=10,
        check_val_every_n_epoch=1,
    )
    print("✓ Trainer configured")

    # Train
    print("\n" + "=" * 60)
    print("Starting training...")
    print("=" * 60)
    print("\nTRAINING SETUP:")
    print("  Dataset: ONLY digit 5 from MNIST")
    print("  Generator: Learns to generate digit 5")
    print("  Discriminator: Pre-trained classifier adapted to binary (real vs fake)")
    print("    - CNN layers: FROZEN (pre-trained)")
    print("    - FC2 layer: TRAINABLE (new binary head)")
    print(f"  Stopping criterion: val_d_acc >= {accuracy_threshold:.1%}")
    print("\nNOTE: Training will stop automatically when discriminator")
    print("      reaches 99% accuracy on validation set!\n")

    trainer.fit(model, train_loader, val_loader)

    print("\n" + "=" * 60)
    print("Training completed!")
    print("=" * 60)
    print(f"\nBest checkpoint: {checkpoint_callback.best_model_path}")
    print(f"Best val_d_acc: {checkpoint_callback.best_model_score:.4f}")

    # Check if stopped due to threshold
    final_val_d_acc = trainer.callback_metrics.get("val_d_acc", 0)
    if final_val_d_acc >= accuracy_threshold:
        print(f"\n✓ Successfully reached {accuracy_threshold:.1%} accuracy threshold!")
        print("  The discriminator can now effectively distinguish")
        print("  real digit 5 from generated digit 5.")


if __name__ == "__main__":
    main()
