"""Main training script for noisy image segmentation."""

import os

import lightning as L
import torch
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger
from torch.utils.data import DataLoader
from torchvision import datasets

import wandb
from mnist import NoisySegmentationDataset, create_dataloader, get_mnist_dataset
from system2.callbacks import SegmentationVisualizationCallback
from system2.lm import SegmentationModule

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
torch.set_float32_matmul_precision("medium")
torch.backends.cuda.matmul.fp32_precision = "ieee"


def main() -> None:
    """Main training function."""
    # Set random seed for reproducibility
    L.seed_everything(42)

    # Hyperparameters
    batch_size: int = 64
    learning_rate: float = 1e-3
    max_epochs: int = 50
    base_channels: int = 64
    noise_std: float = 0.1
    threshold: float = 0.5

    print("=" * 50)
    print("Noisy Image Segmentation Training")
    print("=" * 50)

    # Load datasets
    print("\nLoading MNIST datasets...")
    train_base_dataset: datasets.MNIST = get_mnist_dataset(
        train=True, download=True, add_noise=False
    )
    val_base_dataset: datasets.MNIST = get_mnist_dataset(
        train=False, download=True, add_noise=False
    )

    # Create paired noisy segmentation datasets
    print(
        f"Creating paired datasets with noise_std={noise_std}, threshold={threshold}..."
    )
    train_dataset: NoisySegmentationDataset = NoisySegmentationDataset(
        base_dataset=train_base_dataset, noise_std=noise_std, threshold=threshold
    )
    val_dataset: NoisySegmentationDataset = NoisySegmentationDataset(
        base_dataset=val_base_dataset, noise_std=noise_std, threshold=threshold
    )

    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")

    # Create dataloaders
    print(f"\nCreating dataloaders with batch_size={batch_size}...")
    train_loader: DataLoader = create_dataloader(
        train_dataset, batch_size=batch_size, shuffle=True
    )
    val_loader: DataLoader = create_dataloader(
        val_dataset, batch_size=batch_size, shuffle=False
    )

    # Initialize model
    print(f"\nInitializing U-Net model with base_channels={base_channels}...")
    model: SegmentationModule = SegmentationModule(
        in_channels=1,
        out_channels=1,
        base_channels=base_channels,
        learning_rate=learning_rate,
    )

    # Setup callbacks
    checkpoint_callback: ModelCheckpoint = ModelCheckpoint(
        dirpath="checkpoints",
        filename="unet-{epoch:02d}-{val_loss:.4f}",
        monitor="val_loss",
        mode="min",
        save_top_k=3,
        verbose=True,
    )

    early_stopping_callback: EarlyStopping = EarlyStopping(
        monitor="val_loss", patience=10, mode="min", verbose=True
    )

    visualization_callback: SegmentationVisualizationCallback = (
        SegmentationVisualizationCallback(num_samples=8)
    )

    # Setup W&B logger
    logger: WandbLogger = WandbLogger(
        project="noisy-segmentation",
        name="unet-mnist",
        log_model=True,
        config={
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "max_epochs": max_epochs,
            "base_channels": base_channels,
            "noise_std": noise_std,
            "threshold": threshold,
        },
    )

    # Initialize trainer
    print("\nInitializing Lightning Trainer...")
    trainer: L.Trainer = L.Trainer(
        max_epochs=max_epochs,
        accelerator="gpu",
        callbacks=[
            checkpoint_callback,
            early_stopping_callback,
            visualization_callback,
        ],
        logger=logger,
        log_every_n_steps=10,
        enable_progress_bar=True,
        enable_model_summary=True,
    )

    # Print model summary
    print("\nModel Architecture:")
    print("  Input channels: 1")
    print("  Output channels: 1")
    print(f"  Base channels: {base_channels}")
    print(f"  Learning rate: {learning_rate}")

    # Start training
    print("\n" + "=" * 50)
    print("Starting Training")
    print("=" * 50)
    trainer.fit(model, train_loader, val_loader)

    # Print training results
    print("\n" + "=" * 50)
    print("Training Complete!")
    print("=" * 50)
    print(f"Best model checkpoint: {checkpoint_callback.best_model_path}")
    print(f"Best validation loss: {checkpoint_callback.best_model_score:.4f}")

    # Load best model and run final validation
    print("\nRunning final validation with best model...")
    best_model: SegmentationModule = SegmentationModule.load_from_checkpoint(
        checkpoint_callback.best_model_path
    )
    trainer.validate(best_model, val_loader)

    print("\nTraining complete! Checkpoints saved to 'checkpoints/'")

    # Finish wandb run
    wandb.finish()


if __name__ == "__main__":
    main()
