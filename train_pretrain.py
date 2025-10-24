"""Pre-training script for adversarial segmentation on digits 0-6."""

import os

import lightning as L
import torch
from lightning.pytorch.loggers import WandbLogger

import wandb
from mnist import create_dataloader, create_split_datasets
from system2.lm import SegmentationModule
from system2.training_utils import train_adversarial_model

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
torch.set_float32_matmul_precision("medium")
torch.backends.cuda.matmul.fp32_precision = "ieee"


def main() -> None:
    """Pre-training on digits 0-6."""
    # Set random seed for reproducibility
    L.seed_everything(42)

    # Hyperparameters
    batch_size: int = 256
    learning_rate: float = 1e-3
    max_epochs: int = 50
    base_channels: int = 64
    noise_std: float = 3.0
    threshold: float = 0.5
    checkpoint_dir: str = "checkpoints/pretrain"

    print("=" * 70)
    print("PRE-TRAINING: Adversarial Segmentation (Source Domain)")
    print("=" * 70)

    # Create datasets
    print("\nCreating datasets...")
    print("  Source Training: Digits 0-6 (full training set)")
    print("  Source Validation: Digits 0-6 (full test set)")
    print("  Target Evaluation: Digits 7-9 (baseline performance)")

    # Training datasets (0-6 full, 7-9 for evaluation only)
    train_dataset_0_6, _ = create_split_datasets(
        noise_std=noise_std,
        threshold=threshold,
        train=True,
        download=True,
        small_sample_size=None,  # Not used for training in pre-training
    )

    # Validation datasets
    val_dataset_0_6, val_dataset_7_9_full = create_split_datasets(
        noise_std=noise_std,
        threshold=threshold,
        train=False,
        download=True,
        small_sample_size=None,  # Full test sets
    )

    print("\n[Datasets Created]")
    print(f"  Source Training: {len(train_dataset_0_6)} samples")
    print(f"  Source Validation: {len(val_dataset_0_6)} samples")
    print(f"  Target Evaluation: {len(val_dataset_7_9_full)} samples")

    # Create dataloaders
    print(f"\nCreating dataloaders (batch_size={batch_size})...")
    train_loader = create_dataloader(
        train_dataset_0_6, batch_size=batch_size, shuffle=True
    )
    val_loader = create_dataloader(
        val_dataset_0_6, batch_size=batch_size, shuffle=False
    )
    eval_7_9_loader = create_dataloader(
        val_dataset_7_9_full, batch_size=batch_size, shuffle=False
    )

    # Initialize model
    print("\nInitializing model...")
    print(f"  Generator: UNet (base_channels={base_channels})")
    print("  Discriminator: ResNet34")
    print(f"  Learning rate: {learning_rate}")

    model = SegmentationModule(
        in_channels=1,
        out_channels=1,
        base_channels=base_channels,
        learning_rate=learning_rate,
    )

    # Setup WandB logger
    logger = WandbLogger(
        project="adversarial-segmentation",
        name="pretrain-source",
        log_model=True,
        config={
            "stage": "pretrain",
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "max_epochs": max_epochs,
            "base_channels": base_channels,
            "noise_std": noise_std,
            "threshold": threshold,
            "source_domain": "MNIST digits 0-6",
            "target_domain": "MNIST digits 7-9",
        },
    )

    # Train using modular training function
    print("\n" + "=" * 70)
    print("TRAINING")
    print("=" * 70)

    best_checkpoint, best_metrics = train_adversarial_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        eval_loader=eval_7_9_loader,  # Evaluate on target domain
        eval_domain_name="target_baseline",
        max_epochs=max_epochs,
        checkpoint_dir=checkpoint_dir,
        logger=logger,
    )

    # Print results
    print("\n" + "=" * 70)
    print("PRE-TRAINING COMPLETE!")
    print("=" * 70)
    print(f"Best checkpoint: {best_checkpoint}")
    print(f"Best validation loss: {best_metrics['best_val_loss']:.4f}")
    print(f"\nCheckpoint saved to: {checkpoint_dir}")
    print("Next step: Run finetune.py to adapt to digits 7-9")

    # Finish wandb
    wandb.finish()


if __name__ == "__main__":
    main()
