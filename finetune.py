"""Fine-tuning script for adversarial segmentation on digits 7-9 (few-shot)."""

import os

import lightning as L
import torch
from lightning.pytorch.loggers import WandbLogger

import wandb
from mnist import (
    NoisySegmentationDataset,
    create_balanced_small_sample,
    create_dataloader,
    get_filtered_mnist_datasets,
    get_mnist_dataset,
)
from system2.lm import SegmentationModule
from system2.training_utils import load_best_checkpoint, train_adversarial_model

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
torch.set_float32_matmul_precision("medium")
torch.backends.cuda.matmul.fp32_precision = "ieee"


def main() -> None:
    """Fine-tune pre-trained model on few-shot 7-9 dataset."""
    # Set random seed for reproducibility
    L.seed_everything(42)

    # Hyperparameters
    batch_size: int = 4  # Small batch for few-shot learning
    learning_rate: float = 1e-4  # 10x lower than pre-training
    max_epochs: int = 5  # Fewer epochs for fine-tuning
    noise_std: float = 2.0
    threshold: float = 0.5
    samples_per_digit: int = 4  # 4 samples × 3 digits = 12 total
    pretrain_checkpoint_dir: str = "checkpoints/pretrain"
    finetune_checkpoint_dir: str = "checkpoints/finetune"

    print("=" * 70)
    print("FINE-TUNING: Few-Shot Adaptation (Target Domain)")
    print("=" * 70)

    # Load pre-trained model
    print("\n[Step 1] Loading pre-trained model from source domain...")
    try:
        model: SegmentationModule = load_best_checkpoint(
            checkpoint_dir=pretrain_checkpoint_dir,
            learning_rate=learning_rate,  # Update to lower LR
        )
        print("✓ Pre-trained model loaded successfully")
    except FileNotFoundError as e:
        print(f"\n❌ Error: {e}")
        print("Please run train_pretrain.py first to create pre-trained model.")
        return

    # Create few-shot fine-tuning dataset (4 samples × 3 digits = 12 total)
    print("\n[Step 2] Creating few-shot target dataset...")
    print(f"  Samples per class: {samples_per_digit}")
    print("  Classes: 7, 8, 9 (digits)")
    print(f"  Total fine-tuning samples: {samples_per_digit * 3}")

    base_train_dataset = get_mnist_dataset(train=True, download=True, add_noise=False)

    # Create balanced small sample (4×7, 4×8, 4×9 = 12 samples)
    finetune_base_dataset = create_balanced_small_sample(
        base_dataset=base_train_dataset,
        samples_per_digit=samples_per_digit,
        allowed_digits=[7, 8, 9],
    )

    # Wrap in noisy segmentation dataset
    finetune_dataset = NoisySegmentationDataset(
        base_dataset=finetune_base_dataset,
        noise_std=noise_std,
        threshold=threshold,
    )

    print(f"✓ Fine-tuning dataset created: {len(finetune_dataset)} samples")

    # Create full 7-9 test set for validation/evaluation
    print(f"\n[Step 3] Creating full 7-9 test set for evaluation...")

    _, val_dataset_7_9_full = get_filtered_mnist_datasets(
        train=False,  # Test set
        download=True,
        digits_0_6_samples=None,
        digits_7_9_samples=None,  # Full test set
    )

    val_dataset_7_9 = NoisySegmentationDataset(
        base_dataset=val_dataset_7_9_full,
        noise_std=noise_std,
        threshold=threshold,
    )

    print(f"✓ Evaluation dataset created: {len(val_dataset_7_9)} samples")

    # Create dataloaders
    print(f"\n[Step 4] Creating dataloaders...")
    print(f"  Fine-tuning batch size: {batch_size}")
    print(f"  Validation batch size: {batch_size * 4}")

    finetune_loader = create_dataloader(
        finetune_dataset, batch_size=batch_size, shuffle=True
    )
    val_loader = create_dataloader(
        val_dataset_7_9, batch_size=batch_size * 4, shuffle=False
    )

    print("✓ Dataloaders created")

    # Setup WandB logger
    logger = WandbLogger(
        project="adversarial-segmentation",
        name="finetune-target",
        log_model=True,
        config={
            "stage": "finetune",
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "max_epochs": max_epochs,
            "noise_std": noise_std,
            "threshold": threshold,
            "samples_per_class": samples_per_digit,
            "total_finetune_samples": len(finetune_dataset),
            "eval_samples": len(val_dataset_7_9),
            "source_domain": "MNIST digits 0-6",
            "target_domain": "MNIST digits 7-9",
        },
    )

    # Fine-tune using modular training function
    print("\n" + "=" * 70)
    print("FINE-TUNING")
    print("=" * 70)
    print(f"Training on: {len(finetune_dataset)} samples (4 per class: 7, 8, 9)")
    print(f"Validating on: {len(val_dataset_7_9)} samples (full target test set)")
    print(f"Learning rate: {learning_rate} (10x lower than pre-training)")

    best_checkpoint, best_metrics = train_adversarial_model(
        model=model,
        train_loader=finetune_loader,
        val_loader=val_loader,
        eval_loader=None,  # No additional eval domain
        max_epochs=max_epochs,
        checkpoint_dir=finetune_checkpoint_dir,
        logger=logger,
    )

    # Print results
    print("\n" + "=" * 70)
    print("FINE-TUNING COMPLETE!")
    print("=" * 70)
    print(f"Best checkpoint: {best_checkpoint}")
    print(f"Best validation loss: {best_metrics['best_val_loss']:.4f}")
    print(f"\nCheckpoint saved to: {finetune_checkpoint_dir}")
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"Pre-training: Full source dataset (~42,000 samples)")
    print(f"Fine-tuning: 12 samples (4×7, 4×8, 4×9)")
    print(f"Evaluation: Full target test set (~3,000 samples)")
    print("\nCheck WandB for detailed metrics and visualizations:")
    print("  - Compare target_baseline (pre-training) vs val (fine-tuning)")
    print("  - View segmentation quality improvements")

    # Finish wandb
    wandb.finish()


if __name__ == "__main__":
    main()
