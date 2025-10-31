"""Training script for discriminator to distinguish digit 5 from diffusion-generated non-5."""

import os

import lightning as L
import torch
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger

from nomse.callbacks import (
    AccuracyThresholdCallback,
    DiscriminatorDigitTestCallback,
    DiscriminatorVisualizationCallback,
)
from nomse.data import (
    CombinedDataset,
    GeneratedSamplesDataset,
    OversampledDataset,
    create_dataloader,
    get_filtered_mnist_only5,
)
from nomse.generate_samples import generate_samples
from nomse.lm_discriminator_digit5 import DiscriminatorDigit5Module


def main() -> None:
    """Main training function."""
    print("=" * 60)
    print("Discriminator Training for Digit 5 vs Non-5")
    print("Using Pre-Generated Diffusion Non-5 Samples")
    print("=" * 60)

    # Hyperparameters - 20 SAMPLES EXPERIMENT WITH OVERSAMPLING
    learning_rate: float = 1e-3  # Discriminator learning rate (only trains FC2 layer)
    beta1: float = 0.5
    batch_size: int = 128  # Keep standard batch size
    max_epochs: int = 100  # More epochs since we have very few samples
    accuracy_threshold: float = 0.99  # Stop when val_acc >= 99%
    oversample_factor: int = (
        50  # Oversample 20 samples to create 1000 effective samples (20 * 50)
    )

    # OLD SETTINGS (full dataset):
    # batch_size: int = 128
    # max_epochs: int = 50
    # oversample_factor: int = 1  # No oversampling
    # OLD 5-SHOT EXPERIMENT:
    # oversample_factor: int = 200  # (5 * 200 = 1000)

    # Checkpoint paths
    classifier_checkpoint: str = (
        "checkpoints/nomse-classifier/classifier-epoch=06-val_acc=0.9949.ckpt"
    )
    diffusion_checkpoint: str = (
        "checkpoints/nomse-diffuse/diffusion-epoch=26-val_loss=0.0274.ckpt"
    )

    # Generated samples paths - 20 SAMPLES EXPERIMENT
    data_dir: str = "data/generated_non5_samples_20shot"
    train_samples_path: str = os.path.join(data_dir, "train_non5_samples.pt")
    val_samples_path: str = os.path.join(data_dir, "val_non5_samples.pt")

    # Number of samples to generate - 20 SAMPLES EXPERIMENT
    num_train_samples: int = 20  # Only 20 training samples!
    num_val_samples: int = 2000  # Keep validation set large for proper evaluation

    # OLD SETTINGS (full dataset):
    # data_dir: str = "data/generated_non5_samples"
    # num_train_samples: int = 10000  # Match roughly 2x the real digit 5 training set
    # num_val_samples: int = 2000  # Match roughly 2x the real digit 5 validation set
    # OLD 5-SHOT EXPERIMENT:
    # data_dir: str = "data/generated_non5_samples_5shot"
    # num_train_samples: int = 5

    print("\nHyperparameters:")
    print("-" * 60)
    print(f"Learning rate: {learning_rate}")
    print(f"Beta1: {beta1}")
    print(f"Batch size: {batch_size}")
    print(f"Max epochs: {max_epochs}")
    print(f"Accuracy threshold: {accuracy_threshold:.1%}")
    print(
        f"Oversample factor: {oversample_factor}x (20 samples → {20 * oversample_factor} effective samples)"
    )
    print("\nCheckpoints:")
    print(f"  Classifier: {classifier_checkpoint}")
    print(f"  Diffusion: {diffusion_checkpoint}")
    print("\nGenerated samples:")
    print(f"  Train samples: {train_samples_path} ({num_train_samples} samples)")
    print(f"  Val samples: {val_samples_path} ({num_val_samples} samples)")

    # Check if checkpoints exist
    print("\n" + "-" * 60)
    print("Checking checkpoints...")
    print("-" * 60)
    if not os.path.exists(classifier_checkpoint):
        raise FileNotFoundError(
            f"Classifier checkpoint not found: {classifier_checkpoint}\n"
            "Please train the classifier first using train_classifier.py"
        )
    print("✓ Classifier checkpoint found")

    if not os.path.exists(diffusion_checkpoint):
        raise FileNotFoundError(
            f"Diffusion checkpoint not found: {diffusion_checkpoint}\n"
            "Please train the diffusion model first using train_diffuse.py"
        )
    print("✓ Diffusion checkpoint found")

    # Generate or load non-5 samples
    print("\n" + "-" * 60)
    print("Preparing non-5 samples from diffusion model...")
    print("-" * 60)

    # Create data directory if it doesn't exist
    os.makedirs(data_dir, exist_ok=True)

    # Generate training samples if not exist
    if not os.path.exists(train_samples_path):
        print(
            f"\nTraining samples not found. Generating {num_train_samples} samples..."
        )
        generate_samples(
            checkpoint_path=diffusion_checkpoint,
            num_samples=num_train_samples,
            save_path=train_samples_path,
        )
    else:
        print(f"✓ Training samples found: {train_samples_path}")

    # Generate validation samples if not exist
    if not os.path.exists(val_samples_path):
        print(
            f"\nValidation samples not found. Generating {num_val_samples} samples..."
        )
        generate_samples(
            checkpoint_path=diffusion_checkpoint,
            num_samples=num_val_samples,
            save_path=val_samples_path,
        )
    else:
        print(f"✓ Validation samples found: {val_samples_path}")

    # Load generated samples
    print("\n" + "-" * 60)
    print("Loading generated non-5 samples...")
    print("-" * 60)
    train_non5_samples = torch.load(train_samples_path)
    val_non5_samples = torch.load(val_samples_path)
    print(f"✓ Loaded {len(train_non5_samples)} training non-5 samples")
    print(f"✓ Loaded {len(val_non5_samples)} validation non-5 samples")

    # Load real digit 5 datasets
    print("\n" + "-" * 60)
    print("Loading real digit 5 datasets...")
    print("-" * 60)
    train_digit5_dataset = get_filtered_mnist_only5(train=True, download=True)
    val_digit5_dataset = get_filtered_mnist_only5(train=False, download=True)
    print(f"✓ Loaded {len(train_digit5_dataset)} training digit 5 samples")
    print(f"✓ Loaded {len(val_digit5_dataset)} validation digit 5 samples")

    # Create datasets from generated samples (label=0 for "fake"/non-5)
    train_non5_dataset = GeneratedSamplesDataset(train_non5_samples, label=0)
    val_non5_dataset = GeneratedSamplesDataset(val_non5_samples, label=0)

    # Apply oversampling to training datasets for 5-shot experiment
    print("\n" + "-" * 60)
    print("Applying oversampling to training datasets...")
    print("-" * 60)
    print(
        f"Original training samples - Digit 5: {len(train_digit5_dataset)}, Non-5: {len(train_non5_dataset)}"
    )
    print(f"Oversample factor: {oversample_factor}")

    train_digit5_oversampled = OversampledDataset(
        train_digit5_dataset, oversample_factor=oversample_factor
    )
    train_non5_oversampled = OversampledDataset(
        train_non5_dataset, oversample_factor=oversample_factor
    )

    print(
        f"After oversampling - Digit 5: {len(train_digit5_oversampled)}, Non-5: {len(train_non5_oversampled)}"
    )

    # Combine real digit 5 (label=1) and generated non-5 (label=0)
    print("\n" + "-" * 60)
    print("Creating combined datasets...")
    print("-" * 60)
    # Note: digit5_dataset has label=5, we remap to label=1 for binary classification
    # non5_dataset already has label=0
    train_combined = CombinedDataset(
        train_digit5_oversampled,
        train_non5_oversampled,
        balance=True,
        label1=1,
        label2=0,
    )
    val_combined = CombinedDataset(
        val_digit5_dataset, val_non5_dataset, balance=True, label1=1, label2=0
    )
    print(f"✓ Combined training dataset: {len(train_combined)} samples (oversampled)")
    print(f"  - Real digit 5 (label=1): ~{len(train_combined) // 2} samples")
    print(f"  - Fake non-5 (label=0): ~{len(train_combined) // 2} samples")
    print(
        f"✓ Combined validation dataset: {len(val_combined)} samples (no oversampling)"
    )
    print(f"  - Real digit 5 (label=1): ~{len(val_combined) // 2} samples")
    print(f"  - Fake non-5 (label=0): ~{len(val_combined) // 2} samples")

    # Create dataloaders
    train_loader = create_dataloader(
        train_combined, batch_size=batch_size, shuffle=True
    )
    val_loader = create_dataloader(val_combined, batch_size=batch_size, shuffle=False)

    # Initialize discriminator module
    print("\n" + "-" * 60)
    print("Initializing discriminator module...")
    print("-" * 60)

    model = DiscriminatorDigit5Module(
        classifier_checkpoint=classifier_checkpoint,
        learning_rate=learning_rate,
        beta1=beta1,
    )
    print("✓ Discriminator module initialized")

    # Setup callbacks
    print("\n" + "-" * 60)
    print("Setting up callbacks...")
    print("-" * 60)

    # Save to different directory for 20-sample experiment
    checkpoint_callback = ModelCheckpoint(
        dirpath="checkpoints/nomse-discriminator-digit5-20shot/",
        filename="discriminator-digit5-20shot-{epoch:02d}-{val_acc:.4f}",
        monitor="val_acc",
        mode="max",
        save_top_k=3,
        verbose=True,
    )
    # OLD SETTINGS (full dataset):
    # dirpath="checkpoints/nomse-discriminator-digit5/"
    # filename="discriminator-digit5-{epoch:02d}-{val_acc:.4f}"
    # OLD 5-SHOT EXPERIMENT:
    # dirpath="checkpoints/nomse-discriminator-digit5-5shot/"
    # filename="discriminator-digit5-5shot-{epoch:02d}-{val_acc:.4f}"
    print("✓ ModelCheckpoint (saves top 3 by val_acc)")

    accuracy_threshold_callback = AccuracyThresholdCallback(
        threshold=accuracy_threshold,
        metric="val_acc",
    )
    print(f"✓ AccuracyThresholdCallback (stops at {accuracy_threshold:.1%})")

    # Visualization callback to see discriminator predictions on real and fake samples
    viz_callback = DiscriminatorVisualizationCallback(
        num_samples=16,
    )
    print("✓ DiscriminatorVisualizationCallback (16 samples with predictions)")

    # Test discriminator on all digits
    digit_test_callback = DiscriminatorDigitTestCallback(
        num_samples_per_digit=100,
    )
    print("✓ DiscriminatorDigitTestCallback (tests on all digits 0-9)")

    # Setup logger - 20 SAMPLES EXPERIMENT
    wandb_logger = WandbLogger(
        project="system2-nomse",
        name="discriminator-digit5-diffusion-20shot",
        log_model=False,
    )
    # OLD SETTINGS (full dataset):
    # name="discriminator-digit5-diffusion"
    # OLD 5-SHOT EXPERIMENT:
    # name="discriminator-digit5-diffusion-5shot"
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
    print("  Real samples: Digit 5 from MNIST")
    print("  Fake samples: Pre-generated diffusion non-5 (digits 0-4, 6-9)")
    print("  Training data: Balanced combination of real 5s and fake non-5s")
    print("  Discriminator: Pre-trained classifier adapted to binary")
    print("    - CNN layers: FROZEN (pre-trained)")
    print("    - FC2 layer: TRAINABLE (binary head)")
    print("  Task: Classify digit 5 (label=1) vs non-5 (label=0)")
    print(f"  Stopping criterion: val_acc >= {accuracy_threshold:.1%}")
    print("\nNOTE: Training will stop automatically when discriminator")
    print(f"      reaches {accuracy_threshold:.1%} accuracy on validation set!\n")

    trainer.fit(model, train_loader, val_loader)

    print("\n" + "=" * 60)
    print("Training completed!")
    print("=" * 60)
    print(f"\nBest checkpoint: {checkpoint_callback.best_model_path}")
    print(f"Best val_acc: {checkpoint_callback.best_model_score:.4f}")

    # Check if stopped due to threshold
    final_val_acc = trainer.callback_metrics.get("val_acc", 0)
    if final_val_acc >= accuracy_threshold:
        print(f"\n✓ Successfully reached {accuracy_threshold:.1%} accuracy threshold!")
        print("  The discriminator can now effectively distinguish")
        print("  digit 5 from non-5 digits (generated by diffusion).")
    print("\nThe trained discriminator can be used as an evaluator to judge")
    print("how close an image is to digit 5.")


if __name__ == "__main__":
    main()
