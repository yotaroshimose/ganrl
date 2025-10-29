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

    # Hyperparameters
    learning_rate: float = 1e-4  # Discriminator learning rate (only trains FC2 layer)
    beta1: float = 0.5
    batch_size: int = 128
    max_epochs: int = 50
    accuracy_threshold: float = 0.99  # Stop when val_acc >= 99%

    # Checkpoint paths
    classifier_checkpoint: str = (
        "checkpoints/nomse-classifier/classifier-epoch=06-val_acc=0.9949.ckpt"
    )
    diffusion_checkpoint: str = (
        "checkpoints/nomse-diffuse/diffusion-epoch=26-val_loss=0.0274.ckpt"
    )

    # Generated samples paths
    data_dir: str = "data/generated_non5_samples"
    train_samples_path: str = os.path.join(data_dir, "train_non5_samples.pt")
    val_samples_path: str = os.path.join(data_dir, "val_non5_samples.pt")

    # Number of samples to generate
    num_train_samples: int = 10000  # Match roughly 2x the real digit 5 training set
    num_val_samples: int = 2000  # Match roughly 2x the real digit 5 validation set

    print("\nHyperparameters:")
    print("-" * 60)
    print(f"Learning rate: {learning_rate}")
    print(f"Beta1: {beta1}")
    print(f"Batch size: {batch_size}")
    print(f"Max epochs: {max_epochs}")
    print(f"Accuracy threshold: {accuracy_threshold:.1%}")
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

    # Combine real digit 5 (label=1) and generated non-5 (label=0)
    print("\n" + "-" * 60)
    print("Creating combined datasets...")
    print("-" * 60)
    # Note: digit5_dataset has label=5, we remap to label=1 for binary classification
    # non5_dataset already has label=0
    train_combined = CombinedDataset(
        train_digit5_dataset, train_non5_dataset, balance=True, label1=1, label2=0
    )
    val_combined = CombinedDataset(
        val_digit5_dataset, val_non5_dataset, balance=True, label1=1, label2=0
    )
    print(f"✓ Combined training dataset: {len(train_combined)} samples")
    print(f"  - Real digit 5 (label=1): ~{len(train_combined) // 2} samples")
    print(f"  - Fake non-5 (label=0): ~{len(train_combined) // 2} samples")
    print(f"✓ Combined validation dataset: {len(val_combined)} samples")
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

    checkpoint_callback = ModelCheckpoint(
        dirpath="checkpoints/nomse-discriminator-digit5/",
        filename="discriminator-digit5-{epoch:02d}-{val_acc:.4f}",
        monitor="val_acc",
        mode="max",
        save_top_k=3,
        verbose=True,
    )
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

    # Setup logger
    wandb_logger = WandbLogger(
        project="system2-nomse",
        name="discriminator-digit5-diffusion",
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
