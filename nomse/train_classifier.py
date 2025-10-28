"""Training script for MNIST digit classifier (excluding digit 5)."""

import lightning as L
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger

from nomse.data import create_dataloader, get_filtered_mnist_no5
from nomse.lm_classifier import ClassifierModule


def main() -> None:
    """Main training function."""
    print("=" * 60)
    print("MNIST Digit Classifier Training (Excluding Digit 5)")
    print("=" * 60)

    # Hyperparameters
    num_classes: int = 9  # 0-9 excluding 5
    learning_rate: float = 1e-3
    batch_size: int = 128
    max_epochs: int = 50

    print("\nHyperparameters:")
    print("-" * 60)
    print(f"Number of classes: {num_classes} (0,1,2,3,4,6,7,8,9)")
    print(f"Learning rate: {learning_rate}")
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
    print("Initializing Classifier model...")
    print("-" * 60)
    model = ClassifierModule(
        num_classes=num_classes,
        learning_rate=learning_rate,
    )
    print("Simple CNN classifier initialized")

    # Setup callbacks
    checkpoint_callback = ModelCheckpoint(
        dirpath="checkpoints/nomse-classifier/",
        filename="classifier-{epoch:02d}-{val_acc:.4f}",
        monitor="val_acc",
        mode="max",
        save_top_k=3,
        verbose=True,
    )

    early_stopping_callback = EarlyStopping(
        monitor="val_loss",
        patience=10,
        mode="min",
        verbose=True,
    )

    # Setup logger
    wandb_logger = WandbLogger(
        project="system2-nomse",
        name="classifier-mnist-no5",
        log_model=False,
    )

    # Create trainer
    print("\n" + "-" * 60)
    print("Setting up trainer...")
    print("-" * 60)
    trainer = L.Trainer(
        max_epochs=max_epochs,
        callbacks=[checkpoint_callback, early_stopping_callback],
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
    print("\nTraining digit classifier on 9 classes (0,1,2,3,4,6,7,8,9)")
    print("This classifier can be used to evaluate generated samples!\n")

    trainer.fit(model, train_loader, val_loader)

    print("\n" + "=" * 60)
    print("Training completed!")
    print("=" * 60)
    print(f"\nBest checkpoint: {checkpoint_callback.best_model_path}")
    print(f"Best val_acc: {checkpoint_callback.best_model_score:.4f}")

    # Test on validation set
    print("\n" + "=" * 60)
    print("Evaluating on validation set...")
    print("=" * 60)
    test_results = trainer.test(model, val_loader)
    print(f"\nTest accuracy: {test_results[0]['test_acc']:.4f}")
    print(f"Test loss: {test_results[0]['test_loss']:.4f}")


if __name__ == "__main__":
    main()
