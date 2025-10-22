"""Modular training utilities for adversarial segmentation."""

import glob
import os
from typing import Dict, List, Optional, Tuple

import lightning as L
from lightning.pytorch.callbacks import Callback, EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger
from torch.utils.data import DataLoader

from system2.lm import SegmentationModule


def find_best_checkpoint(
    checkpoint_dir: str, metric_name: str = "digits_0_6_val_iou"
) -> str:
    """
    Find the best checkpoint in a directory.

    Args:
        checkpoint_dir: Directory containing checkpoints
        metric_name: Name of metric in filename (e.g., "digits_0_6_val_iou")

    Returns:
        Path to the best checkpoint

    Raises:
        FileNotFoundError: If no checkpoints found
    """
    checkpoint_pattern: str = os.path.join(checkpoint_dir, "*.ckpt")
    checkpoints: List[str] = glob.glob(checkpoint_pattern)

    if not checkpoints:
        raise FileNotFoundError(
            f"No checkpoints found in {checkpoint_dir}. Please run pre-training first."
        )

    # Find checkpoint with highest IoU (from filename)
    # Filename format: unet-epoch=XX-digits_0_6_val_iou=X.XXXX.ckpt
    try:
        best_checkpoint: str = max(
            checkpoints,
            key=lambda x: float(x.split(f"{metric_name}=")[1].replace(".ckpt", "")),
        )
    except (IndexError, ValueError):
        # Fallback: just use the most recent checkpoint
        print(f"Warning: Could not parse metric '{metric_name}' from filenames.")
        print("Using most recent checkpoint instead.")
        best_checkpoint = max(checkpoints, key=os.path.getmtime)

    print(f"\nFound best checkpoint: {best_checkpoint}")
    return best_checkpoint


def load_best_checkpoint(
    checkpoint_dir: str,
    learning_rate: Optional[float] = None,
    metric_name: str = "digits_0_6_val_iou",
) -> SegmentationModule:
    """
    Load the best model from checkpoint directory.

    Args:
        checkpoint_dir: Directory containing checkpoints
        learning_rate: If provided, update the model's learning rate
        metric_name: Name of metric in checkpoint filename

    Returns:
        Loaded SegmentationModule
    """
    best_checkpoint_path: str = find_best_checkpoint(checkpoint_dir, metric_name)

    print(f"Loading checkpoint: {best_checkpoint_path}")
    model: SegmentationModule = SegmentationModule.load_from_checkpoint(
        best_checkpoint_path
    )

    # Update learning rate if specified
    if learning_rate is not None:
        print(f"Updating learning rate: {model.learning_rate} -> {learning_rate}")
        model.learning_rate = learning_rate

    return model


def create_trainer(
    max_epochs: int,
    checkpoint_dir: str,
    logger: WandbLogger,
    callbacks: Optional[List[Callback]] = None,
    accelerator: str = "gpu",
    log_every_n_steps: int = 10,
    checkpoint_metric: str = "digits_0_6/val_iou",
    checkpoint_mode: str = "max",
) -> L.Trainer:
    """
    Create a configured Lightning Trainer.

    Args:
        max_epochs: Maximum number of training epochs
        checkpoint_dir: Directory to save checkpoints
        logger: WandB logger instance
        callbacks: Additional callbacks (visualization, evaluation, etc.)
        accelerator: Device accelerator ("gpu", "cpu", etc.)
        log_every_n_steps: Logging frequency
        checkpoint_metric: Metric to monitor for checkpointing (default: IoU)
        checkpoint_mode: "min" or "max" for the checkpoint metric

    Returns:
        Configured Lightning Trainer
    """
    # Create checkpoint directory if it doesn't exist
    os.makedirs(checkpoint_dir, exist_ok=True)

    # Default callbacks
    checkpoint_callback: ModelCheckpoint = ModelCheckpoint(
        dirpath=checkpoint_dir,
        filename="unet-{epoch:02d}-{" + checkpoint_metric.replace("/", "_") + ":.4f}",
        monitor=checkpoint_metric,
        mode=checkpoint_mode,
        save_top_k=3,
        verbose=True,
    )

    early_stopping_callback: EarlyStopping = EarlyStopping(
        monitor=checkpoint_metric, patience=10, mode=checkpoint_mode, verbose=True
    )

    # Combine with user-provided callbacks
    all_callbacks: List[Callback] = [checkpoint_callback, early_stopping_callback]
    if callbacks:
        all_callbacks.extend(callbacks)

    # Create trainer
    trainer: L.Trainer = L.Trainer(
        max_epochs=max_epochs,
        accelerator=accelerator,
        callbacks=all_callbacks,
        logger=logger,
        log_every_n_steps=log_every_n_steps,
        enable_progress_bar=True,
        enable_model_summary=True,
    )

    return trainer


def train_adversarial_model(
    model: SegmentationModule,
    train_loader: DataLoader,
    val_loader: DataLoader,
    max_epochs: int,
    checkpoint_dir: str,
    logger: WandbLogger,
    eval_loader: Optional[DataLoader] = None,
    eval_domain_name: str = "eval_domain",
    additional_callbacks: Optional[List[Callback]] = None,
) -> Tuple[str, Dict[str, float]]:
    """
    Train adversarial segmentation model.

    Args:
        model: SegmentationModule to train
        train_loader: Training data loader
        val_loader: Validation data loader
        max_epochs: Maximum number of epochs
        checkpoint_dir: Directory to save checkpoints
        logger: WandB logger
        eval_loader: Optional evaluation loader (e.g., for cross-domain eval)
        eval_domain_name: Name for evaluation domain logging
        additional_callbacks: Extra callbacks (e.g., visualization)

    Returns:
        Tuple of (best_checkpoint_path, best_metrics_dict)
    """
    # Import callbacks here to avoid circular imports
    from system2.callbacks import (
        DomainEvaluationCallback,
        SegmentationVisualizationCallback,
    )

    # Setup callbacks
    callbacks: List[Callback] = []

    # Visualization callback
    callbacks.append(SegmentationVisualizationCallback(num_samples=8))

    # Domain evaluation callback (if provided)
    if eval_loader is not None:
        callbacks.append(
            DomainEvaluationCallback(
                eval_dataloader=eval_loader,
                domain_name=eval_domain_name,
                num_vis_samples=8,
                eval_frequency=1,
            )
        )

    # Add user-provided callbacks
    if additional_callbacks:
        callbacks.extend(additional_callbacks)

    # Create trainer
    trainer: L.Trainer = create_trainer(
        max_epochs=max_epochs,
        checkpoint_dir=checkpoint_dir,
        logger=logger,
        callbacks=callbacks,
    )

    print(f"\nStarting training for {max_epochs} epochs...")
    print(f"Checkpoints will be saved to: {checkpoint_dir}")

    # Train the model
    trainer.fit(model, train_loader, val_loader)

    # Get best checkpoint info
    best_checkpoint_path: str = trainer.checkpoint_callback.best_model_path  # type: ignore
    best_val_loss: float = trainer.checkpoint_callback.best_model_score.item()  # type: ignore

    best_metrics: Dict[str, float] = {
        "best_val_loss": best_val_loss,
    }

    print("\nTraining complete!")
    print(f"Best checkpoint: {best_checkpoint_path}")
    print(f"Best validation loss: {best_val_loss:.4f}")

    return best_checkpoint_path, best_metrics
