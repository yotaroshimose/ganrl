"""Lightning module for training segmentation model."""

from typing import Tuple

import lightning as L
import torch
import torch.nn as nn

from system2.tm import UNet


class SegmentationModule(L.LightningModule):
    """Lightning module for training segmentation model."""

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_channels: int = 64,
        learning_rate: float = 1e-3,
    ) -> None:
        """
        Initialize segmentation module.

        Args:
            in_channels: Number of input channels
            out_channels: Number of output channels
            base_channels: Base number of channels in U-Net
            learning_rate: Learning rate for optimizer
        """
        super().__init__()
        self.save_hyperparameters()

        # Model
        self.model: UNet = UNet(
            in_channels=in_channels,
            out_channels=out_channels,
            base_channels=base_channels,
        )

        # Hyperparameters
        self.learning_rate: float = learning_rate

        # Loss function (Binary Cross Entropy with logits)
        self.criterion: nn.BCEWithLogitsLoss = nn.BCEWithLogitsLoss()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor

        Returns:
            Output logits
        """
        return self.model(x)

    def training_step(
        self, batch: Tuple[torch.Tensor, torch.Tensor, torch.Tensor], batch_idx: int
    ) -> torch.Tensor:
        """
        Training step.

        Args:
            batch: Tuple of (noisy_images, masks, labels)
            batch_idx: Batch index

        Returns:
            Loss value
        """
        noisy_images: torch.Tensor
        masks: torch.Tensor
        labels: torch.Tensor
        noisy_images, masks, labels = batch

        # Forward pass
        logits: torch.Tensor = self(noisy_images)

        # Compute loss
        loss: torch.Tensor = self.criterion(logits, masks)

        # Compute metrics
        with torch.no_grad():
            preds: torch.Tensor = torch.sigmoid(logits) > 0.5
            accuracy: torch.Tensor = (preds == masks).float().mean()
            iou: torch.Tensor = self._compute_iou(preds, masks)

        # Log metrics
        self.log("train_loss", loss, prog_bar=True)
        self.log("train_accuracy", accuracy, prog_bar=True)
        self.log("train_iou", iou, prog_bar=True)

        return loss

    def validation_step(
        self, batch: Tuple[torch.Tensor, torch.Tensor, torch.Tensor], batch_idx: int
    ) -> torch.Tensor:
        """
        Validation step.

        Args:
            batch: Tuple of (noisy_images, masks, labels)
            batch_idx: Batch index

        Returns:
            Loss value
        """
        noisy_images: torch.Tensor
        masks: torch.Tensor
        labels: torch.Tensor
        noisy_images, masks, labels = batch

        # Forward pass
        logits: torch.Tensor = self(noisy_images)

        # Compute loss
        loss: torch.Tensor = self.criterion(logits, masks)

        # Compute metrics
        preds: torch.Tensor = torch.sigmoid(logits) > 0.5
        accuracy: torch.Tensor = (preds == masks).float().mean()
        iou: torch.Tensor = self._compute_iou(preds, masks)

        # Log metrics
        self.log("val_loss", loss, prog_bar=True)
        self.log("val_accuracy", accuracy, prog_bar=True)
        self.log("val_iou", iou, prog_bar=True)

        return loss

    def _compute_iou(
        self, preds: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6
    ) -> torch.Tensor:
        """
        Compute Intersection over Union (IoU) metric.

        Args:
            preds: Predicted binary masks
            targets: Ground truth binary masks
            eps: Small epsilon to avoid division by zero

        Returns:
            IoU score
        """
        intersection: torch.Tensor = (preds * targets).sum()
        union: torch.Tensor = preds.sum() + targets.sum() - intersection
        iou: torch.Tensor = (intersection + eps) / (union + eps)
        return iou

    def configure_optimizers(self) -> torch.optim.Optimizer:
        """
        Configure optimizer.

        Returns:
            Optimizer instance
        """
        optimizer: torch.optim.Adam = torch.optim.Adam(
            self.parameters(), lr=self.learning_rate
        )
        return optimizer
