"""Lightning module for training segmentation model."""

import lightning as L
import torch
import torch.nn as nn

from system2.tm import ResNet34Discriminator, UNet


class SegmentationModule(L.LightningModule):
    """Lightning module for training segmentation model."""

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_channels: int = 64,
        learning_rate: float = 1e-3,
        adversarial_weight: float = 0.1,
    ) -> None:
        """
        Initialize segmentation module with adversarial training.

        Args:
            in_channels: Number of input channels
            out_channels: Number of output channels
            base_channels: Base number of channels in U-Net
            learning_rate: Learning rate for optimizer
            adversarial_weight: Weight for adversarial loss
        """
        super().__init__()
        self.save_hyperparameters()

        # Generator (segmentation model)
        self.generator: UNet = UNet(
            in_channels=in_channels,
            out_channels=out_channels,
            base_channels=base_channels,
        )

        # Discriminator (ResNet34 taking concatenated noisy_image + segmentation)
        self.discriminator: ResNet34Discriminator = ResNet34Discriminator(
            in_channels=in_channels + out_channels
        )

        # Hyperparameters
        self.learning_rate: float = learning_rate
        self.adversarial_weight: float = adversarial_weight

        # Loss functions
        self.criterion_seg: nn.BCEWithLogitsLoss = nn.BCEWithLogitsLoss()
        self.criterion_adv: nn.BCEWithLogitsLoss = nn.BCEWithLogitsLoss()

        # Automatic optimization disabled for GAN training
        self.automatic_optimization = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through generator.

        Args:
            x: Input tensor

        Returns:
            Output logits
        """
        return self.generator(x)

    def training_step(
        self, batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor], batch_idx: int
    ) -> None:
        """
        Training step with adversarial training.

        Args:
            batch: Tuple of (noisy_images, masks, labels)
            batch_idx: Batch index
        """
        noisy_images: torch.Tensor
        masks: torch.Tensor
        labels: torch.Tensor
        opt_g: torch.optim.Optimizer
        opt_d: torch.optim.Optimizer

        noisy_images, masks, labels = batch

        opt_g, opt_d = self.optimizers()  # type: ignore
        # ---------------------
        # Train Discriminator
        # ---------------------
        opt_d.zero_grad()

        # Generate fake segmentation maps
        fake_logits: torch.Tensor = self.generator(noisy_images)
        fake_masks: torch.Tensor = torch.sigmoid(fake_logits)

        # Real samples: concatenate noisy_images with ground truth masks
        real_input: torch.Tensor = torch.cat([noisy_images, masks], dim=1)
        real_pred: torch.Tensor = self.discriminator(real_input)
        real_labels: torch.Tensor = torch.ones_like(real_pred)
        d_loss_real: torch.Tensor = self.criterion_adv(real_pred, real_labels)

        # Fake samples: concatenate noisy_images with generated masks
        fake_input: torch.Tensor = torch.cat([noisy_images, fake_masks.detach()], dim=1)
        fake_pred: torch.Tensor = self.discriminator(fake_input)
        fake_labels: torch.Tensor = torch.zeros_like(fake_pred)
        d_loss_fake: torch.Tensor = self.criterion_adv(fake_pred, fake_labels)

        # Total discriminator loss
        d_loss: torch.Tensor = (d_loss_real + d_loss_fake) / 2
        self.manual_backward(d_loss)
        opt_d.step()

        # ---------------------
        # Train Generator
        # ---------------------
        opt_g.zero_grad()

        # Generate segmentation maps
        gen_logits: torch.Tensor = self.generator(noisy_images)
        gen_masks: torch.Tensor = torch.sigmoid(gen_logits)

        # Adversarial loss (fool discriminator)
        gen_input: torch.Tensor = torch.cat([noisy_images, gen_masks], dim=1)
        gen_pred: torch.Tensor = self.discriminator(gen_input)
        gen_labels: torch.Tensor = torch.ones_like(gen_pred)
        g_loss: torch.Tensor = self.criterion_adv(gen_pred, gen_labels)

        self.manual_backward(g_loss)
        opt_g.step()

        # Compute metrics
        with torch.no_grad():
            preds: torch.Tensor = gen_masks > 0.5
            accuracy: torch.Tensor = (preds == masks).float().mean()
            iou: torch.Tensor = self._compute_iou(preds, masks)

        # Log metrics (with digits_0_6 prefix for clarity)
        self.log("train_g_loss", g_loss, prog_bar=True)
        self.log("train_d_loss", d_loss, prog_bar=True)
        self.log("digits_0_6/train_accuracy", accuracy, prog_bar=True)
        self.log("digits_0_6/train_iou", iou, prog_bar=True)

    def validation_step(
        self, batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor], batch_idx: int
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
        loss: torch.Tensor = self.criterion_seg(logits, masks)

        # Compute metrics
        preds: torch.Tensor = torch.sigmoid(logits) > 0.5
        accuracy: torch.Tensor = (preds == masks).float().mean()
        iou: torch.Tensor = self._compute_iou(preds, masks)

        # Log metrics (with digits_0_6 prefix for clarity)
        self.log("val_loss", loss, prog_bar=True)  # Keep for checkpoint monitoring
        self.log("digits_0_6/val_loss", loss, prog_bar=False)
        self.log("digits_0_6/val_accuracy", accuracy, prog_bar=True)
        self.log("digits_0_6/val_iou", iou, prog_bar=True)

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

    def set_learning_rate(self, learning_rate: float) -> None:
        """
        Update the learning rate for fine-tuning.

        This should be called before creating a new trainer for fine-tuning.

        Args:
            learning_rate: New learning rate value
        """
        print(f"Updating learning rate: {self.learning_rate} -> {learning_rate}")
        self.learning_rate = learning_rate
        # Update hparams for logging
        self.hparams.learning_rate = learning_rate  # type: ignore

    def configure_optimizers(self) -> tuple[list[torch.optim.Optimizer], list]:
        """
        Configure optimizers for generator and discriminator.

        Returns:
            Tuple of optimizer lists
        """
        opt_g: torch.optim.Adam = torch.optim.Adam(
            self.generator.parameters(), lr=self.learning_rate
        )
        opt_d: torch.optim.Adam = torch.optim.Adam(
            self.discriminator.parameters(), lr=self.learning_rate
        )
        return [opt_g, opt_d], []
