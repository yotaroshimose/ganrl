"""Custom callbacks for segmentation training."""

import lightning as L
import numpy as np
import torch
import wandb
from lightning.pytorch.callbacks import Callback


class SegmentationVisualizationCallback(Callback):
    """Callback to visualize segmentation results during training."""

    def __init__(self, num_samples: int = 8) -> None:
        """
        Initialize visualization callback.

        Args:
            num_samples: Number of samples to visualize
        """
        super().__init__()
        self.num_samples: int = num_samples

    def on_validation_epoch_end(
        self, trainer: L.Trainer, pl_module: L.LightningModule
    ) -> None:
        """
        Log visualization at the end of validation epoch.

        Args:
            trainer: Lightning trainer
            pl_module: Lightning module
        """
        # Get validation dataloader
        val_dataloader = trainer.val_dataloaders
        if val_dataloader is None:
            return

        # Get a batch of samples
        batch = next(iter(val_dataloader))
        noisy_images: torch.Tensor
        gt_masks: torch.Tensor
        labels: torch.Tensor
        noisy_images, gt_masks, labels = batch

        # Move to device
        noisy_images = noisy_images.to(pl_module.device)
        gt_masks = gt_masks.to(pl_module.device)

        # Limit to num_samples
        noisy_images = noisy_images[: self.num_samples]
        gt_masks = gt_masks[: self.num_samples]
        labels = labels[: self.num_samples]

        # Get predictions
        pl_module.eval()
        with torch.no_grad():
            logits: torch.Tensor = pl_module(noisy_images)
            pred_masks: torch.Tensor = torch.sigmoid(logits)

        # Create visualization
        noisy_images_to_log = []
        pred_masks_to_log = []
        gt_masks_to_log = []

        for i in range(len(noisy_images)):
            # Convert tensors to numpy
            noisy_img = noisy_images[i].cpu().squeeze().numpy()
            pred_mask = pred_masks[i].cpu().squeeze().numpy()
            gt_mask = gt_masks[i].cpu().squeeze().numpy()

            # Normalize noisy image to [0, 255] range
            # The image is normalized with mean=0.1307, std=0.3081
            # Denormalize first: img = img * std + mean
            noisy_img_denorm = noisy_img * 0.3081 + 0.1307
            # Clip to [0, 1] and scale to [0, 255]
            noisy_img_uint8 = np.clip(noisy_img_denorm * 255, 0, 255).astype(np.uint8)

            # Convert masks to [0, 255] range for wandb
            pred_mask_uint8 = (pred_mask * 255).astype(np.uint8)
            gt_mask_uint8 = (gt_mask * 255).astype(np.uint8)

            # Create separate wandb Images for each
            noisy_images_to_log.append(
                wandb.Image(noisy_img_uint8, caption=f"Noisy Input - Label: {labels[i].item()}")
            )
            pred_masks_to_log.append(
                wandb.Image(pred_mask_uint8, caption=f"Prediction - Label: {labels[i].item()}")
            )
            gt_masks_to_log.append(
                wandb.Image(gt_mask_uint8, caption=f"Ground Truth - Label: {labels[i].item()}")
            )

        # Log to wandb
        if trainer.logger is not None and hasattr(trainer.logger, "experiment"):
            trainer.logger.experiment.log(  # type: ignore
                {
                    "noisy_inputs": noisy_images_to_log,
                    "predicted_masks": pred_masks_to_log,
                    "ground_truth_masks": gt_masks_to_log,
                    "epoch": trainer.current_epoch,
                }
            )

        pl_module.train()
