"""Custom callbacks for segmentation training."""

import lightning as L
import numpy as np
import torch
from lightning.pytorch.callbacks import Callback
from torch.utils.data import DataLoader

import wandb
from system2.lm import SegmentationModule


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
                wandb.Image(
                    noisy_img_uint8, caption=f"Noisy Input - Label: {labels[i].item()}"
                )
            )
            pred_masks_to_log.append(
                wandb.Image(
                    pred_mask_uint8, caption=f"Prediction - Label: {labels[i].item()}"
                )
            )
            gt_masks_to_log.append(
                wandb.Image(
                    gt_mask_uint8, caption=f"Ground Truth - Label: {labels[i].item()}"
                )
            )

        # Log to wandb
        if trainer.logger is not None and hasattr(trainer.logger, "experiment"):
            trainer.logger.experiment.log(  # type: ignore
                {
                    "val/noisy_inputs": noisy_images_to_log,
                    "val/predicted_masks": pred_masks_to_log,
                    "val/ground_truth_masks": gt_masks_to_log,
                    "epoch": trainer.current_epoch,
                }
            )

        pl_module.train()


class DomainEvaluationCallback(Callback):
    """Callback to evaluate on a separate domain dataset (e.g., 7-9 digits) during training on another domain (e.g., 0-6 digits)."""

    def __init__(
        self,
        eval_dataloader: DataLoader,
        domain_name: str = "target_domain",
        num_vis_samples: int = 8,
        eval_frequency: int = 1,
    ) -> None:
        """
        Initialize domain evaluation callback.

        Args:
            eval_dataloader: DataLoader for the evaluation domain (e.g., 7-9 digits)
            domain_name: Name for logging (e.g., "digits_7_9", "target_domain")
            num_vis_samples: Number of samples to visualize
            eval_frequency: Evaluate every N epochs (default: 1 = every epoch)
        """
        super().__init__()
        self.eval_dataloader: DataLoader = eval_dataloader
        self.domain_name: str = domain_name
        self.num_vis_samples: int = num_vis_samples
        self.eval_frequency: int = eval_frequency

    def on_validation_epoch_end(
        self, trainer: L.Trainer, pl_module: L.LightningModule
    ) -> None:
        """
        Evaluate on target domain at the end of validation epoch.

        Args:
            trainer: Lightning trainer
            pl_module: Lightning module
        """
        assert isinstance(pl_module, SegmentationModule)
        # Only evaluate every N epochs
        if trainer.current_epoch % self.eval_frequency != 0:
            return

        pl_module.eval()
        device = pl_module.device

        # Compute metrics over entire evaluation dataset
        total_loss: float = 0.0
        total_accuracy: float = 0.0
        total_iou: float = 0.0
        num_batches: int = 0

        # Get first batch for visualization initialization
        first_batch = next(iter(self.eval_dataloader))
        first_noisy_images: torch.Tensor
        first_gt_masks: torch.Tensor
        first_labels: torch.Tensor
        first_noisy_images, first_gt_masks, first_labels = first_batch

        # Move to device and get initial predictions
        first_noisy_images = first_noisy_images.to(device)
        first_gt_masks = first_gt_masks.to(device)

        with torch.no_grad():
            first_logits: torch.Tensor = pl_module(first_noisy_images)
            first_pred_masks_prob: torch.Tensor = torch.sigmoid(first_logits)

        # Initialize visualization tensors from first batch
        vis_noisy_images: torch.Tensor = first_noisy_images[: self.num_vis_samples]
        vis_gt_masks: torch.Tensor = first_gt_masks[: self.num_vis_samples]
        vis_pred_masks: torch.Tensor = first_pred_masks_prob[: self.num_vis_samples]
        vis_labels: torch.Tensor = first_labels[: self.num_vis_samples]

        # Compute metrics for first batch
        first_loss: torch.Tensor = pl_module.criterion_seg(first_logits, first_gt_masks)
        first_pred_masks_binary: torch.Tensor = first_pred_masks_prob > 0.5
        first_accuracy: torch.Tensor = (
            first_pred_masks_binary == first_gt_masks
        ).float().mean()
        first_intersection: torch.Tensor = (first_pred_masks_binary * first_gt_masks).sum()
        first_union: torch.Tensor = (
            first_pred_masks_binary.sum() + first_gt_masks.sum() - first_intersection
        )
        first_iou: torch.Tensor = (first_intersection + 1e-6) / (first_union + 1e-6)

        total_loss += first_loss.item()
        total_accuracy += first_accuracy.item()
        total_iou += first_iou.item()
        num_batches += 1

        # Process remaining batches
        with torch.no_grad():
            for batch_idx, batch in enumerate(self.eval_dataloader):
                # Skip first batch since we already processed it
                if batch_idx == 0:
                    continue

                noisy_images: torch.Tensor
                gt_masks: torch.Tensor
                labels: torch.Tensor
                noisy_images, gt_masks, labels = batch

                # Move to device
                noisy_images = noisy_images.to(device)
                gt_masks = gt_masks.to(device)

                # Get predictions
                logits: torch.Tensor = pl_module(noisy_images)
                pred_masks_prob: torch.Tensor = torch.sigmoid(logits)

                # Compute loss (using the module's criterion)
                loss: torch.Tensor = pl_module.criterion_seg(logits, gt_masks)

                # Compute metrics
                pred_masks_binary: torch.Tensor = pred_masks_prob > 0.5
                accuracy: torch.Tensor = (pred_masks_binary == gt_masks).float().mean()

                # Compute IoU
                intersection: torch.Tensor = (pred_masks_binary * gt_masks).sum()
                union: torch.Tensor = (
                    pred_masks_binary.sum() + gt_masks.sum() - intersection
                )
                iou: torch.Tensor = (intersection + 1e-6) / (union + 1e-6)

                total_loss += loss.item()
                total_accuracy += accuracy.item()
                total_iou += iou.item()
                num_batches += 1

        # Compute average metrics
        avg_loss: float = total_loss / num_batches if num_batches > 0 else 0.0
        avg_accuracy: float = total_accuracy / num_batches if num_batches > 0 else 0.0
        avg_iou: float = total_iou / num_batches if num_batches > 0 else 0.0

        # Log scalar metrics to wandb
        if trainer.logger is not None and hasattr(trainer.logger, "experiment"):
            log_dict = {
                f"{self.domain_name}/loss": avg_loss,
                f"{self.domain_name}/accuracy": avg_accuracy,
                f"{self.domain_name}/iou": avg_iou,
                "epoch": trainer.current_epoch,
            }
            trainer.logger.experiment.log(log_dict)  # type: ignore

        # Create visualizations
        if vis_noisy_images is not None:
            noisy_images_to_log = []
            pred_masks_to_log = []
            gt_masks_to_log = []

            for i in range(len(vis_noisy_images)):
                # Convert tensors to numpy
                noisy_img = vis_noisy_images[i].cpu().squeeze().numpy()
                pred_mask = vis_pred_masks[i].cpu().squeeze().numpy()
                gt_mask = vis_gt_masks[i].cpu().squeeze().numpy()

                # Denormalize noisy image (MNIST mean=0.1307, std=0.3081)
                noisy_img_denorm = noisy_img * 0.3081 + 0.1307
                noisy_img_uint8 = np.clip(noisy_img_denorm * 255, 0, 255).astype(
                    np.uint8
                )

                # Convert masks to [0, 255] range
                pred_mask_uint8 = (pred_mask * 255).astype(np.uint8)
                gt_mask_uint8 = (gt_mask * 255).astype(np.uint8)

                # Create wandb Images
                noisy_images_to_log.append(
                    wandb.Image(
                        noisy_img_uint8,
                        caption=f"Noisy Input - Label: {vis_labels[i].item()}",
                    )
                )
                pred_masks_to_log.append(
                    wandb.Image(
                        pred_mask_uint8,
                        caption=f"Prediction - Label: {vis_labels[i].item()}",
                    )
                )
                gt_masks_to_log.append(
                    wandb.Image(
                        gt_mask_uint8,
                        caption=f"Ground Truth - Label: {vis_labels[i].item()}",
                    )
                )

            # Log visualizations to wandb
            if trainer.logger is not None and hasattr(trainer.logger, "experiment"):
                trainer.logger.experiment.log(  # type: ignore
                    {
                        f"{self.domain_name}/noisy_inputs": noisy_images_to_log,
                        f"{self.domain_name}/predicted_masks": pred_masks_to_log,
                        f"{self.domain_name}/ground_truth_masks": gt_masks_to_log,
                        "epoch": trainer.current_epoch,
                    }
                )

        pl_module.train()

        # Print summary
        print(f"\n[{self.domain_name}] Epoch {trainer.current_epoch}:")
        print(f"  Loss: {avg_loss:.4f}")
        print(f"  Accuracy: {avg_accuracy:.4f}")
        print(f"  IoU: {avg_iou:.4f}")
