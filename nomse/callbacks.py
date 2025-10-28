"""Custom callbacks for GAN and Flow Matching training visualization."""

import lightning as L
import numpy as np
import torch
from lightning.pytorch.callbacks import Callback

import wandb
from nomse.lm import GANModule
from nomse.lm_flow import FlowMatchingModule
from nomse.lm_diffuse import DiffusionModule
from nomse.lm_dgpo import DGPOModule


class GANVisualizationCallback(Callback):
    """Callback to visualize generated images during GAN training."""

    def __init__(self, num_samples: int = 16, fixed_noise: bool = True) -> None:
        """
        Initialize GAN visualization callback.

        Args:
            num_samples: Number of samples to generate and visualize
            fixed_noise: If True, use fixed noise for consistent visualization
        """
        super().__init__()
        self.num_samples: int = num_samples
        self.fixed_noise: bool = fixed_noise
        self.noise: torch.Tensor | None = None

    def on_validation_epoch_end(
        self, trainer: L.Trainer, pl_module: L.LightningModule
    ) -> None:
        """
        Log generated images at the end of validation epoch.

        Works with GANModule, FlowMatchingModule, and DiffusionModule.

        Args:
            trainer: Lightning trainer
            pl_module: Lightning module
        """
        pl_module.eval()

        # Check if it's a GAN, Flow Matching, or Diffusion module
        if isinstance(pl_module, GANModule):
            # GAN module
            if self.noise is None or not self.fixed_noise:
                self.noise = torch.randn(
                    self.num_samples, pl_module.latent_dim, 1, 1, device=pl_module.device
                )
            with torch.no_grad():
                fake_images: torch.Tensor = pl_module.generator(self.noise)
        elif isinstance(pl_module, (FlowMatchingModule, DiffusionModule)):
            # Flow Matching or Diffusion module
            with torch.no_grad():
                fake_images: torch.Tensor = pl_module(
                    shape=(self.num_samples, 1, 28, 28),
                    device=pl_module.device
                )
        else:
            return

        real_images: torch.Tensor | None
        real_labels: torch.Tensor | None

        # Get real images for comparison
        val_dataloader = trainer.val_dataloaders
        if val_dataloader is not None:
            real_batch = next(iter(val_dataloader))
            real_images = real_batch[0][: self.num_samples].to(pl_module.device)
            real_labels = real_batch[1][: self.num_samples]
        else:
            real_images = None
            real_labels = None

        # Create visualization
        fake_images_to_log = []
        real_images_to_log = []

        for i in range(len(fake_images)):
            # Convert fake image to numpy
            fake_img = fake_images[i].cpu().squeeze().numpy()

            # Convert to [0, 255] range based on model type
            if isinstance(pl_module, GANModule):
                # GAN output: [-1, 1] (tanh)
                fake_img_uint8 = ((fake_img + 1) * 127.5).clip(0, 255).astype(np.uint8)
            else:
                # Flow matching / Diffusion output: normalized like MNIST
                fake_img_denorm = fake_img * 0.3081 + 0.1307
                fake_img_uint8 = np.clip(fake_img_denorm * 255, 0, 255).astype(np.uint8)

            # Create wandb Image
            fake_images_to_log.append(
                wandb.Image(fake_img_uint8, caption=f"Generated #{i + 1}")
            )

            # Add real images if available
            if (
                real_images is not None
                and i < len(real_images)
                and real_labels is not None
            ):
                real_img = real_images[i].cpu().squeeze().numpy()

                # Real images are normalized with mean=0.1307, std=0.3081
                # Denormalize: img = img * std + mean
                real_img_denorm = real_img * 0.3081 + 0.1307
                real_img_uint8 = np.clip(real_img_denorm * 255, 0, 255).astype(np.uint8)

                real_images_to_log.append(
                    wandb.Image(
                        real_img_uint8,
                        caption=f"Real - Label: {real_labels[i].item()}",
                    )
                )

        # Log to wandb
        if trainer.logger is not None and hasattr(trainer.logger, "experiment"):
            log_dict = {
                "generated_images": fake_images_to_log,
                "epoch": trainer.current_epoch,
            }
            if real_images_to_log:
                log_dict["real_images"] = real_images_to_log

            trainer.logger.experiment.log(log_dict)  # type: ignore

        pl_module.train()


class GANProgressVisualizationCallback(Callback):
    """Callback to track GAN training progress with grid visualization."""

    def __init__(
        self, num_samples: int = 64, log_frequency: int = 5, grid_size: int = 8
    ) -> None:
        """
        Initialize GAN progress visualization callback.

        Args:
            num_samples: Number of samples to generate (should be grid_size^2)
            log_frequency: Log every N epochs
            grid_size: Size of the grid (e.g., 8x8 = 64 images)
        """
        super().__init__()
        self.num_samples: int = num_samples
        self.log_frequency: int = log_frequency
        self.grid_size: int = grid_size
        self.noise: torch.Tensor | None = None

    def on_validation_epoch_end(
        self, trainer: L.Trainer, pl_module: L.LightningModule
    ) -> None:
        """
        Log grid of generated images every N epochs.

        Works with GANModule, FlowMatchingModule, and DiffusionModule.

        Args:
            trainer: Lightning trainer
            pl_module: Lightning module
        """
        # Only log every N epochs
        if trainer.current_epoch % self.log_frequency != 0:
            return

        pl_module.eval()

        # Check if it's a GAN, Flow Matching, or Diffusion module
        if isinstance(pl_module, GANModule):
            # GAN module
            if self.noise is None:
                self.noise = torch.randn(
                    self.num_samples, pl_module.latent_dim, 1, 1, device=pl_module.device
                )
            with torch.no_grad():
                fake_images: torch.Tensor = pl_module.generator(self.noise)
        elif isinstance(pl_module, (FlowMatchingModule, DiffusionModule)):
            # Flow Matching or Diffusion module
            with torch.no_grad():
                fake_images: torch.Tensor = pl_module(
                    shape=(self.num_samples, 1, 28, 28),
                    device=pl_module.device
                )
        else:
            return

        # Create grid of images
        # fake_images shape: (num_samples, 1, 28, 28)
        # Reshape to (grid_size, grid_size, 28, 28)
        fake_images_np = fake_images.cpu().squeeze(1).numpy()

        # Convert to [0, 255] based on model type
        if isinstance(pl_module, GANModule):
            # GAN output: [-1, 1] (tanh)
            fake_images_np = ((fake_images_np + 1) * 127.5).clip(0, 255).astype(np.uint8)
        else:
            # Flow matching / Diffusion output: normalized like MNIST
            fake_images_np = fake_images_np * 0.3081 + 0.1307
            fake_images_np = np.clip(fake_images_np * 255, 0, 255).astype(np.uint8)

        # Create grid
        rows = []
        for i in range(self.grid_size):
            row_images = fake_images_np[i * self.grid_size : (i + 1) * self.grid_size]
            row = np.concatenate(row_images, axis=1)  # Concatenate horizontally
            rows.append(row)

        grid = np.concatenate(rows, axis=0)  # Concatenate vertically

        # Log to wandb
        if trainer.logger is not None and hasattr(trainer.logger, "experiment"):
            trainer.logger.experiment.log(  # type: ignore
                {
                    "generated_grid": wandb.Image(
                        grid, caption=f"Epoch {trainer.current_epoch}"
                    ),
                    "epoch": trainer.current_epoch,
                }
            )

        pl_module.train()


class AccuracyThresholdCallback(Callback):
    """Callback to stop training when validation accuracy reaches threshold."""

    def __init__(self, threshold: float = 0.99, metric: str = "val_d_acc") -> None:
        """
        Initialize accuracy threshold callback.

        Args:
            threshold: Accuracy threshold to trigger stopping (e.g., 0.99 for 99%)
            metric: Metric name to monitor (default: "val_d_acc")
        """
        super().__init__()
        self.threshold = threshold
        self.metric = metric

    def on_validation_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        """
        Check if validation accuracy reached threshold and stop training.

        Args:
            trainer: Lightning trainer
            pl_module: Lightning module
        """
        # Get current metric value
        if self.metric in trainer.callback_metrics:
            current_value = trainer.callback_metrics[self.metric].item()

            # Check if threshold reached
            if current_value >= self.threshold:
                print("\n" + "=" * 60)
                print(f"🎯 ACCURACY THRESHOLD REACHED!")
                print(f"   {self.metric} = {current_value:.4f} >= {self.threshold:.4f}")
                print(f"   Stopping training at epoch {trainer.current_epoch}")
                print("=" * 60 + "\n")

                # Stop training
                trainer.should_stop = True


class DGPOVisualizationCallback(Callback):
    """Callback to visualize DGPO training progress with online vs reference comparison."""

    def __init__(self, num_samples: int = 16) -> None:
        """
        Initialize DGPO visualization callback.

        Args:
            num_samples: Number of samples to generate from each model
        """
        super().__init__()
        self.num_samples: int = num_samples

    def on_validation_epoch_end(
        self, trainer: L.Trainer, pl_module: L.LightningModule
    ) -> None:
        """
        Log generated images from online and reference models.

        Args:
            trainer: Lightning trainer
            pl_module: Lightning module (should be DGPOModule)
        """
        # Only works with DGPOModule
        if not isinstance(pl_module, DGPOModule):
            return

        pl_module.eval()

        with torch.no_grad():
            # Generate samples from online model
            online_samples = pl_module.generate_samples(
                batch_size=self.num_samples,
                use_online=True,
                num_steps=pl_module.num_sampling_steps,
            )
            online_rewards = pl_module.compute_reward(online_samples)

            # Generate samples from reference model
            reference_samples = pl_module.generate_samples(
                batch_size=self.num_samples,
                use_online=False,
                num_steps=pl_module.num_sampling_steps,
            )
            reference_rewards = pl_module.compute_reward(reference_samples)

        # Denormalize images
        online_images_np = online_samples.cpu().squeeze(1).numpy()
        online_images_np = online_images_np * 0.3081 + 0.1307
        online_images_np = np.clip(online_images_np * 255, 0, 255).astype(np.uint8)

        reference_images_np = reference_samples.cpu().squeeze(1).numpy()
        reference_images_np = reference_images_np * 0.3081 + 0.1307
        reference_images_np = np.clip(reference_images_np * 255, 0, 255).astype(np.uint8)

        online_rewards_np = online_rewards.cpu().numpy()
        reference_rewards_np = reference_rewards.cpu().numpy()

        # Create wandb images with captions
        online_images_to_log = []
        reference_images_to_log = []

        for i in range(self.num_samples):
            online_images_to_log.append(
                wandb.Image(
                    online_images_np[i],
                    caption=f"Online #{i+1} | R={online_rewards_np[i]:.3f}",
                )
            )
            reference_images_to_log.append(
                wandb.Image(
                    reference_images_np[i],
                    caption=f"Reference #{i+1} | R={reference_rewards_np[i]:.3f}",
                )
            )

        # Log to wandb
        if trainer.logger is not None and hasattr(trainer.logger, "experiment"):
            trainer.logger.experiment.log(  # type: ignore
                {
                    "online_samples": online_images_to_log,
                    "reference_samples": reference_images_to_log,
                    "online_mean_reward": online_rewards.mean().item(),
                    "reference_mean_reward": reference_rewards.mean().item(),
                    "epoch": trainer.current_epoch,
                }
            )

        pl_module.train()


class DGPOProgressVisualizationCallback(Callback):
    """Callback to track DGPO training progress with grid comparison."""

    def __init__(
        self, num_samples: int = 16, log_frequency: int = 5, grid_size: int = 4
    ) -> None:
        """
        Initialize DGPO progress visualization callback.

        Args:
            num_samples: Number of samples to generate from each model (should be grid_size^2)
            log_frequency: Log every N epochs
            grid_size: Size of the grid (e.g., 4x4 = 16 images)
        """
        super().__init__()
        self.num_samples: int = num_samples
        self.log_frequency: int = log_frequency
        self.grid_size: int = grid_size

    def on_validation_epoch_end(
        self, trainer: L.Trainer, pl_module: L.LightningModule
    ) -> None:
        """
        Log grid comparison of online vs reference models every N epochs.

        Args:
            trainer: Lightning trainer
            pl_module: Lightning module (should be DGPOModule)
        """
        # Only works with DGPOModule
        if not isinstance(pl_module, DGPOModule):
            return

        # Only log every N epochs
        if trainer.current_epoch % self.log_frequency != 0:
            return

        pl_module.eval()

        with torch.no_grad():
            # Generate samples from online model
            online_samples = pl_module.generate_samples(
                batch_size=self.num_samples,
                use_online=True,
                num_steps=pl_module.num_sampling_steps,
            )
            online_rewards = pl_module.compute_reward(online_samples)

            # Generate samples from reference model
            reference_samples = pl_module.generate_samples(
                batch_size=self.num_samples,
                use_online=False,
                num_steps=pl_module.num_sampling_steps,
            )
            reference_rewards = pl_module.compute_reward(reference_samples)

        # Denormalize images
        online_images_np = online_samples.cpu().squeeze(1).numpy()
        online_images_np = online_images_np * 0.3081 + 0.1307
        online_images_np = np.clip(online_images_np * 255, 0, 255).astype(np.uint8)

        reference_images_np = reference_samples.cpu().squeeze(1).numpy()
        reference_images_np = reference_images_np * 0.3081 + 0.1307
        reference_images_np = np.clip(reference_images_np * 255, 0, 255).astype(np.uint8)

        # Create grid for online model
        online_rows = []
        for i in range(self.grid_size):
            row_images = online_images_np[i * self.grid_size : (i + 1) * self.grid_size]
            row = np.concatenate(row_images, axis=1)  # Concatenate horizontally
            online_rows.append(row)
        online_grid = np.concatenate(online_rows, axis=0)  # Concatenate vertically

        # Create grid for reference model
        reference_rows = []
        for i in range(self.grid_size):
            row_images = reference_images_np[i * self.grid_size : (i + 1) * self.grid_size]
            row = np.concatenate(row_images, axis=1)  # Concatenate horizontally
            reference_rows.append(row)
        reference_grid = np.concatenate(reference_rows, axis=0)  # Concatenate vertically

        # Log to wandb
        if trainer.logger is not None and hasattr(trainer.logger, "experiment"):
            trainer.logger.experiment.log(  # type: ignore
                {
                    "online_grid": wandb.Image(
                        online_grid,
                        caption=f"Online (Epoch {trainer.current_epoch}) | Mean Reward: {online_rewards.mean():.4f}",
                    ),
                    "reference_grid": wandb.Image(
                        reference_grid,
                        caption=f"Reference (Epoch {trainer.current_epoch}) | Mean Reward: {reference_rewards.mean():.4f}",
                    ),
                    "epoch": trainer.current_epoch,
                }
            )

        pl_module.train()
