"""Lightning module for Diffusion Model with separate discriminator training."""

import lightning as L
import torch
import torch.nn as nn

from shared.diffusion import DiffusionModel


class DiffusionModule(L.LightningModule):
    """
    Lightning module for DDPM training.

    Key features:
    - Trained using pure diffusion denoising loss (stable, no adversarial loss)
    - Uses diffusers library for robust DDPM implementation
    - Simple and fast training with MSE loss
    """

    def __init__(
        self,
        in_channels: int = 1,
        image_size: int = 28,
        base_channels: int = 64,
        learning_rate: float = 1e-4,
        num_timesteps: int = 1000,
        beta_start: float = 0.0001,
        beta_end: float = 0.02,
        num_sampling_steps: int = 1000,
    ) -> None:
        """
        Initialize Diffusion module.

        Args:
            in_channels: Number of input channels (1 for grayscale)
            image_size: Size of input images (28 for MNIST)
            base_channels: Base number of channels
            learning_rate: Learning rate for diffusion model
            num_timesteps: Number of diffusion timesteps for training
            beta_start: Starting value of noise schedule
            beta_end: Ending value of noise schedule
            num_sampling_steps: Number of steps for sampling (can be < num_timesteps)
        """
        super().__init__()
        self.save_hyperparameters()

        # Diffusion model using diffusers library
        self.ddpm = DiffusionModel(
            in_channels=in_channels,
            image_size=image_size,
            base_channels=base_channels,
            num_timesteps=num_timesteps,
            beta_start=beta_start,
            beta_end=beta_end,
        )

        # Hyperparameters
        self.learning_rate = learning_rate
        self.num_sampling_steps = num_sampling_steps

        # Loss function
        self.diffusion_criterion = nn.MSELoss()

    def forward(
        self, shape: tuple[int, ...], device: torch.device | None = None
    ) -> torch.Tensor:
        """
        Generate samples using diffusion.

        Args:
            shape: Shape of samples to generate [B, C, H, W]
            device: Device to generate on (defaults to self.device)

        Returns:
            Generated samples
        """
        if device is None:
            device = self.device
        return self.ddpm.sample(
            shape=shape, device=device, num_steps=self.num_sampling_steps
        )

    def training_step(
        self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int
    ) -> torch.Tensor:
        """
        Training step.

        IMPORTANT:
        - Diffusion model is trained using denoising loss ONLY
        - Pure DDPM objective - very stable and fast

        Args:
            batch: Tuple of (images, labels)
            batch_idx: Batch index

        Returns:
            Diffusion loss
        """
        real_images, labels = batch
        batch_size = real_images.size(0)

        # Sample random timesteps
        t = torch.randint(0, self.ddpm.num_timesteps, (batch_size,), device=self.device)

        # Add noise to images
        noise = torch.randn_like(real_images)
        noisy_images = self.ddpm.add_noise(real_images, noise, t)

        # Predict noise
        noise_pred = self.ddpm(noisy_images, t)

        # Compute denoising loss
        diffusion_loss = self.diffusion_criterion(noise_pred, noise)

        # Log metrics
        self.log("train_loss", diffusion_loss, prog_bar=True)

        return diffusion_loss

    def validation_step(
        self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int
    ) -> torch.Tensor:
        """
        Validation step.

        Args:
            batch: Tuple of (images, labels)
            batch_idx: Batch index

        Returns:
            Diffusion loss
        """
        real_images, labels = batch
        batch_size = real_images.size(0)

        # Compute diffusion loss
        t = torch.randint(0, self.ddpm.num_timesteps, (batch_size,), device=self.device)
        noise = torch.randn_like(real_images)
        noisy_images = self.ddpm.add_noise(real_images, noise, t)
        noise_pred = self.ddpm(noisy_images, t)
        diffusion_loss = self.diffusion_criterion(noise_pred, noise)

        # Log metrics
        self.log("val_loss", diffusion_loss, prog_bar=True)

        return diffusion_loss

    def configure_optimizers(self) -> torch.optim.Optimizer:
        """
        Configure optimizer for diffusion model.

        Returns:
            Adam optimizer
        """
        optimizer = torch.optim.Adam(
            self.ddpm.model.parameters(),
            lr=self.learning_rate,
        )
        return optimizer
