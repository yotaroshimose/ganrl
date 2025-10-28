"""Diffusion models for generative modeling using diffusers library."""

import torch
import torch.nn as nn
from diffusers import DDPMScheduler, UNet2DModel  # type: ignore


class DiffusionModel(nn.Module):
    """Wrapper for diffusers DDPM model."""

    def __init__(
        self,
        in_channels: int = 1,
        image_size: int = 28,
        base_channels: int = 64,
        num_timesteps: int = 1000,
        beta_start: float = 0.0001,
        beta_end: float = 0.02,
    ) -> None:
        """
        Initialize Diffusion Model using diffusers library.

        Args:
            in_channels: Number of input channels (1 for grayscale)
            image_size: Size of input images (28 for MNIST)
            base_channels: Base number of channels for UNet
            num_timesteps: Number of diffusion timesteps
            beta_start: Starting value of noise schedule
            beta_end: Ending value of noise schedule
        """
        super().__init__()

        # UNet model for noise prediction
        self.model = UNet2DModel(
            sample_size=image_size,
            in_channels=in_channels,
            out_channels=in_channels,
            layers_per_block=2,
            block_out_channels=(base_channels, base_channels * 2, base_channels * 4),
            down_block_types=(
                "DownBlock2D",
                "DownBlock2D",
                "AttnDownBlock2D",
            ),
            up_block_types=(
                "AttnUpBlock2D",
                "UpBlock2D",
                "UpBlock2D",
            ),
        )

        # Noise scheduler
        self.scheduler = DDPMScheduler(
            num_train_timesteps=num_timesteps,
            beta_start=beta_start,
            beta_end=beta_end,
            beta_schedule="linear",
            clip_sample=False,
        )

        self.num_timesteps = num_timesteps

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Predict noise in noisy image.

        Args:
            x: Noisy images [B, C, H, W]
            t: Timesteps [B] (integer timesteps)

        Returns:
            Predicted noise [B, C, H, W]
        """
        return self.model(x, t).sample

    def add_noise(
        self, x0: torch.Tensor, noise: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        """
        Add noise to clean images according to diffusion forward process.

        Args:
            x0: Clean images [B, C, H, W]
            noise: Noise to add [B, C, H, W]
            t: Timesteps [B] (integer timesteps)

        Returns:
            Noisy images [B, C, H, W]
        """
        return self.scheduler.add_noise(x0, noise, t)  # type: ignore

    @torch.no_grad()
    def sample(
        self,
        shape: tuple[int, ...],
        device: torch.device,
        num_steps: int | None = None,
    ) -> torch.Tensor:
        """
        Generate samples using DDPM reverse process.

        Args:
            shape: Shape of samples [B, C, H, W]
            device: Device to generate on
            num_steps: Number of denoising steps (defaults to num_timesteps)

        Returns:
            Generated samples [B, C, H, W]
        """
        if num_steps is None:
            num_steps = self.num_timesteps

        # Start from pure noise
        x = torch.randn(shape, device=device)

        # Set timesteps for sampling
        self.scheduler.set_timesteps(num_steps)

        # Iterative denoising
        for t in self.scheduler.timesteps:
            t_int = int(t.item())
            # Prepare timestep tensor
            t_batch = torch.full((shape[0],), t_int, device=device, dtype=torch.long)

            # Predict noise
            noise_pred = self.model(x, t_batch).sample

            # Compute previous sample
            x = self.scheduler.step(noise_pred, t_int, x).prev_sample  # type: ignore

        return x
