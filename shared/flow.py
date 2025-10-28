"""Flow matching models for generative modeling."""

import torch
import torch.nn as nn


class SimpleUNet(nn.Module):
    """Simple U-Net for flow matching velocity prediction.

    Takes as input: (noisy_image, time, label) and predicts velocity field.
    """

    def __init__(
        self,
        in_channels: int = 1,
        time_emb_dim: int = 32,
        label_emb_dim: int = 32,
        base_channels: int = 64,
    ) -> None:
        """
        Initialize Simple U-Net for flow matching.

        Args:
            in_channels: Number of input image channels (1 for grayscale)
            time_emb_dim: Dimension of time embedding
            label_emb_dim: Dimension of label embedding (not used if unconditional)
            base_channels: Base number of channels
        """
        super().__init__()
        self.in_channels = in_channels
        self.time_emb_dim = time_emb_dim
        self.label_emb_dim = label_emb_dim

        # Time embedding (sinusoidal)
        self.time_mlp = nn.Sequential(
            nn.Linear(1, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, time_emb_dim),
        )

        # Encoder
        self.enc1 = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, 3, padding=1),
            nn.GroupNorm(8, base_channels),
            nn.SiLU(),
        )

        self.enc2 = nn.Sequential(
            nn.Conv2d(base_channels, base_channels * 2, 3, stride=2, padding=1),
            nn.GroupNorm(8, base_channels * 2),
            nn.SiLU(),
        )

        self.enc3 = nn.Sequential(
            nn.Conv2d(base_channels * 2, base_channels * 4, 3, stride=2, padding=1),
            nn.GroupNorm(8, base_channels * 4),
            nn.SiLU(),
        )

        # Bottleneck with time conditioning
        self.bottleneck = nn.Sequential(
            nn.Conv2d(base_channels * 4 + time_emb_dim, base_channels * 4, 3, padding=1),
            nn.GroupNorm(8, base_channels * 4),
            nn.SiLU(),
            nn.Conv2d(base_channels * 4, base_channels * 4, 3, padding=1),
            nn.GroupNorm(8, base_channels * 4),
            nn.SiLU(),
        )

        # Decoder
        self.dec3 = nn.Sequential(
            nn.ConvTranspose2d(base_channels * 4, base_channels * 2, 2, stride=2),
            nn.GroupNorm(8, base_channels * 2),
            nn.SiLU(),
        )

        self.dec2 = nn.Sequential(
            nn.Conv2d(base_channels * 4, base_channels * 2, 3, padding=1),
            nn.GroupNorm(8, base_channels * 2),
            nn.SiLU(),
            nn.ConvTranspose2d(base_channels * 2, base_channels, 2, stride=2),
            nn.GroupNorm(8, base_channels),
            nn.SiLU(),
        )

        self.dec1 = nn.Sequential(
            nn.Conv2d(base_channels * 2, base_channels, 3, padding=1),
            nn.GroupNorm(8, base_channels),
            nn.SiLU(),
            nn.Conv2d(base_channels, in_channels, 3, padding=1),
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input noisy images [B, C, H, W]
            t: Time values [B] in range [0, 1]

        Returns:
            Predicted velocity field [B, C, H, W]
        """
        # Time embedding
        t_emb = self.time_mlp(t.view(-1, 1))  # [B, time_emb_dim]
        t_emb = t_emb.view(t_emb.size(0), t_emb.size(1), 1, 1)  # [B, time_emb_dim, 1, 1]

        # Encoder
        e1 = self.enc1(x)  # [B, base_channels, 28, 28]
        e2 = self.enc2(e1)  # [B, base_channels*2, 14, 14]
        e3 = self.enc3(e2)  # [B, base_channels*4, 7, 7]

        # Broadcast time embedding to match spatial dimensions
        t_emb_broadcast = t_emb.expand(-1, -1, e3.size(2), e3.size(3))

        # Bottleneck with time conditioning
        b = torch.cat([e3, t_emb_broadcast], dim=1)
        b = self.bottleneck(b)

        # Decoder with skip connections
        d3 = self.dec3(b)  # [B, base_channels*2, 14, 14]
        d3 = torch.cat([d3, e2], dim=1)  # Skip connection

        d2 = self.dec2(d3)  # [B, base_channels, 28, 28]
        d2 = torch.cat([d2, e1], dim=1)  # Skip connection

        out = self.dec1(d2)  # [B, in_channels, 28, 28]

        return out


class ConditionalFlowMatcher(nn.Module):
    """Conditional Flow Matching (CFM) wrapper for training."""

    def __init__(
        self,
        velocity_model: nn.Module,
        sigma_min: float = 0.001,
    ) -> None:
        """
        Initialize Conditional Flow Matching.

        Args:
            velocity_model: Neural network that predicts velocity v(x, t)
            sigma_min: Minimum noise level for numerical stability
        """
        super().__init__()
        self.velocity_model = velocity_model
        self.sigma_min = sigma_min

    def forward(
        self, x0: torch.Tensor, x1: torch.Tensor, t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute flow matching loss.

        Conditional flow matching uses:
        - x_t = t * x1 + (1 - t) * x0 + sigma * epsilon
        - v_t = x1 - x0 (target velocity)

        Args:
            x0: Source samples (noise) [B, C, H, W]
            x1: Target samples (data) [B, C, H, W]
            t: Time values [B] in range [0, 1]

        Returns:
            Tuple of (predicted_velocity, target_velocity)
        """
        # Interpolate between x0 and x1
        t_broadcast = t.view(-1, 1, 1, 1)
        x_t = t_broadcast * x1 + (1 - t_broadcast) * x0

        # Add small noise for stability
        if self.sigma_min > 0:
            noise = torch.randn_like(x_t) * self.sigma_min
            x_t = x_t + noise

        # Predict velocity
        v_pred = self.velocity_model(x_t, t)

        # Target velocity (straight path)
        v_target = x1 - x0

        return v_pred, v_target

    @torch.no_grad()
    def sample(
        self,
        shape: tuple[int, ...],
        device: torch.device,
        num_steps: int = 50,
    ) -> torch.Tensor:
        """
        Sample from the flow model using Euler integration.

        Args:
            shape: Shape of samples to generate [B, C, H, W]
            device: Device to generate samples on
            num_steps: Number of integration steps

        Returns:
            Generated samples [B, C, H, W]
        """
        # Start from noise
        x = torch.randn(shape, device=device)

        # Time steps
        dt = 1.0 / num_steps

        # Euler integration
        for i in range(num_steps):
            t = torch.ones(shape[0], device=device) * (i / num_steps)
            v = self.velocity_model(x, t)
            x = x + v * dt

        return x
