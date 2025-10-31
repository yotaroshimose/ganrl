"""Lightning module for DGPO (Denoising Guided Policy Optimization)."""

import copy

import lightning as L
import torch
import torch.nn.functional as F

from nomse.lm_diffuse import DiffusionModule
from nomse.lm_discriminator_digit5 import DiscriminatorDigit5Module


class DGPOModule(L.LightningModule):
    """
    DGPO Lightning module for RL-based diffusion training.

    Uses reinforcement learning to train diffusion model to generate digit 5
    using a discriminator as reward function.

    Key components:
    - Reference model: Frozen pre-trained diffusion model (baseline)
    - Online model: Trainable diffusion model (policy being optimized)
    - Reward model: Frozen discriminator (evaluates quality of digit 5)
    """

    def __init__(
        self,
        diffusion_checkpoint: str,
        discriminator_checkpoint: str,
        learning_rate: float = 1e-5,
        num_sampling_steps: int = 250,
        batch_size: int = 128,
        num_gen_steps: int = 10,
        t_min: int = 700,
        t_max: int = 1000,
        beta: float = 100.0,
        beta_schedule: bool = True,
        beta_min_ratio: float = 0.1,
    ) -> None:
        """
        Initialize DGPO module.

        Args:
            diffusion_checkpoint: Path to pre-trained diffusion model checkpoint
            discriminator_checkpoint: Path to trained discriminator checkpoint (for reward)
            learning_rate: Learning rate for online model optimization
            num_sampling_steps: Number of denoising steps for generation (validation)
            batch_size: Batch size for sample generation
            num_gen_steps: Number of steps for fast generation during training
            t_min: Minimum timestep for noise addition (default: 700)
            t_max: Maximum timestep for noise addition (default: 1000)
            beta: Initial temperature parameter for sigmoid scaling (default: 100.0)
            beta_schedule: Enable log-linear beta decay over training (default: True)
            beta_min_ratio: Minimum beta as ratio of initial beta (default: 0.1 = 10x smaller)
        """
        super().__init__()
        self.save_hyperparameters()

        print("=" * 60)
        print("Initializing DGPO Module")
        print("=" * 60)

        # Load diffusion model
        print("\n1. Loading diffusion model...")
        print(f"   Checkpoint: {diffusion_checkpoint}")
        loaded_model = DiffusionModule.load_from_checkpoint(diffusion_checkpoint)
        print("   ✓ Diffusion model loaded")

        # Create trainable online diffusion model (copy BEFORE freezing)
        print("\n2. Creating online diffusion model (TRAINABLE)...")
        self.online_model = copy.deepcopy(loaded_model)
        self.online_model.train()
        # Ensure all parameters require gradients
        for param in self.online_model.parameters():
            param.requires_grad = True
        print("   ✓ Online model created as trainable copy")

        # Create frozen reference diffusion model
        print("\n3. Creating reference diffusion model (FROZEN)...")
        self.reference_model = loaded_model
        self.reference_model.eval()
        self.reference_model.freeze()
        print("   ✓ Reference model frozen")

        # Load frozen discriminator as reward function
        print("\n4. Loading discriminator as reward function (FROZEN)...")
        print(f"   Checkpoint: {discriminator_checkpoint}")
        disc_module = DiscriminatorDigit5Module.load_from_checkpoint(
            discriminator_checkpoint
        )
        self.reward_model = disc_module.discriminator
        self.reward_model.eval()
        self.reward_model.freeze()
        print("   ✓ Reward model (discriminator) loaded and frozen")

        # Hyperparameters
        self.learning_rate = learning_rate
        self.num_sampling_steps = num_sampling_steps
        self.batch_size = batch_size
        self.num_gen_steps = num_gen_steps
        self.t_min = t_min
        self.t_max = t_max

        # Beta scheduling parameters
        self.beta_initial = beta
        self.beta = beta  # Current beta value
        self.beta_schedule = beta_schedule
        self.beta_min_ratio = beta_min_ratio
        self.beta_min = beta * beta_min_ratio
        self.total_epochs = None  # Will be set from trainer in setup()

        print("\n" + "=" * 60)
        print("DGPO Module Initialized Successfully")
        print("=" * 60)
        print("\nConfiguration:")
        print(f"  Learning rate: {learning_rate}")
        print(f"  Sampling steps (val): {num_sampling_steps}")
        print(f"  Generation steps (train): {num_gen_steps}")
        print(f"  Batch size: {batch_size}")
        print(f"  Timestep range: [{t_min}, {t_max})")
        print(f"  Beta (sigmoid scale): {beta}")
        if beta_schedule:
            print("  Beta schedule: ENABLED (log-linear decay per epoch)")
            print(f"    Initial beta: {beta}")
            print(f"    Final beta: {self.beta_min:.4f} ({beta_min_ratio}x)")
            print("    Total epochs will be determined from trainer")
        else:
            print("  Beta schedule: DISABLED (constant)")
        print("\nModel Status:")
        print("  Reference model: FROZEN ❄️")
        print("  Online model: TRAINABLE 🔥")
        print("  Reward model: FROZEN ❄️")
        print("=" * 60 + "\n")

    def setup(self, stage: str) -> None:
        """
        Called at the beginning of fit, validate, test, or predict.
        Get total epochs from the trainer.
        """
        if stage == "fit" and self.trainer is not None:
            self.total_epochs = self.trainer.max_epochs
            if self.beta_schedule and self.total_epochs:
                print(f"\nBeta schedule initialized: {self.total_epochs} epochs")
                print(f"  Beta will decay from {self.beta_initial} to {self.beta_min:.4f}")

    def get_beta(self, epoch: int) -> float:
        """
        Get current beta value based on log-linear schedule.

        The schedule decays beta from beta_initial to beta_min over total_epochs.
        Uses exponential (log-linear) interpolation: beta(t) = beta_initial * (beta_min_ratio)^(t/T)

        Args:
            epoch: Current training epoch

        Returns:
            Current beta value
        """
        if not self.beta_schedule or self.total_epochs is None:
            return self.beta_initial

        # Clamp epoch to [0, total_epochs]
        progress = min(epoch / self.total_epochs, 1.0)

        # Log-linear interpolation: beta(t) = beta_initial * (ratio)^progress
        # This gives exponential decay from beta_initial to beta_min
        current_beta = self.beta_initial * (self.beta_min_ratio**progress)

        return current_beta

    def compute_reward(self, samples: torch.Tensor) -> torch.Tensor:
        """
        Compute reward for generated samples using discriminator.

        The discriminator outputs binary logits [fake, real].
        Higher probability of "real" (digit 5) = higher reward.

        Args:
            samples: Generated images [B, 1, 28, 28]

        Returns:
            Rewards [B] - probability of being classified as "real" digit 5
        """
        with torch.no_grad():
            # Discriminator outputs [B, 2] logits: [fake_logit, real_logit]
            logits = self.reward_model(samples)

            # Convert to probabilities
            probs = F.softmax(logits, dim=1)

            # Reward = probability of "real" class (index 1)
            reward = probs[:, 1]

        return reward

    def generate_samples(
        self,
        batch_size: int | None = None,
        use_online: bool = True,
        num_steps: int | None = None,
    ) -> torch.Tensor:
        """
        Generate samples from online or reference model.

        Args:
            batch_size: Number of samples to generate (defaults to self.batch_size)
            use_online: If True, use online model; otherwise use reference model
            num_steps: Number of denoising steps (defaults to model's num_sampling_steps)

        Returns:
            Generated samples [B, 1, 28, 28]
        """
        if batch_size is None:
            batch_size = self.batch_size

        model = self.online_model if use_online else self.reference_model

        if num_steps is None:
            num_steps = model.num_sampling_steps

        # Generate samples using specified number of steps
        with torch.no_grad() if not use_online else torch.enable_grad():
            samples = model.ddpm.sample(
                shape=(batch_size, 1, 28, 28),
                device=self.device,
                num_steps=num_steps,
            )

        return samples

    def training_step(self, batch: torch.Tensor, batch_idx: int) -> torch.Tensor:
        """
        Training step for DGPO.

        Algorithm:
        1. Update beta based on current epoch (if scheduled)
        2. Generate samples with online model (fast, 10 steps)
        3. Compute rewards from discriminator
        4. Calculate advantage (normalize by mean/std)
        5. Split into positive/negative samples
        6. Sample ONE timestep t for entire batch
        7. Add SAME noise to all samples (forward diffusion)
        8. Predict noise with online and reference models
        9. Compute MSE loss with sign flip for negative samples
        10. Return mean loss

        Args:
            batch: Dummy batch from dataloader
            batch_idx: Batch index

        Returns:
            Loss tensor
        """
        # 1. Update beta based on current epoch
        self.beta = self.get_beta(self.current_epoch)

        # 2. Get batch size (group size)
        if isinstance(batch, torch.Tensor):
            batch_size = batch.size(0)
        else:
            batch_size = self.batch_size

        # 2. Generate samples with online model (10 steps for speed)
        # Note: Samples are generated without gradients (RL doesn't backprop through sampling)
        with torch.no_grad():
            samples = self.generate_samples(
                batch_size=batch_size,
                use_online=True,
                num_steps=self.num_gen_steps,
            )

        # 3. Compute rewards (no grad)
        rewards = self.compute_reward(samples)

        # 4. Calculate advantage (normalize by group mean/std)
        advantage = (rewards - rewards.mean()) / (rewards.std() + 1e-8)

        # 5. Split into positive and negative
        positive_mask = advantage > 0

        # 6. Sample ONE timestep t for entire batch
        t = torch.randint(self.t_min, self.t_max, (1,), device=self.device).item()
        t_batch = torch.full((batch_size,), t, device=self.device, dtype=torch.long)

        # 7. Add SAME noise to all samples (forward diffusion)
        noise = torch.randn_like(samples)
        noisy_samples = self.online_model.ddpm.add_noise(samples, noise, t_batch)

        # 8. Predict noise with both models
        # Online model (trainable)
        online_noise_pred = self.online_model.ddpm(noisy_samples, t_batch)

        # Reference model (frozen)
        with torch.no_grad():
            reference_noise_pred = self.reference_model.ddpm(noisy_samples, t_batch)

        # 9. Compute MSE per sample
        online_mse = F.mse_loss(online_noise_pred, noise, reduction="none")
        online_mse = online_mse.mean(dim=[1, 2, 3])  # [batch_size]

        reference_mse = F.mse_loss(reference_noise_pred, noise, reduction="none")
        reference_mse = reference_mse.mean(dim=[1, 2, 3])  # [batch_size]

        # 10. Compute weighted log-sigmoid loss
        # Compute MSE difference
        mse_diff = online_mse - reference_mse  # [batch_size]

        # Weight by absolute advantage
        advantage_weight = torch.abs(advantage)  # [batch_size]
        weighted_diff = advantage_weight * mse_diff  # [batch_size]

        # Scale by beta before sigmoid
        scaled_diff = self.beta * weighted_diff  # [batch_size]

        # Split by advantage sign
        # positive_mask already computed above (advantage > 0)
        negative_mask = advantage <= 0

        positive_scaled = scaled_diff[positive_mask]
        negative_scaled = scaled_diff[negative_mask]

        # Use logsigmoid for numerical stability (avoids log(0) issues)
        # Equivalent to: -log(sigmoid(x)) = logsigmoid(-x)
        loss = (
            -F.logsigmoid(-self.beta * (positive_scaled.sum() - negative_scaled.sum()))
            / batch_size
        )

        # Logging
        self.log("train_loss", loss, prog_bar=True)
        self.log("train_reward", rewards.mean(), prog_bar=True)
        self.log("train_beta", self.beta, prog_bar=True)
        self.log("train_reward_std", rewards.std(), prog_bar=False)
        self.log("train_positive_ratio", positive_mask.float().mean(), prog_bar=False)
        self.log("train_online_mse", online_mse.mean(), prog_bar=False)
        self.log("train_reference_mse", reference_mse.mean(), prog_bar=False)
        self.log("train_mse_diff_mean", mse_diff.mean(), prog_bar=False)
        self.log("train_timestep", float(t), prog_bar=False)

        return loss

    def validation_step(self, batch: torch.Tensor, batch_idx: int) -> None:
        """
        Validation step - generate samples and evaluate reward.

        Uses full sampling steps (num_sampling_steps) for high quality generation.

        Args:
            batch: Dummy batch (not used)
            batch_idx: Batch index
        """
        # Get batch size
        if isinstance(batch, torch.Tensor):
            batch_size = batch.size(0)
        else:
            batch_size = self.batch_size

        # Generate samples from online model (full steps for quality)
        samples = self.generate_samples(
            batch_size=batch_size,
            use_online=True,
            num_steps=self.num_sampling_steps,
        )

        # Compute reward
        rewards = self.compute_reward(samples)

        # Log metrics
        self.log("val_reward", rewards.mean(), prog_bar=True)
        self.log("val_reward_std", rewards.std(), prog_bar=False)
        self.log("val_reward_min", rewards.min(), prog_bar=False)
        self.log("val_reward_max", rewards.max(), prog_bar=False)

        # Also generate from reference model for comparison
        reference_samples = self.generate_samples(
            batch_size=batch_size,
            use_online=False,
            num_steps=self.num_sampling_steps,
        )
        reference_rewards = self.compute_reward(reference_samples)
        self.log("val_reward_reference", reference_rewards.mean(), prog_bar=False)

    def configure_optimizers(self) -> torch.optim.Optimizer:
        """
        Configure optimizer for online model.

        Only optimizes the online model parameters.
        Reference and reward models are frozen.

        Returns:
            Adam optimizer
        """
        optimizer = torch.optim.Adam(
            self.online_model.parameters(),
            lr=self.learning_rate,
        )
        return optimizer
