"""Custom callbacks for GAN and Flow Matching training visualization."""

import lightning as L
import numpy as np
import torch
from lightning.pytorch.callbacks import Callback

import wandb
from nomse.lm import GANModule
from nomse.lm_dgpo import DGPOModule
from nomse.lm_diffuse import DiffusionModule
from nomse.lm_discriminator_digit5 import DiscriminatorDigit5Module
from nomse.lm_flow import FlowMatchingModule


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
                    self.num_samples,
                    pl_module.latent_dim,
                    1,
                    1,
                    device=pl_module.device,
                )
            with torch.no_grad():
                fake_images: torch.Tensor = pl_module.generator(self.noise)
        elif isinstance(pl_module, (FlowMatchingModule, DiffusionModule)):
            # Flow Matching or Diffusion module
            with torch.no_grad():
                fake_images: torch.Tensor = pl_module(
                    shape=(self.num_samples, 1, 28, 28), device=pl_module.device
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
                    self.num_samples,
                    pl_module.latent_dim,
                    1,
                    1,
                    device=pl_module.device,
                )
            with torch.no_grad():
                fake_images: torch.Tensor = pl_module.generator(self.noise)
        elif isinstance(pl_module, (FlowMatchingModule, DiffusionModule)):
            # Flow Matching or Diffusion module
            with torch.no_grad():
                fake_images: torch.Tensor = pl_module(
                    shape=(self.num_samples, 1, 28, 28), device=pl_module.device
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
            fake_images_np = (
                ((fake_images_np + 1) * 127.5).clip(0, 255).astype(np.uint8)
            )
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

    def on_validation_end(
        self, trainer: L.Trainer, pl_module: L.LightningModule
    ) -> None:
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
                print("🎯 ACCURACY THRESHOLD REACHED!")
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
        reference_images_np = np.clip(reference_images_np * 255, 0, 255).astype(
            np.uint8
        )

        online_rewards_np = online_rewards.cpu().numpy()
        reference_rewards_np = reference_rewards.cpu().numpy()

        # Create wandb images with captions
        online_images_to_log = []
        reference_images_to_log = []

        for i in range(self.num_samples):
            online_images_to_log.append(
                wandb.Image(
                    online_images_np[i],
                    caption=f"Online #{i + 1} | R={online_rewards_np[i]:.3f}",
                )
            )
            reference_images_to_log.append(
                wandb.Image(
                    reference_images_np[i],
                    caption=f"Reference #{i + 1} | R={reference_rewards_np[i]:.3f}",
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
        reference_images_np = np.clip(reference_images_np * 255, 0, 255).astype(
            np.uint8
        )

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
            row_images = reference_images_np[
                i * self.grid_size : (i + 1) * self.grid_size
            ]
            row = np.concatenate(row_images, axis=1)  # Concatenate horizontally
            reference_rows.append(row)
        reference_grid = np.concatenate(
            reference_rows, axis=0
        )  # Concatenate vertically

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


class DiscriminatorDigitTestCallback(Callback):
    """Callback to test discriminator on all MNIST digits (0-9) to detect confusion."""

    def __init__(self, num_samples_per_digit: int = 100) -> None:
        """
        Initialize discriminator digit test callback.

        Args:
            num_samples_per_digit: Number of samples to test per digit
        """
        super().__init__()
        self.num_samples_per_digit = num_samples_per_digit
        self.test_data_loaded = False
        self.digit_samples = {}

    def on_validation_epoch_end(
        self, trainer: L.Trainer, pl_module: L.LightningModule
    ) -> None:
        """
        Test discriminator on all digits and log per-digit statistics.

        Args:
            trainer: Lightning trainer
            pl_module: Lightning module (should be GANDigit5Module)
        """
        # Only works with GANDigit5Module
        from nomse.lm_gan_digit5 import GANDigit5Module

        if not isinstance(pl_module, GANDigit5Module):
            return

        # Load test data once
        if not self.test_data_loaded:
            self._load_digit_samples()
            self.test_data_loaded = True

        pl_module.eval()

        # Test discriminator on each digit
        digit_results = {}

        with torch.no_grad():
            for digit in range(10):
                if digit not in self.digit_samples:
                    continue

                # Get samples for this digit
                samples = self.digit_samples[digit].to(pl_module.device)

                # Get discriminator predictions
                logits = pl_module.discriminator(samples)
                probs = torch.softmax(logits, dim=1)

                # Probability of "real" (class 1)
                prob_real = probs[:, 1].mean().item()
                prob_fake = probs[:, 0].mean().item()

                # Predicted class
                preds = torch.argmax(logits, dim=1)
                classified_as_real = (preds == 1).float().mean().item()

                digit_results[digit] = {
                    "prob_real": prob_real,
                    "prob_fake": prob_fake,
                    "classified_as_real": classified_as_real,
                }

        # Find which non-5 digit has highest "real" probability
        non5_digits = [d for d in range(10) if d != 5 and d in digit_results]
        if non5_digits:
            max_confused_digit = max(
                non5_digits, key=lambda d: digit_results[d]["prob_real"]
            )
            max_confusion_prob = digit_results[max_confused_digit]["prob_real"]
        else:
            max_confused_digit = -1
            max_confusion_prob = 0.0

        # Log to wandb
        if trainer.logger is not None and hasattr(trainer.logger, "experiment"):
            log_dict = {
                "epoch": trainer.current_epoch,
                "discriminator_test/most_confused_digit": max_confused_digit,
                "discriminator_test/max_confusion_prob_real": max_confusion_prob,
            }

            # Log per-digit metrics
            for digit, results in digit_results.items():
                log_dict[f"discriminator_test/digit_{digit}_prob_real"] = results[
                    "prob_real"
                ]
                log_dict[f"discriminator_test/digit_{digit}_prob_fake"] = results[
                    "prob_fake"
                ]
                log_dict[f"discriminator_test/digit_{digit}_classified_as_real"] = (
                    results["classified_as_real"]
                )

            trainer.logger.experiment.log(log_dict)  # type: ignore

        # Print summary
        if trainer.current_epoch % 10 == 0 or trainer.current_epoch == 0:
            print("\n" + "=" * 60)
            print("DISCRIMINATOR DIGIT TEST RESULTS")
            print("=" * 60)
            for digit in sorted(digit_results.keys()):
                results = digit_results[digit]
                marker = " ⭐ TARGET" if digit == 5 else ""
                if digit != 5 and results["prob_real"] > 0.5:
                    marker = " ⚠️ CONFUSED!"
                print(
                    f"Digit {digit}: P(real)={results['prob_real']:.4f}, "
                    f"P(fake)={results['prob_fake']:.4f}, "
                    f"Classified as real: {results['classified_as_real'] * 100:.1f}%{marker}"
                )
            print("=" * 60)
            if max_confused_digit != -1 and max_confused_digit != 5:
                print(
                    f"⚠️  Most confused non-5 digit: {max_confused_digit} "
                    f"(P(real)={max_confusion_prob:.4f})"
                )
                print("=" * 60)
            print()

        pl_module.train()

    def _load_digit_samples(self) -> None:
        """Load sample images for each digit (0-9)."""
        from torchvision import datasets, transforms

        print("\n📊 Loading test samples for all digits (0-9)...")

        transform = transforms.Compose(
            [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
        )

        mnist_test = datasets.MNIST(
            root="./data", train=False, download=True, transform=transform
        )

        # Collect samples per digit
        digit_samples_list = {i: [] for i in range(10)}

        for img, label in mnist_test:
            label_int = label.item() if isinstance(label, torch.Tensor) else label
            if len(digit_samples_list[label_int]) < self.num_samples_per_digit:  # type: ignore
                digit_samples_list[label_int].append(img)  # type: ignore

            # Check if we have enough samples for all digits
            if all(
                len(samples) >= self.num_samples_per_digit
                for samples in digit_samples_list.values()
            ):
                break

        # Convert to tensors
        for digit, samples in digit_samples_list.items():
            if samples:
                self.digit_samples[digit] = torch.stack(samples)
                print(f"  ✓ Digit {digit}: {len(samples)} samples loaded")

        print("📊 Test samples loaded successfully!\n")


class DiscriminatorVisualizationCallback(Callback):
    """Callback to visualize discriminator predictions on real and fake samples."""

    def __init__(self, num_samples: int = 16) -> None:
        """
        Initialize discriminator visualization callback.

        Args:
            num_samples: Number of samples to visualize (should be even for balanced display)
        """
        super().__init__()
        self.num_samples = num_samples

    def on_validation_epoch_end(
        self, trainer: L.Trainer, pl_module: L.LightningModule
    ) -> None:
        """
        Visualize discriminator predictions on real and fake samples.

        Args:
            trainer: Lightning trainer
            pl_module: Lightning module (should be DiscriminatorDigit5Module)
        """
        # Only works with DiscriminatorDigit5Module
        if not isinstance(pl_module, DiscriminatorDigit5Module):
            return

        pl_module.eval()

        # Get validation dataloader
        val_dataloader = trainer.val_dataloaders
        if val_dataloader is None:
            return

        # Get a batch from validation loader
        batch = next(iter(val_dataloader))
        images, labels = batch
        images = images.to(pl_module.device)
        labels = labels.to(pl_module.device)

        # Take first num_samples
        images = images[: self.num_samples]
        labels = labels[: self.num_samples]

        # Get discriminator predictions
        with torch.no_grad():
            logits = pl_module.discriminator(images)
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(logits, dim=1)

        # Create visualization
        images_to_log = []

        for i in range(len(images)):
            # Get image
            img = images[i].cpu().squeeze().numpy()

            # Denormalize: img = img * std + mean
            img_denorm = img * 0.3081 + 0.1307
            img_uint8 = np.clip(img_denorm * 255, 0, 255).astype(np.uint8)

            # Get prediction info
            true_label = labels[i].item()
            pred_label = preds[i].item()
            prob_fake = probs[i, 0].item()
            prob_real = probs[i, 1].item()

            # Create caption
            true_label_str = "Real 5" if true_label == 1 else "Fake non-5"
            pred_label_str = "Real 5" if pred_label == 1 else "Fake non-5"
            correct = "✓" if true_label == pred_label else "✗"

            caption = (
                f"{correct} True: {true_label_str}\n"
                f"Pred: {pred_label_str}\n"
                f"P(fake)={prob_fake:.3f} | P(real)={prob_real:.3f}"
            )

            # Create wandb Image
            images_to_log.append(wandb.Image(img_uint8, caption=caption))

        # Log to wandb
        if trainer.logger is not None and hasattr(trainer.logger, "experiment"):
            trainer.logger.experiment.log(  # type: ignore
                {
                    "discriminator_predictions": images_to_log,
                    "epoch": trainer.current_epoch,
                }
            )

        pl_module.train()
