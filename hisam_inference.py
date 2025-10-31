"""
Type-safe inference script for Hi-SAM on HierText dataset.

This script loads samples from hiertext and runs Hi-SAM inference with proper type annotations.
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple, TypedDict, Union

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
from PIL import Image

# Note: We use PIL for all image operations to avoid OpenCV system dependencies

# Add Hi-SAM to path
sys.path.insert(0, str(Path(__file__).parent / "Hi-SAM"))

from hi_sam.modeling.build import model_registry

# Type definitions
NDArrayFloat32 = npt.NDArray[np.float32]
NDArrayUInt8 = npt.NDArray[np.uint8]
ModelType = Literal["vit_h", "vit_l", "vit_b", "vit_s", "vit_t"]
DeviceType = Union[str, torch.device]


class BatchedInput(TypedDict, total=False):
    """Type definition for batched input to Hi-SAM model."""

    image: torch.Tensor  # (3, H, W)
    original_size: Tuple[int, int]  # (H, W)
    point_coords: Optional[torch.Tensor]  # (N, 1, 2)
    point_labels: Optional[torch.Tensor]  # (N, 1)


class InferenceOutput(TypedDict):
    """Type definition for inference output."""

    up_masks: torch.Tensor
    hr_masks: torch.Tensor
    up_masks_logits: torch.Tensor
    hr_masks_logits: torch.Tensor
    iou_predictions: torch.Tensor
    hr_iou_predictions: torch.Tensor


@dataclass
class InferenceConfig:
    """Configuration for Hi-SAM inference."""

    model_type: ModelType = "vit_l"
    checkpoint: str = ""
    device: str = "cuda"
    hier_det: bool = False
    attn_layers: int = 1
    prompt_len: int = 12
    input_size: Tuple[int, int] = (1024, 1024)

    def __post_init__(self) -> None:
        """Validate configuration."""
        if not self.checkpoint:
            raise ValueError("checkpoint path is required")
        if not os.path.exists(self.checkpoint):
            raise FileNotFoundError(f"Checkpoint not found: {self.checkpoint}")


class HiSAMInference:
    """Type-safe Hi-SAM inference wrapper."""

    def __init__(self, config: InferenceConfig) -> None:
        """
        Initialize Hi-SAM inference.

        Args:
            config: Inference configuration
        """
        self.config = config
        self.device: torch.device = torch.device(config.device)
        self.model = self._load_model()
        self.model.eval()

    def _load_model(self) -> torch.nn.Module:
        """
        Load Hi-SAM model from checkpoint.

        Returns:
            Loaded model in eval mode
        """
        # Create args namespace for model building
        args = argparse.Namespace(
            checkpoint=self.config.checkpoint,
            model_type=self.config.model_type,
            hier_det=self.config.hier_det,
            attn_layers=self.config.attn_layers,
            prompt_len=self.config.prompt_len,
        )

        print(f"Loading {self.config.model_type} model from {self.config.checkpoint}")
        model = model_registry[self.config.model_type](args=args)

        if torch.cuda.is_available() and self.config.device == "cuda":
            model = model.cuda()

        return model

    def preprocess_image(
        self, image: Union[NDArrayUInt8, NDArrayFloat32, Image.Image, str, Path]
    ) -> Tuple[torch.Tensor, Tuple[int, int]]:
        """
        Preprocess image for inference.

        Args:
            image: Input image (numpy array, PIL Image, or file path)

        Returns:
            Tuple of (preprocessed tensor, original size)
        """
        # Load image if path provided
        if isinstance(image, (str, Path)):
            image = np.array(Image.open(image).convert("RGB"))
        elif isinstance(image, Image.Image):
            image = np.array(image.convert("RGB"))

        # Ensure correct dtype
        if image.dtype == np.uint8:
            image_float: NDArrayFloat32 = image.astype(np.float32)
        else:
            image_float = image.astype(np.float32)

        # Get original size
        original_size: Tuple[int, int] = (image_float.shape[0], image_float.shape[1])

        # IMPORTANT: Hi-SAM expects pixel values in [0, 255] range
        # The model will apply its own normalization internally
        # Do NOT normalize to [0, 1] here!

        # Convert HWC to CHW
        image_tensor = torch.from_numpy(image_float).permute(2, 0, 1)

        # Resize to target size
        target_size = self._get_preprocess_shape(
            original_size[0], original_size[1], max(self.config.input_size)
        )

        image_tensor = F.interpolate(
            image_tensor.unsqueeze(0),
            size=target_size,
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)

        return image_tensor, original_size

    @staticmethod
    def _get_preprocess_shape(
        oldh: int, oldw: int, long_side_length: int
    ) -> Tuple[int, int]:
        """
        Calculate target size maintaining aspect ratio.

        Args:
            oldh: Original height
            oldw: Original width
            long_side_length: Target long side length

        Returns:
            Target size (height, width)
        """
        scale = long_side_length * 1.0 / max(oldh, oldw)
        newh = int(oldh * scale + 0.5)
        neww = int(oldw * scale + 0.5)
        return (newh, neww)

    def prepare_batched_input(
        self, image_tensor: torch.Tensor, original_size: Tuple[int, int]
    ) -> List[BatchedInput]:
        """
        Prepare batched input for model.

        Args:
            image_tensor: Preprocessed image tensor
            original_size: Original image size

        Returns:
            List of batched inputs
        """
        batched_input: BatchedInput = {
            "image": image_tensor.to(self.device).contiguous(),
            "original_size": original_size,
        }

        return [batched_input]

    @torch.no_grad()
    def infer(
        self, image: Union[NDArrayUInt8, NDArrayFloat32, Image.Image, str, Path]
    ) -> InferenceOutput:
        """
        Run inference on a single image.

        Args:
            image: Input image

        Returns:
            Dictionary containing inference outputs
        """
        # Preprocess
        image_tensor, original_size = self.preprocess_image(image)

        # Prepare batched input
        batched_input = self.prepare_batched_input(image_tensor, original_size)

        # Run inference
        outputs = self.model(batched_input, multimask_output=False)

        # Parse outputs
        (
            up_masks_logits,
            up_masks,
            iou_output,
            hr_masks_logits,
            hr_masks,
            hr_iou_output,
        ) = outputs[:6]

        result: InferenceOutput = {
            "up_masks": up_masks,
            "hr_masks": hr_masks,
            "up_masks_logits": up_masks_logits,
            "hr_masks_logits": hr_masks_logits,
            "iou_predictions": iou_output,
            "hr_iou_predictions": hr_iou_output,
        }

        return result

    def visualize_result(
        self,
        image: Union[NDArrayUInt8, str, Path],
        output: InferenceOutput,
        output_path: Optional[Union[str, Path]] = None,
        use_hr: bool = True,
        threshold: float = 0.5,
    ) -> NDArrayUInt8:
        """
        Visualize inference result.

        Args:
            image: Original image
            output: Inference output
            output_path: Optional path to save visualization
            use_hr: Whether to use high-resolution masks
            threshold: Threshold for binarizing mask (0.0 for sigmoid output)

        Returns:
            Visualization as numpy array
        """
        # Load image if path
        if isinstance(image, (str, Path)):
            image_array = np.array(Image.open(image).convert("RGB"))
        else:
            image_array = image.copy()

        # Get mask logits and apply sigmoid
        # Note: The model outputs logits, not probabilities
        if use_hr:
            mask_logits = output["hr_masks_logits"]
        else:
            mask_logits = output["up_masks_logits"]

        # Debug: Print logit statistics
        logits_np = mask_logits[0, 0].cpu().numpy()
        print(f"  Logits range: [{logits_np.min():.3f}, {logits_np.max():.3f}], mean: {logits_np.mean():.3f}")

        # Apply sigmoid to convert logits to probabilities
        mask = torch.sigmoid(mask_logits[0, 0]).cpu().numpy()  # (H, W)

        # Ensure mask is 2D and has valid shape
        if mask.ndim != 2:
            raise ValueError(f"Expected 2D mask, got shape {mask.shape}")

        # Print debug info
        print(f"  Probabilities range: [{mask.min():.3f}, {mask.max():.3f}], mean: {mask.mean():.3f}")

        # Resize mask to original image size using PIL
        # Mask is typically sigmoid output in [0, 1] range
        mask_pil = Image.fromarray((mask * 255).clip(0, 255).astype(np.uint8))
        mask_pil_resized = mask_pil.resize(
            (image_array.shape[1], image_array.shape[0]), Image.Resampling.BILINEAR
        )
        mask_resized = np.array(mask_pil_resized).astype(np.float32) / 255.0

        # Create overlay with binary mask
        mask_binary = (mask_resized > threshold).astype(np.uint8)
        num_pixels = np.sum(mask_binary)
        total_pixels = mask_binary.size
        print(f"  Detected text pixels: {num_pixels}/{total_pixels} ({100*num_pixels/total_pixels:.2f}%)")

        # Create visualization
        overlay = image_array.copy().astype(np.float32)

        if num_pixels > 0:
            # Red overlay on detected text
            overlay[mask_binary == 1] = (
                overlay[mask_binary == 1] * 0.5 + np.array([255, 0, 0]) * 0.5
            )

        # Save if requested
        if output_path is not None:
            # Save overlay
            Image.fromarray(overlay.astype(np.uint8)).save(output_path)

            # Also save raw mask for inspection
            mask_output_path = Path(output_path).parent / f"{Path(output_path).stem}_mask.png"
            Image.fromarray((mask_resized * 255).astype(np.uint8)).save(mask_output_path)

            print(f"  Saved overlay to {output_path}")
            print(f"  Saved mask to {mask_output_path}")

        return overlay.astype(np.uint8)


class HierTextDataLoader:
    """Type-safe data loader for HierText dataset."""

    def __init__(self, hiertext_root: Union[str, Path]) -> None:
        """
        Initialize HierText data loader.

        Args:
            hiertext_root: Root directory of HierText dataset
        """
        self.root = Path(hiertext_root)
        if not self.root.exists():
            raise FileNotFoundError(f"HierText root not found: {self.root}")

    def get_image_paths(
        self,
        split: Literal["train", "validation", "test"] = "validation",
        limit: Optional[int] = None,
    ) -> List[Path]:
        """
        Get image paths for a dataset split.

        Args:
            split: Dataset split
            limit: Optional limit on number of images

        Returns:
            List of image paths
        """
        # Check if data needs to be extracted
        split_dir = self.root / split
        if not split_dir.exists():
            print(
                f"Warning: {split} directory not found. You may need to extract {split}.tgz"
            )
            return []

        # Get all jpg images
        image_paths = sorted(split_dir.glob("*.jpg"))

        if limit is not None:
            image_paths = image_paths[:limit]

        return image_paths


def main() -> None:
    """Main entry point for inference script."""

    # ========== CONFIGURATION - EDIT THESE VALUES ==========
    checkpoint_path = "Hi-SAM/pretrained_checkpoint/sam_tss_b_hiertext.pth"
    model_type: ModelType = "vit_b"
    hiertext_root = "./data/hiertext"
    split: Literal["train", "validation", "test"] = "validation"
    num_samples = 5
    output_dir_path = "./inference_results"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    hier_det = False
    # ========================================================

    # Create output directory
    output_dir = Path(output_dir_path)
    output_dir.mkdir(exist_ok=True, parents=True)

    # Initialize config
    config = InferenceConfig(
        model_type=model_type,
        checkpoint=checkpoint_path,
        device=device,
        hier_det=hier_det,
    )

    # Initialize inference
    print("Initializing Hi-SAM inference...")
    inference = HiSAMInference(config)

    # Load HierText data
    print(f"Loading HierText data from {hiertext_root}...")
    dataloader = HierTextDataLoader(hiertext_root)
    image_paths = dataloader.get_image_paths(split, limit=num_samples)

    if not image_paths:
        print(f"No images found in {split} split.")
        print("You may need to extract the dataset:")
        print(f"  cd {hiertext_root}")
        print(f"  tar -xzf {split}.tgz")
        return

    print(f"Found {len(image_paths)} images in {split} split")

    # Run inference
    print("\nRunning inference...")
    for i, image_path in enumerate(image_paths, 1):
        print(f"[{i}/{len(image_paths)}] Processing {image_path.name}...")

        try:
            # Run inference
            output = inference.infer(image_path)

            # Visualize
            output_path = output_dir / f"{image_path.stem}_result.png"
            inference.visualize_result(image_path, output, output_path, use_hr=True)

            print(f"  ✓ Saved to {output_path}")

        except Exception as e:
            print(f"  ✗ Error: {e}")
            continue

    print(f"\n✓ Inference complete! Results saved to {output_dir}")


if __name__ == "__main__":
    main()
