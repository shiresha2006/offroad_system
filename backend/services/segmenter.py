"""
backend/services/segmenter.py
------------------------------
Core inference service for offroad terrain segmentation.

Wraps a DeepLabV3+ model (segmentation-models-pytorch) trained on 5 terrain
classes.  The class is designed to be instantiated once at application startup
and reused for every request (thread-safe for read-only inference).

Terrain classes
---------------
    0 – Background
    1 – Grass
    2 – Path
    3 – Rock
    4 – Sky
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

logger = logging.getLogger(__name__)

# ── Class metadata ─────────────────────────────────────────────────────────────
CLASS_METADATA: dict[int, dict[str, Any]] = {
    0: {"name": "Background", "color": (0,   0,   0),   "hex": "#000000"},
    1: {"name": "Grass",      "color": (34,  139, 34),  "hex": "#228b22"},
    2: {"name": "Path",       "color": (210, 180, 140), "hex": "#d2b48c"},
    3: {"name": "Rock",       "color": (128, 128, 128), "hex": "#808080"},
    4: {"name": "Sky",        "color": (135, 206, 235), "hex": "#87ceeb"},
}

# ImageNet normalisation — matches the training pipeline
_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD  = [0.229, 0.224, 0.225]


class ModelLoadError(RuntimeError):
    """Raised when the model weights cannot be loaded."""


class SegmentationError(RuntimeError):
    """Raised when inference fails."""


class TerrainSegmenter:
    """
    Inference wrapper for the offroad terrain segmentation model.

    Parameters
    ----------
    model_path:
        Path to the ``.pth`` checkpoint file.
    device:
        ``"auto"`` selects CUDA if available, otherwise CPU.
        Pass ``"cuda"`` or ``"cpu"`` to force a specific device.
    input_size:
        ``(height, width)`` to which every input image is resized before
        being fed to the model.  Predictions are resized back to the
        original image dimensions before being returned.
    """

    def __init__(
        self,
        model_path: Path | str,
        device: str = "auto",
        input_size: tuple[int, int] = (512, 512),
    ) -> None:
        self.input_size = input_size
        self.device = self._resolve_device(device)
        self.num_classes = len(CLASS_METADATA)
        self.class_metadata = CLASS_METADATA

        logger.info("Loading model from %s on device=%s", model_path, self.device)
        self.model = self._load_model(Path(model_path))

        self._transform = transforms.Compose([
            transforms.Resize(input_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
        ])

        logger.info("TerrainSegmenter ready (classes=%d)", self.num_classes)

    # ── Public API ─────────────────────────────────────────────────────────────

    def predict(self, image: Image.Image) -> tuple[np.ndarray, float]:
        """
        Run inference on a PIL image.

        Parameters
        ----------
        image:
            RGB PIL image of any size.

        Returns
        -------
        mask:
            ``uint8`` array of shape ``(H, W)`` containing class indices.
            Dimensions match the *original* image, not the model input size.
        latency_ms:
            Wall-clock inference time in milliseconds.

        Raises
        ------
        SegmentationError
            If the forward pass fails for any reason.
        """
        image = image.convert("RGB")
        original_size = (image.height, image.width)  # (H, W)

        tensor = self._transform(image).unsqueeze(0).to(self.device)

        try:
            t0 = time.perf_counter()
            with torch.no_grad():
                logits = self.model(tensor)
                mask_tensor = torch.argmax(logits, dim=1).squeeze(0)
            latency_ms = (time.perf_counter() - t0) * 1000
        except Exception as exc:
            raise SegmentationError(f"Forward pass failed: {exc}") from exc

        mask = mask_tensor.cpu().numpy().astype(np.uint8)

        # Resize back to original resolution
        if mask.shape != original_size:
            mask = np.array(
                Image.fromarray(mask).resize(
                    (original_size[1], original_size[0]),  # PIL uses (W, H)
                    Image.NEAREST,
                )
            )

        return mask, round(latency_ms, 2)

    def build_color_mask(self, mask: np.ndarray) -> Image.Image:
        """
        Convert a class-index mask to a colour visualization.

        Parameters
        ----------
        mask:
            ``uint8`` array of shape ``(H, W)`` with class indices.

        Returns
        -------
        PIL.Image in RGB mode.
        """
        h, w = mask.shape
        canvas = np.zeros((h, w, 3), dtype=np.uint8)
        for class_id, meta in self.class_metadata.items():
            canvas[mask == class_id] = meta["color"]
        return Image.fromarray(canvas)

    def build_overlay(
        self,
        original: Image.Image,
        mask: np.ndarray,
        alpha: float = 0.5,
    ) -> Image.Image:
        """
        Blend the original image with the colour mask.

        Parameters
        ----------
        original:
            The source RGB image.
        mask:
            Class-index array matching the original's dimensions.
        alpha:
            Mask opacity (0.0 = original only, 1.0 = mask only).
        """
        alpha = max(0.0, min(1.0, alpha))
        orig_np  = np.array(original.convert("RGB"), dtype=np.float32)
        color_np = np.array(self.build_color_mask(mask), dtype=np.float32)
        blended  = (orig_np * (1 - alpha) + color_np * alpha).astype(np.uint8)
        return Image.fromarray(blended)

    def compute_statistics(self, mask: np.ndarray) -> list[dict[str, Any]]:
        """
        Compute per-class coverage statistics.

        Returns a list of dicts sorted by pixel count (descending), each
        containing ``class_id``, ``class_name``, ``color_hex``,
        ``pixel_count``, and ``coverage_pct``.
        """
        total = mask.size
        stats: list[dict[str, Any]] = []

        for class_id, meta in self.class_metadata.items():
            count = int(np.sum(mask == class_id))
            stats.append({
                "class_id":    class_id,
                "class_name":  meta["name"],
                "color_hex":   meta["hex"],
                "pixel_count": count,
                "coverage_pct": round(count / total * 100, 2),
            })

        return sorted(stats, key=lambda x: x["pixel_count"], reverse=True)

    # ── Private helpers ─────────────────────────────────────────────────────────

    @staticmethod
    def _resolve_device(device: str) -> str:
        if device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return device

    def _load_model(self, model_path: Path) -> torch.nn.Module:
        if not model_path.exists():
            raise ModelLoadError(f"Weights file not found: {model_path}")

        try:
            import segmentation_models_pytorch as smp
        except ImportError as exc:
            raise ModelLoadError(
                "segmentation-models-pytorch is not installed. "
                "Run: pip install segmentation-models-pytorch"
            ) from exc

        model = smp.DeepLabV3Plus(
            encoder_name="mobilenet_v2",
            encoder_weights=None,
            in_channels=3,
            classes=self.num_classes,
        )

        checkpoint = torch.load(model_path, map_location=self.device)
        state_dict = (
            checkpoint["model_state_dict"]
            if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint
            else checkpoint
        )

        try:
            model.load_state_dict(state_dict)
        except RuntimeError as exc:
            raise ModelLoadError(
                f"State-dict mismatch — ensure the checkpoint was saved from "
                f"a DeepLabV3+ mobilenet_v2 model with {self.num_classes} classes. "
                f"Original error: {exc}"
            ) from exc

        model.to(self.device)
        model.eval()
        return model
