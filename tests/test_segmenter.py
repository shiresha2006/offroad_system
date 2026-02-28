"""
tests/test_segmenter.py
------------------------
Unit tests for the TerrainSegmenter service.

These tests mock the PyTorch model so no GPU or weights file is required.
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.services.segmenter import CLASS_METADATA, TerrainSegmenter


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_segmenter_with_mock_model(mask_value: int = 0) -> TerrainSegmenter:
    """Instantiate a TerrainSegmenter with a fully mocked model."""
    import torch

    mock_model = MagicMock()
    logits = torch.zeros(1, 5, 512, 512)
    logits[0, mask_value, :, :] = 10.0  # force argmax → mask_value
    mock_model.return_value = logits
    mock_model.to.return_value = mock_model

    with patch("backend.services.segmenter.TerrainSegmenter._load_model", return_value=mock_model):
        seg = TerrainSegmenter.__new__(TerrainSegmenter)
        seg.device       = "cpu"
        seg.num_classes  = 5
        seg.input_size   = (512, 512)
        seg.class_metadata = CLASS_METADATA
        seg.model        = mock_model
        from torchvision import transforms
        seg._transform = transforms.Compose([
            transforms.Resize((512, 512)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
    return seg


# ── predict ───────────────────────────────────────────────────────────────────

class TestPredict:
    def test_returns_mask_and_latency(self):
        seg   = _make_segmenter_with_mock_model(mask_value=1)
        image = Image.new("RGB", (100, 80))
        mask, latency = seg.predict(image)
        assert isinstance(mask, np.ndarray)
        assert isinstance(latency, float)

    def test_mask_shape_matches_input_image(self):
        seg   = _make_segmenter_with_mock_model()
        image = Image.new("RGB", (320, 240))
        mask, _ = seg.predict(image)
        assert mask.shape == (240, 320)   # (H, W)

    def test_mask_dtype_is_uint8(self):
        seg   = _make_segmenter_with_mock_model()
        mask, _ = seg.predict(Image.new("RGB", (64, 64)))
        assert mask.dtype == np.uint8

    def test_mask_values_in_valid_range(self):
        seg  = _make_segmenter_with_mock_model()
        mask, _ = seg.predict(Image.new("RGB", (64, 64)))
        assert mask.min() >= 0
        assert mask.max() < seg.num_classes


# ── build_color_mask ──────────────────────────────────────────────────────────

class TestBuildColorMask:
    def test_returns_pil_image(self):
        seg  = _make_segmenter_with_mock_model()
        mask = np.zeros((64, 64), dtype=np.uint8)
        result = seg.build_color_mask(mask)
        assert isinstance(result, Image.Image)

    def test_output_size_matches_mask(self):
        seg  = _make_segmenter_with_mock_model()
        mask = np.zeros((100, 200), dtype=np.uint8)
        out  = seg.build_color_mask(mask)
        assert out.size == (200, 100)   # PIL size is (W, H)

    def test_background_class_maps_to_black(self):
        seg  = _make_segmenter_with_mock_model()
        mask = np.zeros((4, 4), dtype=np.uint8)   # all background
        out  = np.array(seg.build_color_mask(mask))
        assert (out == 0).all()


# ── compute_statistics ────────────────────────────────────────────────────────

class TestComputeStatistics:
    def test_returns_list(self):
        seg  = _make_segmenter_with_mock_model()
        mask = np.zeros((64, 64), dtype=np.uint8)
        stats = seg.compute_statistics(mask)
        assert isinstance(stats, list)

    def test_all_classes_present(self):
        seg  = _make_segmenter_with_mock_model()
        mask = np.zeros((64, 64), dtype=np.uint8)
        ids  = {s["class_id"] for s in seg.compute_statistics(mask)}
        assert ids == set(CLASS_METADATA.keys())

    def test_coverage_sums_to_100(self):
        seg  = _make_segmenter_with_mock_model()
        mask = np.random.randint(0, 5, (64, 64), dtype=np.uint8)
        total = sum(s["coverage_pct"] for s in seg.compute_statistics(mask))
        assert abs(total - 100.0) < 0.1

    def test_sorted_by_pixel_count_descending(self):
        seg  = _make_segmenter_with_mock_model()
        mask = np.zeros((64, 64), dtype=np.uint8)
        stats = seg.compute_statistics(mask)
        counts = [s["pixel_count"] for s in stats]
        assert counts == sorted(counts, reverse=True)

    def test_stat_schema(self):
        seg  = _make_segmenter_with_mock_model()
        mask = np.zeros((64, 64), dtype=np.uint8)
        for s in seg.compute_statistics(mask):
            assert "class_id"    in s
            assert "class_name"  in s
            assert "color_hex"   in s
            assert "pixel_count" in s
            assert "coverage_pct" in s
