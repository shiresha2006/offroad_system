"""
tests/test_api.py
------------------
Integration tests for the Flask REST API.

Run with:
    pytest tests/ -v

These tests use a lightweight mock segmenter so no GPU or model weights
are required.  They verify HTTP status codes, response shapes, error
handling, and CORS headers.
"""

from __future__ import annotations

import base64
import io
import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from PIL import Image

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.app import create_app
from backend.services.segmenter import CLASS_METADATA


# ── Fixtures ───────────────────────────────────────────────────────────────────

def _make_mock_segmenter() -> MagicMock:
    """Return a mock TerrainSegmenter that produces deterministic output."""
    seg = MagicMock()
    seg.device      = "cpu"
    seg.num_classes = 5
    seg.input_size  = (512, 512)
    seg.class_metadata = CLASS_METADATA

    mask = np.zeros((64, 64), dtype=np.uint8)
    seg.predict.return_value = (mask, 12.5)
    seg.build_color_mask.return_value = Image.new("RGB", (64, 64), color=(0, 0, 0))
    seg.build_overlay.return_value    = Image.new("RGB", (64, 64), color=(0, 0, 0))
    seg.compute_statistics.return_value = [
        {"class_id": 0, "class_name": "Background", "color_hex": "#000000",
         "pixel_count": 4096, "coverage_pct": 100.0}
    ]
    return seg


def _make_png_bytes(size: tuple[int, int] = (64, 64)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=(100, 150, 200)).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture()
def client():
    """Flask test client with a mock segmenter."""
    mock_seg = _make_mock_segmenter()

    with patch("backend.routes.segmentation._segmenter", mock_seg):
        app = create_app.__wrapped__() if hasattr(create_app, "__wrapped__") else create_app()
        app.config["TESTING"] = True

        # Inject mock directly into the blueprint's global
        import backend.routes.segmentation as seg_module
        seg_module._segmenter = mock_seg

        with app.test_client() as c:
            yield c


# ── Health ─────────────────────────────────────────────────────────────────────

class TestHealth:
    def test_returns_200(self, client):
        r = client.get("/api/health")
        assert r.status_code == 200

    def test_response_schema(self, client):
        data = r = client.get("/api/health").get_json()
        assert data["status"] == "ok"
        assert data["model_loaded"] is True
        assert "device" in data
        assert "num_classes" in data

    def test_cors_header_present(self, client):
        r = client.get("/api/health", headers={"Origin": "http://localhost:3000"})
        assert "Access-Control-Allow-Origin" in r.headers


# ── Classes ────────────────────────────────────────────────────────────────────

class TestGetClasses:
    def test_returns_200(self, client):
        assert client.get("/api/classes").status_code == 200

    def test_all_classes_returned(self, client):
        data = client.get("/api/classes").get_json()
        assert len(data["classes"]) == len(CLASS_METADATA)

    def test_class_schema(self, client):
        classes = client.get("/api/classes").get_json()["classes"]
        for cls in classes:
            assert "id"    in cls
            assert "name"  in cls
            assert "color" in cls


# ── Segment ────────────────────────────────────────────────────────────────────

class TestSegment:
    def test_valid_upload_returns_200(self, client):
        r = client.post(
            "/api/segment",
            data={"file": (io.BytesIO(_make_png_bytes()), "test.png")},
            content_type="multipart/form-data",
        )
        assert r.status_code == 200

    def test_response_contains_required_keys(self, client):
        r = client.post(
            "/api/segment",
            data={"file": (io.BytesIO(_make_png_bytes()), "test.png")},
            content_type="multipart/form-data",
        )
        data = r.get_json()
        assert data["success"] is True
        for key in ("mask_b64", "overlay_b64", "statistics", "latency_ms", "image_shape"):
            assert key in data, f"Missing key: {key}"

    def test_mask_b64_is_valid_data_uri(self, client):
        data = client.post(
            "/api/segment",
            data={"file": (io.BytesIO(_make_png_bytes()), "test.png")},
            content_type="multipart/form-data",
        ).get_json()
        assert data["mask_b64"].startswith("data:image/png;base64,")

    def test_missing_file_returns_400(self, client):
        r = client.post("/api/segment", content_type="multipart/form-data")
        assert r.status_code == 400
        assert r.get_json()["success"] is False

    def test_invalid_extension_returns_400(self, client):
        r = client.post(
            "/api/segment",
            data={"file": (io.BytesIO(b"fake"), "virus.exe")},
            content_type="multipart/form-data",
        )
        assert r.status_code == 400

    def test_json_b64_input(self, client):
        b64 = base64.b64encode(_make_png_bytes()).decode()
        r = client.post(
            "/api/segment",
            json={"image_b64": b64},
        )
        assert r.status_code == 200
        assert r.get_json()["success"] is True

    def test_alpha_query_param_accepted(self, client):
        r = client.post(
            "/api/segment?alpha=0.7",
            data={"file": (io.BytesIO(_make_png_bytes()), "test.png")},
            content_type="multipart/form-data",
        )
        assert r.status_code == 200

    def test_wrong_http_method_returns_405(self, client):
        assert client.get("/api/segment").status_code == 405


# ── Segment CSV ────────────────────────────────────────────────────────────────

class TestSegmentCSV:
    def test_returns_csv_content_type(self, client):
        r = client.post(
            "/api/segment/csv",
            data={"file": (io.BytesIO(_make_png_bytes()), "test.png")},
            content_type="multipart/form-data",
        )
        assert r.status_code == 200
        assert "text/csv" in r.content_type

    def test_csv_has_header_row(self, client):
        r = client.post(
            "/api/segment/csv",
            data={"file": (io.BytesIO(_make_png_bytes()), "test.png")},
            content_type="multipart/form-data",
        )
        lines = r.data.decode().splitlines()
        assert lines[0] == "row,col,class_id,class_name,color_hex"

    def test_csv_disposition_header(self, client):
        r = client.post(
            "/api/segment/csv",
            data={"file": (io.BytesIO(_make_png_bytes()), "test.png")},
            content_type="multipart/form-data",
        )
        assert "attachment" in r.headers.get("Content-Disposition", "")


# ── 404 / generic errors ────────────────────────────────────────────────────────

class TestErrorHandlers:
    def test_unknown_route_returns_404(self, client):
        r = client.get("/api/does-not-exist")
        assert r.status_code == 404
        assert "error" in r.get_json()

    def test_404_response_is_json(self, client):
        r = client.get("/api/does-not-exist")
        assert r.content_type == "application/json"
