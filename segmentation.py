"""
backend/routes/segmentation.py
--------------------------------
All segmentation-related API routes, grouped under the ``/api`` prefix.

Endpoints
---------
GET  /api/health          Server + model liveness probe
GET  /api/classes         Terrain class metadata
POST /api/segment         Segment a single image → JSON with base64 images
POST /api/segment/batch   Segment multiple images → JSON array
POST /api/segment/csv     Segment an image → CSV file download
"""

from __future__ import annotations

import csv
import io
import logging

from flask import Blueprint, Response, jsonify, request

from backend.services.segmenter import CLASS_METADATA, SegmentationError, TerrainSegmenter
from backend.utils.image import (
    InvalidImageError,
    image_to_b64_png,
    load_image_from_b64,
    load_image_from_bytes,
    validate_extension,
)
from config.settings import settings

logger = logging.getLogger(__name__)

bp = Blueprint("segmentation", __name__, url_prefix="/api")

# Injected by the application factory
_segmenter: TerrainSegmenter | None = None


def init_segmenter(segmenter: TerrainSegmenter) -> None:
    """Register the shared segmenter instance with this blueprint."""
    global _segmenter
    _segmenter = segmenter


def _get_segmenter() -> TerrainSegmenter:
    if _segmenter is None:
        raise RuntimeError("Segmenter has not been initialised.")
    return _segmenter


# ── Helpers ────────────────────────────────────────────────────────────────────

def _extract_image_from_request():
    """
    Parse a PIL Image from the current Flask request.

    Accepts:
    - ``multipart/form-data`` with key ``file``
    - ``application/json`` with key ``image_b64``

    Raises ``InvalidImageError`` for bad inputs.
    """
    content_type = request.content_type or ""

    if "multipart/form-data" in content_type:
        if "file" not in request.files:
            raise InvalidImageError("No 'file' field found in multipart request.")
        upload = request.files["file"]
        validate_extension(upload.filename)
        return load_image_from_bytes(upload.read())

    if "application/json" in content_type:
        payload = request.get_json(silent=True) or {}
        b64 = payload.get("image_b64", "")
        if not b64:
            raise InvalidImageError("JSON body must contain 'image_b64'.")
        return load_image_from_b64(b64)

    raise InvalidImageError(
        "Unsupported Content-Type. Use multipart/form-data or application/json."
    )


def _segment_one(alpha: float = 0.5) -> dict:
    """Run segmentation on the request image and return a result dict."""
    seg   = _get_segmenter()
    image = _extract_image_from_request()
    mask, latency_ms = seg.predict(image)
    return {
        "mask_b64":    image_to_b64_png(seg.build_color_mask(mask)),
        "overlay_b64": image_to_b64_png(seg.build_overlay(image, mask, alpha=alpha)),
        "statistics":  seg.compute_statistics(mask),
        "latency_ms":  latency_ms,
        "image_shape": {"height": image.height, "width": image.width},
        "_mask":       mask,   # internal — stripped before serialisation
        "_image":      image,  # internal — stripped before serialisation
    }


# ── Routes ─────────────────────────────────────────────────────────────────────

@bp.route("/health", methods=["GET"])
def health():
    """
    Liveness / readiness probe.

    Returns 200 when the model is loaded and ready; 503 otherwise.
    """
    seg = _segmenter
    if seg is None:
        return jsonify({"status": "error", "model_loaded": False}), 503

    return jsonify({
        "status":       "ok",
        "model_loaded": True,
        "device":       seg.device,
        "num_classes":  seg.num_classes,
        "input_size":   list(seg.input_size),
    })


@bp.route("/classes", methods=["GET"])
def get_classes():
    """Return metadata for all terrain classes."""
    return jsonify({
        "classes": [
            {
                "id":    cid,
                "name":  meta["name"],
                "color": meta["hex"],
            }
            for cid, meta in CLASS_METADATA.items()
        ]
    })


@bp.route("/segment", methods=["POST"])
def segment_image():
    """
    Segment a single terrain image.

    Request
    -------
    multipart/form-data:  ``file=<image>``
    application/json:     ``{"image_b64": "<data URI or raw base64>"}``

    Query parameters
    ----------------
    alpha : float, default 0.5
        Overlay opacity (0.0 – 1.0).

    Response
    --------
    JSON with ``mask_b64``, ``overlay_b64``, ``statistics``, ``latency_ms``,
    ``image_shape``.
    """
    try:
        alpha = float(request.args.get("alpha", 0.5))
        alpha = max(0.0, min(1.0, alpha))
        result = _segment_one(alpha=alpha)
        # Remove internal keys before serialising
        result.pop("_mask",  None)
        result.pop("_image", None)
        return jsonify({"success": True, **result})

    except InvalidImageError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    except SegmentationError as exc:
        logger.exception("Segmentation failed")
        return jsonify({"success": False, "error": str(exc)}), 500
    except Exception as exc:
        logger.exception("Unexpected error in /api/segment")
        return jsonify({"success": False, "error": "Internal server error."}), 500


@bp.route("/segment/batch", methods=["POST"])
def segment_batch():
    """
    Segment multiple images in a single request.

    Request (multipart/form-data)
    -----------------------------
    Attach multiple files under the key ``files``.

    Request (application/json)
    --------------------------
    ``{"images_b64": ["<base64>", ...]}``

    Response
    --------
    ``{"success": true, "count": N, "results": [...]}``
    """
    seg = _get_segmenter()
    images = []

    content_type = request.content_type or ""
    try:
        if "multipart/form-data" in content_type:
            for upload in request.files.getlist("files"):
                validate_extension(upload.filename)
                images.append(load_image_from_bytes(upload.read()))
        elif "application/json" in content_type:
            payload = request.get_json(silent=True) or {}
            for b64 in payload.get("images_b64", []):
                images.append(load_image_from_b64(b64))
        else:
            return jsonify({"success": False, "error": "Unsupported Content-Type."}), 415

        if not images:
            return jsonify({"success": False, "error": "No images provided."}), 400

        results = []
        for image in images:
            mask, latency_ms = seg.predict(image)
            results.append({
                "mask_b64":    image_to_b64_png(seg.build_color_mask(mask)),
                "overlay_b64": image_to_b64_png(seg.build_overlay(image, mask)),
                "statistics":  seg.compute_statistics(mask),
                "latency_ms":  latency_ms,
                "image_shape": {"height": image.height, "width": image.width},
            })

        return jsonify({"success": True, "count": len(results), "results": results})

    except InvalidImageError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    except Exception as exc:
        logger.exception("Batch segmentation error")
        return jsonify({"success": False, "error": "Internal server error."}), 500


@bp.route("/segment/csv", methods=["POST"])
def segment_csv():
    """
    Segment an image and stream per-pixel classifications as a CSV file.

    The image is downsampled to at most 320 × 240 before exporting to keep
    the file size manageable (~76 800 rows).

    Columns: ``row, col, class_id, class_name, color_hex``
    """
    seg = _get_segmenter()
    try:
        image = _extract_image_from_request()
        # Downscale to cap row count
        image.thumbnail((320, 240), resample=0)
        mask, _ = seg.predict(image)

        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["row", "col", "class_id", "class_name", "color_hex"])

        h, w = mask.shape
        for r in range(h):
            for c in range(w):
                cid  = int(mask[r, c])
                meta = CLASS_METADATA.get(cid, CLASS_METADATA[0])
                writer.writerow([r, c, cid, meta["name"], meta["hex"]])

        return Response(
            buf.getvalue(),
            mimetype="text/csv",
            headers={"Content-Disposition": "attachment; filename=segmentation.csv"},
        )

    except InvalidImageError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    except Exception as exc:
        logger.exception("CSV export error")
        return jsonify({"success": False, "error": "Internal server error."}), 500
