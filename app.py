"""
backend/app.py
---------------
Flask application factory.

Usage
-----
    # Development
    python -m backend.app

    # Production (gunicorn)
    gunicorn "backend.app:create_app()" --bind 0.0.0.0:5000 --workers 2

Environment variables
---------------------
See ``config/settings.py`` for the full list.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from flask import Flask
from flask_cors import CORS

# Allow running from project root: python -m backend.app
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.middleware.error_handlers import register_error_handlers
from backend.routes.segmentation import bp as seg_bp, init_segmenter
from backend.services.segmenter import ModelLoadError, TerrainSegmenter
from config.settings import settings


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )


def create_app() -> Flask:
    """
    Application factory.

    Creates and returns a fully configured Flask application.
    The segmenter model is loaded once here and shared across all requests.
    """
    _configure_logging(settings.log_level)
    logger = logging.getLogger(__name__)

    app = Flask(__name__)
    app.config["SECRET_KEY"]            = settings.secret_key
    app.config["MAX_CONTENT_LENGTH"]    = settings.max_upload_bytes

    # CORS
    CORS(app, resources={
        r"/api/*": {
            "origins":      settings.allowed_origins,
            "methods":      ["GET", "POST", "OPTIONS"],
            "allow_headers": ["Content-Type", "Authorization"],
        }
    })

    # Error handlers
    register_error_handlers(app)

    # Load model
    try:
        segmenter = TerrainSegmenter(
            model_path=settings.model_path,
            device=settings.device,
            input_size=settings.input_size,
        )
        init_segmenter(segmenter)
        logger.info("Model loaded successfully on device=%s", segmenter.device)
    except ModelLoadError as exc:
        logger.error("Failed to load model: %s", exc)
        logger.warning("API will start but all inference endpoints will return 503.")
    except Exception as exc:
        logger.exception("Unexpected error loading model: %s", exc)

    # Register blueprints
    app.register_blueprint(seg_bp)

    logger.info(
        "Application ready  host=%s  port=%d  debug=%s",
        settings.host,
        settings.port,
        settings.debug,
    )
    return app


# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app = create_app()
    app.run(
        host=settings.host,
        port=settings.port,
        debug=settings.debug,
    )
