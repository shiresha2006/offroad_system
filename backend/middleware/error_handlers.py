"""
backend/middleware/error_handlers.py
-------------------------------------
Centralised HTTP error handlers registered on the Flask application.

All error responses follow the same JSON schema:
    {
        "error":   "<human-readable message>",
        "status":  <http status code>
    }
"""

from __future__ import annotations

import logging

from flask import Flask, jsonify
from werkzeug.exceptions import HTTPException

logger = logging.getLogger(__name__)


def register_error_handlers(app: Flask) -> None:
    """Attach all error handlers to *app*."""

    @app.errorhandler(400)
    def bad_request(exc):
        return _json_error(str(exc.description), 400)

    @app.errorhandler(404)
    def not_found(exc):
        return _json_error("Endpoint not found.", 404)

    @app.errorhandler(405)
    def method_not_allowed(exc):
        return _json_error("HTTP method not allowed for this endpoint.", 405)

    @app.errorhandler(413)
    def payload_too_large(exc):
        from config.settings import settings
        return _json_error(
            f"File exceeds the maximum allowed size of {settings.max_upload_mb} MB.",
            413,
        )

    @app.errorhandler(415)
    def unsupported_media_type(exc):
        return _json_error(
            "Unsupported media type. Send multipart/form-data or application/json.",
            415,
        )

    @app.errorhandler(500)
    def internal_server_error(exc):
        logger.exception("Unhandled server error")
        return _json_error("An unexpected server error occurred.", 500)

    @app.errorhandler(HTTPException)
    def handle_http_exception(exc):
        return _json_error(exc.description, exc.code)


def _json_error(message: str, status: int):
    return jsonify({"error": message, "status": status}), status
