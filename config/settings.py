"""
config/settings.py
------------------
Centralised application configuration.

All settings are read from environment variables with sensible defaults
so the same codebase can be used in development, staging, and production
without any code changes — only environment changes.

Usage:
    from config.settings import settings
    print(settings.model_path)
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


# ── Project root (two levels up from this file) ───────────────────────────────
ROOT_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    # ── Paths ─────────────────────────────────────────────────────────────────
    model_path: Path = field(
        default_factory=lambda: Path(
            os.getenv("MODEL_PATH", ROOT_DIR / "models" / "weights" / "offroad_best_model_fast.pth")
        )
    )
    upload_dir: Path = field(
        default_factory=lambda: Path(os.getenv("UPLOAD_DIR", ROOT_DIR / "data" / "uploads"))
    )
    output_dir: Path = field(
        default_factory=lambda: Path(os.getenv("OUTPUT_DIR", ROOT_DIR / "data" / "outputs"))
    )

    # ── Model ─────────────────────────────────────────────────────────────────
    device: str = field(default_factory=lambda: os.getenv("DEVICE", "auto"))
    num_classes: int = 5
    input_size: tuple[int, int] = (512, 512)  # (H, W) fed to the model

    # ── API server ────────────────────────────────────────────────────────────
    host: str = field(default_factory=lambda: os.getenv("HOST", "0.0.0.0"))
    port: int = field(default_factory=lambda: int(os.getenv("PORT", "5000")))
    debug: bool = field(default_factory=lambda: os.getenv("FLASK_DEBUG", "0") == "1")
    secret_key: str = field(
        default_factory=lambda: os.getenv("SECRET_KEY", "dev-secret-change-in-prod")
    )

    # ── CORS ─────────────────────────────────────────────────────────────────
    allowed_origins: list[str] = field(
        default_factory=lambda: os.getenv("ALLOWED_ORIGINS", "*").split(",")
    )

    # ── Upload limits ────────────────────────────────────────────────────────
    max_upload_mb: int = field(
        default_factory=lambda: int(os.getenv("MAX_UPLOAD_MB", "32"))
    )
    allowed_extensions: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})

    # ── Logging ───────────────────────────────────────────────────────────────
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))

    def __post_init__(self) -> None:
        """Create required directories at startup."""
        object.__setattr__(self, "upload_dir", Path(self.upload_dir))
        object.__setattr__(self, "output_dir", Path(self.output_dir))
        object.__setattr__(self, "model_path", Path(self.model_path))
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


# Singleton — import this everywhere
settings = Settings()
