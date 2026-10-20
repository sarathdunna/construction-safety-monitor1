"""Centralised application configuration.

All settings are read from environment variables (with sensible defaults),
loaded from a `.env` file in local development. See `.env.example` for the
full list of supported variables.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings, sourced from environment / `.env` file."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", case_sensitive=False)

    # ── Video source ──────────────────────────────────────────────────────
    VIDEO_SOURCE: str = Field(default="0", description="Webcam index, RTSP URL, or video file path")
    CAMERA_ID: str = Field(default="cam-01", description="Logical identifier for this camera feed")
    FRAME_WIDTH: int = Field(default=1280, ge=64)
    FRAME_HEIGHT: int = Field(default=720, ge=64)
    TARGET_FPS: int = Field(default=15, ge=1, le=60)
    RECONNECT_DELAY_SECS: float = Field(default=2.0, ge=0.1)
    MAX_RECONNECT_DELAY_SECS: float = Field(default=30.0, ge=1.0)

    # ── Model / inference ─────────────────────────────────────────────────
    MODEL_PATH: str = Field(default="yolov8n.pt", description="COCO person-detection model (Phase 1)")
    PPE_MODEL_PATH: Optional[str] = Field(
        default=None,
        description="Optional custom PPE model (person/helmet/vest[/gloves]). Enables Phase 2 violation logic.",
    )
    DEVICE: str = Field(default="cpu", description="'cpu' or 'cuda:0'")
    CONFIDENCE_THRESHOLD: float = Field(default=0.4, ge=0.0, le=1.0)
    IOU_THRESHOLD: float = Field(default=0.45, ge=0.0, le=1.0)
    IMG_SIZE: int = Field(default=640, ge=32)
    JPEG_QUALITY: int = Field(default=80, ge=1, le=100)

    # ── PPE association thresholds ───────────────────────────────────────
    PPE_ASSOCIATION_IOU: float = Field(default=0.10, ge=0.0, le=1.0)
    PPE_CONTAINMENT_THRESHOLD: float = Field(default=0.30, ge=0.0, le=1.0)
    PPE_MIN_CONFIDENCE: float = Field(default=0.35, ge=0.0, le=1.0)
    REQUIRE_GLOVES: bool = Field(default=False, description="Include glove checks in violation logic")

    # ── Alerts ────────────────────────────────────────────────────────────
    ALERT_COOLDOWN_SECS: float = Field(default=30.0, ge=0.0)
    ALERT_DEDUP_GRID_PX: int = Field(default=80, ge=1)
    MAX_ALERTS_IN_MEMORY: int = Field(default=500, ge=1)

    # ── Storage / S3 ──────────────────────────────────────────────────────
    S3_BUCKET: Optional[str] = Field(default=None, description="If set, alert snapshots are uploaded to S3")
    S3_PREFIX: str = Field(default="alerts")
    AWS_REGION: str = Field(default="us-east-1")
    SNAPSHOT_DIR: str = Field(default="data/snapshots", description="Local fallback snapshot directory")
    DB_PATH: str = Field(default="data/safety.db", description="SQLite database path (Phase 2 alert log)")

    # ── Server ────────────────────────────────────────────────────────────
    HOST: str = Field(default="0.0.0.0")
    PORT: int = Field(default=8000)
    CORS_ORIGINS: str = Field(default="*", description="Comma-separated list, or '*'")
    LOG_LEVEL: str = Field(default="INFO")

    @property
    def cors_origin_list(self) -> list[str]:
        if self.CORS_ORIGINS.strip() == "*":
            return ["*"]
        return [o.strip() for o in self.CORS_ORIGINS.split(",") if o.strip()]

    @property
    def ppe_enabled(self) -> bool:
        """PPE violation logic only activates when a custom PPE model is configured."""
        return bool(self.PPE_MODEL_PATH)


@lru_cache
def get_settings() -> Settings:
    return Settings()
