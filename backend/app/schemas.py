"""Pydantic response/data models shared across the API and internal services."""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class BoundingBox(BaseModel):
    x1: int
    y1: int
    x2: int
    y2: int


class Detection(BaseModel):
    """A single normalized object detection."""

    class_name: str
    confidence: float
    bbox: BoundingBox
    timestamp: float = Field(description="Unix epoch seconds")
    camera_id: str


class PPEState(str, Enum):
    """Per-person PPE compliance state.

    W   = worker, no confirmed PPE
    WH  = helmet only
    WV  = vest only
    WHV = helmet and vest
    """

    W = "W"
    WH = "WH"
    WV = "WV"
    WHV = "WHV"


class PersonStatus(BaseModel):
    """A tracked/associated person with their PPE association result."""

    person_id: Optional[str] = None
    bbox: BoundingBox
    confidence: float
    ppe_state: PPEState
    has_helmet: bool
    has_vest: bool
    gloves_present: Optional[bool] = None
    helmet_confidence: Optional[float] = None
    vest_confidence: Optional[float] = None


class DetectionSnapshot(BaseModel):
    """Current structured detection state, returned by GET /detections and pushed over WS."""

    model_config = {"protected_namespaces": ()}

    camera_id: str
    timestamp: float
    fps: float
    inference_ms: float
    person_count: int
    detections: list[Detection]
    persons: list[PersonStatus] = Field(default_factory=list)
    ppe_enabled: bool = Field(description="True only when a compatible PPE model is configured")
    model_path: str
    ppe_model_path: Optional[str] = None
    device: str


class HealthStatus(BaseModel):
    model_config = {"protected_namespaces": ()}

    status: str
    model_loaded: bool
    ppe_model_loaded: bool
    video_source_connected: bool
    camera_id: str
    device: str
    uptime_seconds: float


class Severity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class Alert(BaseModel):
    id: str
    timestamp: str = Field(description="ISO-8601 UTC")
    camera_id: str
    person_id: Optional[str] = None
    violation_type: str
    severity: Severity
    rule_id: str
    rule_description: str
    confidence: float
    snapshot_url: Optional[str] = None
    explanation: str


class AlertList(BaseModel):
    count: int
    alerts: list[Alert]
