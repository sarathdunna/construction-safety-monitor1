"""API tests for /health, /detections, /alerts.

These tests build a minimal FastAPI app around the real routers but with a
fake VideoProcessor/AlertManager on `app.state`, so no YOLO model needs to
be downloaded/loaded to exercise the HTTP layer.
"""

from __future__ import annotations

import time

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api import alerts as alerts_api
from app.api import detections as detections_api
from app.api import health as health_api
from app.config import Settings
from app.schemas import Alert, BoundingBox, Detection, DetectionSnapshot


class FakeVideoProcessor:
    def __init__(self, connected: bool = True, snapshot: DetectionSnapshot | None = None):
        self._connected = connected
        self._snapshot = snapshot

    def is_connected(self) -> bool:
        return self._connected

    def get_latest_snapshot(self) -> DetectionSnapshot | None:
        return self._snapshot


class FakeAlertManager:
    def __init__(self, alerts: list[Alert]):
        self._alerts = alerts

    def recent_alerts(self, limit: int = 50) -> list[Alert]:
        return self._alerts[:limit]


def _make_app(processor=None, alert_manager=None, ppe_enabled: bool = False) -> FastAPI:
    app = FastAPI()
    app.include_router(health_api.router)
    app.include_router(detections_api.router)
    app.include_router(alerts_api.router)
    app.state.settings = Settings(PPE_MODEL_PATH="models/ppe.pt" if ppe_enabled else None)
    app.state.video_processor = processor
    app.state.alert_manager = alert_manager
    return app


def _sample_snapshot() -> DetectionSnapshot:
    return DetectionSnapshot(
        camera_id="cam-01",
        timestamp=time.time(),
        fps=12.5,
        inference_ms=42.0,
        person_count=1,
        detections=[
            Detection(
                class_name="person", confidence=0.91, bbox=BoundingBox(x1=1, y1=2, x2=3, y2=4),
                timestamp=time.time(), camera_id="cam-01",
            )
        ],
        persons=[],
        ppe_enabled=False,
        model_path="yolov8n.pt",
        ppe_model_path=None,
        device="cpu",
    )


def test_health_ok_when_processor_ready():
    app = _make_app(processor=FakeVideoProcessor(connected=True))
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "healthy"
    assert body["model_loaded"] is True
    assert body["video_source_connected"] is True
    assert body["ppe_model_loaded"] is False


def test_health_reports_disconnected_source():
    app = _make_app(processor=FakeVideoProcessor(connected=False))
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.json()["video_source_connected"] is False


def test_detections_returns_503_before_first_frame():
    app = _make_app(processor=FakeVideoProcessor(connected=True, snapshot=None))
    client = TestClient(app)
    resp = client.get("/detections")
    assert resp.status_code == 503


def test_detections_returns_snapshot():
    app = _make_app(processor=FakeVideoProcessor(connected=True, snapshot=_sample_snapshot()))
    client = TestClient(app)
    resp = client.get("/detections")
    assert resp.status_code == 200
    body = resp.json()
    assert body["camera_id"] == "cam-01"
    assert body["person_count"] == 1
    assert body["ppe_enabled"] is False
    assert len(body["detections"]) == 1


def test_alerts_empty_without_ppe_model():
    app = _make_app(processor=None, alert_manager=None)
    client = TestClient(app)
    resp = client.get("/alerts")
    assert resp.status_code == 200
    body = resp.json()
    assert body == {"count": 0, "alerts": []}


def test_alerts_returns_recent_alerts_when_ppe_enabled():
    alert = Alert(
        id="a1", timestamp="2026-08-13T00:00:00Z", camera_id="cam-01", person_id=None,
        violation_type="no_helmet", severity="high", rule_id="PPE-HELMET-001",
        rule_description="A worker was detected without a required safety helmet.",
        confidence=0.9, snapshot_url=None,
        explanation="Person detection confidence was 0.90; no associated helmet detection exceeded the configured threshold.",
    )
    app = _make_app(alert_manager=FakeAlertManager([alert]), ppe_enabled=True)
    client = TestClient(app)
    resp = client.get("/alerts")
    assert resp.status_code == 200
    body = resp.json()
    assert body["count"] == 1
    assert body["alerts"][0]["violation_type"] == "no_helmet"


def test_alerts_limit_query_param():
    alerts = [
        Alert(
            id=f"a{i}", timestamp="2026-08-13T00:00:00Z", camera_id="cam-01", person_id=None,
            violation_type="no_vest", severity="medium", rule_id="PPE-VEST-001",
            rule_description="A worker was detected without a required high-visibility safety vest.",
            confidence=0.8, snapshot_url=None, explanation="x",
        )
        for i in range(5)
    ]
    app = _make_app(alert_manager=FakeAlertManager(alerts), ppe_enabled=True)
    client = TestClient(app)
    resp = client.get("/alerts?limit=2")
    assert resp.json()["count"] == 2
