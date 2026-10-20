"""Violation alert generation, deduplication, and persistence.

Only invoked when `settings.ppe_enabled` is True (i.e. a `PPE_MODEL_PATH` is
configured). Converts `PersonPPE` association results into `Alert` records,
applying a cooldown so a worker standing still without a helmet doesn't
generate a new alert every frame ("alert storm").
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from typing import Optional

import cv2
import numpy as np

from app.ppe_logic import PersonPPE
from app.schemas import Alert, Severity
from app.storage import AlertRepository, SnapshotStore

logger = logging.getLogger("safety_monitor.alerts")

RULES = {
    "no_helmet": {
        "rule_id": "PPE-HELMET-001",
        "rule_description": "A worker was detected without a required safety helmet.",
        "severity": Severity.HIGH,
    },
    "no_vest": {
        "rule_id": "PPE-VEST-001",
        "rule_description": "A worker was detected without a required high-visibility safety vest.",
        "severity": Severity.MEDIUM,
    },
    "no_gloves": {
        "rule_id": "PPE-GLOVES-001",
        "rule_description": "A worker was detected without required protective gloves.",
        "severity": Severity.LOW,
    },
}


class AlertManager:
    """Thread-safe alert manager with per-camera/location/type cooldown dedup."""

    def __init__(
        self,
        camera_id: str,
        cooldown_secs: float,
        dedup_grid_px: int,
        max_alerts: int,
        repository: Optional[AlertRepository] = None,
        snapshot_store: Optional[SnapshotStore] = None,
    ) -> None:
        self.camera_id = camera_id
        self.cooldown_secs = cooldown_secs
        self.dedup_grid_px = max(1, dedup_grid_px)
        self.max_alerts = max_alerts
        self.repository = repository
        self.snapshot_store = snapshot_store

        self._lock = threading.Lock()
        self._recent: list[Alert] = []
        self._cooldowns: dict[str, float] = {}

    def _dedupe_key(self, violation_type: str, person: PersonPPE) -> str:
        gx = person.person.cx // self.dedup_grid_px
        gy = person.person.cy // self.dedup_grid_px
        return f"{self.camera_id}:{violation_type}:{gx}:{gy}"

    def evaluate(
        self,
        persons: list[PersonPPE],
        frame: np.ndarray,
        require_gloves: bool,
    ) -> list[Alert]:
        """Evaluate PPE association results and return newly created alerts."""
        now = time.time()
        new_alerts: list[Alert] = []

        for p in persons:
            violations: list[str] = []
            if not p.has_helmet:
                violations.append("no_helmet")
            if not p.has_vest:
                violations.append("no_vest")
            if require_gloves and p.gloves_present is False:
                violations.append("no_gloves")

            for violation_type in violations:
                key = self._dedupe_key(violation_type, p)
                if now - self._cooldowns.get(key, 0.0) < self.cooldown_secs:
                    continue
                self._cooldowns[key] = now

                alert = self._build_alert(violation_type, p, frame, now)
                self._store(alert)
                new_alerts.append(alert)
                logger.warning(
                    "ppe_violation type=%s camera=%s rule=%s confidence=%.2f",
                    violation_type, self.camera_id, RULES[violation_type]["rule_id"], p.person.confidence,
                )

        return new_alerts

    def _build_alert(
        self, violation_type: str, p: PersonPPE, frame: np.ndarray, now: float
    ) -> Alert:
        rule = RULES[violation_type]
        alert_id = str(uuid.uuid4())

        snapshot_url = None
        if self.snapshot_store is not None:
            crop = self._crop(frame, p)
            ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if ok:
                try:
                    snapshot_url = self.snapshot_store.save(alert_id, buf.tobytes())
                except Exception as exc:
                    logger.error("snapshot_save_failed alert_id=%s reason=%s", alert_id, exc)

        explanation = (
            f"Person detection confidence was {p.person.confidence:.2f}; "
            f"no associated {violation_type.replace('no_', '')} detection exceeded the configured threshold."
        )

        return Alert(
            id=alert_id,
            timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)),
            camera_id=self.camera_id,
            person_id=None,
            violation_type=violation_type,
            severity=rule["severity"],
            rule_id=rule["rule_id"],
            rule_description=rule["rule_description"],
            confidence=round(p.person.confidence, 3),
            snapshot_url=snapshot_url,
            explanation=explanation,
        )

    @staticmethod
    def _crop(frame: np.ndarray, p: PersonPPE, pad: int = 20) -> np.ndarray:
        h, w = frame.shape[:2]
        x1 = max(0, p.person.x1 - pad)
        y1 = max(0, p.person.y1 - pad)
        x2 = min(w, p.person.x2 + pad)
        y2 = min(h, p.person.y2 + pad)
        return frame[y1:y2, x1:x2].copy()

    def _store(self, alert: Alert) -> None:
        with self._lock:
            self._recent.append(alert)
            if len(self._recent) > self.max_alerts:
                self._recent = self._recent[-self.max_alerts :]
        if self.repository is not None:
            try:
                self.repository.save(alert.model_dump())
            except Exception as exc:
                logger.error("alert_persist_failed id=%s reason=%s", alert.id, exc)

    def recent_alerts(self, limit: int = 50) -> list[Alert]:
        with self._lock:
            return list(reversed(self._recent[-limit:]))
