"""Unit tests for alert deduplication/cooldown (app/alerts.py)."""

from __future__ import annotations

import time

import numpy as np

from app.alerts import AlertManager
from app.detector import RawDetection
from app.ppe_logic import PersonPPE


def _frame() -> np.ndarray:
    return np.zeros((480, 640, 3), dtype=np.uint8)


def _person_ppe(x1: int, y1: int, x2: int, y2: int, has_helmet: bool = False, has_vest: bool = True) -> PersonPPE:
    det = RawDetection(
        class_name="person", confidence=0.9, x1=x1, y1=y1, x2=x2, y2=y2,
        timestamp=time.time(), camera_id="cam-01",
    )
    state = "WHV" if has_helmet and has_vest else "WH" if has_helmet else "WV" if has_vest else "W"
    return PersonPPE(
        person=det, has_helmet=has_helmet, has_vest=has_vest, gloves_present=None,
        helmet_confidence=None, vest_confidence=0.8 if has_vest else None, ppe_state=state,
    )


def _manager(cooldown_secs: float = 30.0, grid_px: int = 80) -> AlertManager:
    return AlertManager(
        camera_id="cam-01", cooldown_secs=cooldown_secs, dedup_grid_px=grid_px,
        max_alerts=500, repository=None, snapshot_store=None,
    )


def test_no_helmet_generates_one_alert():
    mgr = _manager()
    person = _person_ppe(100, 100, 200, 400, has_helmet=False, has_vest=True)
    alerts = mgr.evaluate([person], _frame(), require_gloves=False)
    assert len(alerts) == 1
    assert alerts[0].violation_type == "no_helmet"
    assert alerts[0].rule_id == "PPE-HELMET-001"
    assert alerts[0].severity == "high"


def test_compliant_person_generates_no_alert():
    mgr = _manager()
    person = _person_ppe(100, 100, 200, 400, has_helmet=True, has_vest=True)
    alerts = mgr.evaluate([person], _frame(), require_gloves=False)
    assert alerts == []


def test_repeated_violation_same_location_is_deduped_within_cooldown():
    mgr = _manager(cooldown_secs=30.0)
    person = _person_ppe(100, 100, 200, 400, has_helmet=False, has_vest=True)

    first = mgr.evaluate([person], _frame(), require_gloves=False)
    second = mgr.evaluate([person], _frame(), require_gloves=False)

    assert len(first) == 1
    assert len(second) == 0  # suppressed by cooldown
    assert len(mgr.recent_alerts(10)) == 1


def test_alert_allowed_again_after_cooldown_expires():
    mgr = _manager(cooldown_secs=0.05)
    person = _person_ppe(100, 100, 200, 400, has_helmet=False, has_vest=True)

    first = mgr.evaluate([person], _frame(), require_gloves=False)
    time.sleep(0.1)
    second = mgr.evaluate([person], _frame(), require_gloves=False)

    assert len(first) == 1
    assert len(second) == 1
    assert len(mgr.recent_alerts(10)) == 2


def test_different_locations_are_not_deduped():
    mgr = _manager(cooldown_secs=30.0, grid_px=80)
    person_a = _person_ppe(0, 0, 60, 200, has_helmet=False, has_vest=True)
    person_b = _person_ppe(500, 500, 560, 700, has_helmet=False, has_vest=True)

    alerts_a = mgr.evaluate([person_a], _frame(), require_gloves=False)
    alerts_b = mgr.evaluate([person_b], _frame(), require_gloves=False)

    assert len(alerts_a) == 1
    assert len(alerts_b) == 1


def test_multiple_violation_types_for_same_person():
    mgr = _manager()
    person = _person_ppe(100, 100, 200, 400, has_helmet=False, has_vest=False)
    alerts = mgr.evaluate([person], _frame(), require_gloves=False)
    types = {a.violation_type for a in alerts}
    assert types == {"no_helmet", "no_vest"}
