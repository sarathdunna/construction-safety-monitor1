"""Unit tests for PPE association logic (app/ppe_logic.py)."""

from __future__ import annotations

import time

from app.detector import RawDetection
from app.ppe_logic import associate_ppe, classify_ppe_label


def _det(class_name: str, x1: int, y1: int, x2: int, y2: int, confidence: float = 0.9) -> RawDetection:
    return RawDetection(
        class_name=class_name, confidence=confidence, x1=x1, y1=y1, x2=x2, y2=y2,
        timestamp=time.time(), camera_id="cam-01",
    )


def test_classify_ppe_label_variants():
    assert classify_ppe_label("person") == "person"
    assert classify_ppe_label("helmet") == "helmet"
    assert classify_ppe_label("hardhat") == "helmet"
    assert classify_ppe_label("safety vest") == "vest"
    assert classify_ppe_label("hi-vis vest") == "vest"
    assert classify_ppe_label("glove") == "glove"
    assert classify_ppe_label("no_helmet") is None
    # Roboflow construction-PPE style negatives must not count as PPE present
    assert classify_ppe_label("NO-Hardhat") is None
    assert classify_ppe_label("NO-Safety Vest") is None
    assert classify_ppe_label("without_helmet") is None
    assert classify_ppe_label("Hardhat") == "helmet"
    assert classify_ppe_label("Safety Vest") == "vest"
    assert classify_ppe_label("car") is None


def test_person_with_helmet_and_vest_is_whv():
    person = _det("person", 100, 100, 200, 400)
    helmet = _det("helmet", 110, 95, 190, 150)   # inside upper-body region
    vest = _det("vest", 100, 200, 200, 380)      # inside full body

    results = associate_ppe([person, helmet, vest])
    assert len(results) == 1
    r = results[0]
    assert r.has_helmet is True
    assert r.has_vest is True
    assert r.ppe_state == "WHV"


def test_person_with_no_ppe_is_w():
    person = _det("person", 100, 100, 200, 400)
    results = associate_ppe([person])
    assert len(results) == 1
    r = results[0]
    assert r.has_helmet is False
    assert r.has_vest is False
    assert r.ppe_state == "W"


def test_person_with_only_helmet_is_wh():
    person = _det("person", 0, 0, 100, 300)
    helmet = _det("helmet", 10, 0, 90, 60)
    results = associate_ppe([person, helmet])
    assert results[0].ppe_state == "WH"


def test_helmet_far_from_person_not_associated():
    person = _det("person", 0, 0, 100, 300)
    far_helmet = _det("helmet", 500, 500, 560, 560)
    results = associate_ppe([person, far_helmet])
    assert results[0].has_helmet is False
    assert results[0].ppe_state == "W"


def test_low_confidence_ppe_is_ignored():
    person = _det("person", 100, 100, 200, 400)
    weak_helmet = _det("helmet", 110, 95, 190, 150, confidence=0.10)
    results = associate_ppe([person, weak_helmet], min_confidence=0.35)
    assert results[0].has_helmet is False


def test_best_match_picks_highest_confidence_candidate():
    person = _det("person", 100, 100, 200, 400)
    weak = _det("helmet", 110, 95, 190, 150, confidence=0.40)
    strong = _det("helmet", 115, 96, 185, 145, confidence=0.85)
    results = associate_ppe([person, weak, strong])
    assert results[0].helmet_confidence == 0.85


def test_multiple_persons_independent_association():
    p1 = _det("person", 0, 0, 100, 300)
    h1 = _det("helmet", 10, 0, 90, 60)
    p2 = _det("person", 300, 0, 400, 300)  # no helmet nearby

    results = associate_ppe([p1, h1, p2])
    by_x1 = sorted(results, key=lambda r: r.person.x1)
    assert by_x1[0].has_helmet is True
    assert by_x1[1].has_helmet is False


def test_gloves_only_checked_when_required():
    person = _det("person", 0, 0, 100, 300)
    results = associate_ppe([person], require_gloves=False)
    assert results[0].gloves_present is None

    results_required = associate_ppe([person], require_gloves=True)
    assert results_required[0].gloves_present is False
