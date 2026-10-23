"""PPE association and safety-rule engine.

This module is only meaningful when a custom PPE-trained model (person +
helmet + vest [+ gloves]) is configured via `PPE_MODEL_PATH`. With the
generic COCO model, no helmet/vest/glove classes exist, so association
trivially yields state `W` (unconfirmed) for every person — the caller
(`video_stream.py`) gates violation *alerting* on `settings.ppe_enabled` so
Phase 1 never emits false PPE violations.

Association method
-------------------
For each detected person, we look at the *other* detected classes (helmet,
vest, gloves — matched by substring against the model's own class names) and
associate the best-matching box using two signals:

1. Containment: what fraction of the candidate PPE box's area lies inside
   the person's box (or a sub-region of it, e.g. upper body for helmets).
2. IoU: standard intersection-over-union between the PPE box and the
   region of interest.

A PPE box is associated if it clears `PPE_CONTAINMENT_THRESHOLD` containment
OR `PPE_ASSOCIATION_IOU` IoU, AND its own confidence is >= `PPE_MIN_CONFIDENCE`.
When multiple candidates qualify, the highest-confidence one wins ("best
match per PPE type").

Known limitations
------------------
* Pure geometric association, no identity tracking: in crowded/overlapping
  scenes, a helmet may be attributed to the wrong nearby person.
* No temporal smoothing in Phase 1 — a single frame's miss can register as
  a transient non-association. Alert-level cooldown/dedup exists in
  `alerts.py` to reduce alert storms.
* Occlusion (e.g. a worker facing away, helmet out of frame) will read as
  "no helmet detected" even if actually worn.
* Accuracy is entirely dependent on the quality/coverage of the supplied
  PPE model; this module performs no model validation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.detector import RawDetection

HELMET_TOKENS = ("helmet", "hardhat", "hard_hat", "hard-hat")
VEST_TOKENS = ("vest", "hi-vis", "hivis", "high_vis", "high-vis")
GLOVE_TOKENS = ("glove",)
PERSON_TOKEN = "person"

NO_HELMET_TOKENS = ("no_helmet", "no-helmet", "nohelmet", "no_hardhat", "no-hardhat", "nohardhat")
NO_VEST_TOKENS = ("no_vest", "no-vest", "novest")
# Explicit-negative class names such as "NO-Hardhat" or "NO-Safety Vest"
# (Roboflow construction-PPE datasets) or "without_helmet".
NEGATIVE_PREFIX = re.compile(r"^(no|without)[\s_\-]")


def _matches(label: str, tokens: tuple[str, ...]) -> bool:
    return any(t in label for t in tokens)


def classify_ppe_label(label: str) -> str | None:
    """Map a raw model class name to a coarse PPE category, or None."""
    label = label.lower()
    if NEGATIVE_PREFIX.match(label) or _matches(label, NO_HELMET_TOKENS) or _matches(label, NO_VEST_TOKENS):
        return None  # explicit-negative classes are not treated as PPE presence
    if label == PERSON_TOKEN:
        return "person"
    if _matches(label, HELMET_TOKENS):
        return "helmet"
    if _matches(label, VEST_TOKENS):
        return "vest"
    if _matches(label, GLOVE_TOKENS):
        return "glove"
    return None


def _containment_fraction(inner: RawDetection, ox1: int, oy1: int, ox2: int, oy2: int) -> float:
    ix1, iy1 = max(inner.x1, ox1), max(inner.y1, oy1)
    ix2, iy2 = min(inner.x2, ox2), min(inner.y2, oy2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    inner_area = max(1, inner.area)
    return inter / inner_area


def _iou(a: RawDetection, ox1: int, oy1: int, ox2: int, oy2: int) -> float:
    ix1, iy1 = max(a.x1, ox1), max(a.y1, oy1)
    ix2, iy2 = min(a.x2, ox2), min(a.y2, oy2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    other_area = max(0, ox2 - ox1) * max(0, oy2 - oy1)
    union = a.area + other_area - inter
    return inter / union if union > 0 else 0.0


@dataclass
class PersonPPE:
    person: RawDetection
    has_helmet: bool
    has_vest: bool
    gloves_present: bool | None
    helmet_confidence: float | None
    vest_confidence: float | None
    ppe_state: str  # "W" | "WH" | "WV" | "WHV"


def _best_match(
    candidates: list[RawDetection],
    ox1: int, oy1: int, ox2: int, oy2: int,
    containment_threshold: float,
    iou_threshold: float,
    min_confidence: float,
) -> RawDetection | None:
    best: RawDetection | None = None
    for cand in candidates:
        if cand.confidence < min_confidence:
            continue
        containment = _containment_fraction(cand, ox1, oy1, ox2, oy2)
        iou = _iou(cand, ox1, oy1, ox2, oy2)
        if containment >= containment_threshold or iou >= iou_threshold:
            if best is None or cand.confidence > best.confidence:
                best = cand
    return best


def associate_ppe(
    detections: list[RawDetection],
    containment_threshold: float = 0.30,
    iou_threshold: float = 0.10,
    min_confidence: float = 0.35,
    require_gloves: bool = False,
) -> list[PersonPPE]:
    """Associate helmet/vest/glove detections to each detected person.

    Helmets are matched against the person's upper-body region (top 50% of
    the bounding box); vests and gloves are matched against the full body.
    """
    persons = [d for d in detections if classify_ppe_label(d.class_name) == "person"]
    helmets = [d for d in detections if classify_ppe_label(d.class_name) == "helmet"]
    vests = [d for d in detections if classify_ppe_label(d.class_name) == "vest"]
    gloves = [d for d in detections if classify_ppe_label(d.class_name) == "glove"]

    results: list[PersonPPE] = []
    for person in persons:
        upper_y2 = person.y1 + (person.y2 - person.y1) // 2

        best_helmet = _best_match(
            helmets, person.x1, person.y1, person.x2, upper_y2,
            containment_threshold, iou_threshold, min_confidence,
        )
        best_vest = _best_match(
            vests, person.x1, person.y1, person.x2, person.y2,
            containment_threshold, iou_threshold, min_confidence,
        )
        best_glove = None
        if require_gloves:
            best_glove = _best_match(
                gloves, person.x1, person.y1, person.x2, person.y2,
                containment_threshold, iou_threshold, min_confidence,
            )

        has_helmet = best_helmet is not None
        has_vest = best_vest is not None
        if has_helmet and has_vest:
            state = "WHV"
        elif has_helmet:
            state = "WH"
        elif has_vest:
            state = "WV"
        else:
            state = "W"

        results.append(
            PersonPPE(
                person=person,
                has_helmet=has_helmet,
                has_vest=has_vest,
                gloves_present=(best_glove is not None) if require_gloves else None,
                helmet_confidence=best_helmet.confidence if best_helmet else None,
                vest_confidence=best_vest.confidence if best_vest else None,
                ppe_state=state,
            )
        )
    return results
