"""Background video capture + inference worker.

`VideoProcessor` owns exactly one `cv2.VideoCapture` and one detector
instance, running inference in a single background thread. All API/WS
handlers read the latest annotated frame and structured detections from
thread-safe shared state — no per-client capture, no blocking of the asyncio
event loop.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from app.alerts import AlertManager
from app.config import Settings
from app.detector import Detector, RawDetection
from app.metrics import (
    alerts_total,
    detections_total,
    frame_processing_failures_total,
    inference_latency_ms,
    processing_fps,
)
from app.ppe_logic import PersonPPE, associate_ppe, classify_ppe_label
from app.schemas import BoundingBox, Detection, DetectionSnapshot, PersonStatus, PPEState

logger = logging.getLogger("safety_monitor.video_stream")

_STATE_COLOR = (0, 200, 80)      # green: compliant / plain detection
_VIOLATION_COLOR = (0, 0, 220)   # red: PPE violation
_TEXT_BG = (20, 20, 20)


def _is_local_file(source: str) -> bool:
    return Path(source).expanduser().exists() and not source.isdigit()


def _open_capture(source: str, width: int, height: int, target_fps: int) -> cv2.VideoCapture:
    cap_source: int | str = int(source) if source.isdigit() else source
    cap = cv2.VideoCapture(cap_source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video source: {source}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, target_fps)
    return cap


class VideoProcessor:
    """Owns capture + inference for a single camera; runs in a daemon thread."""

    def __init__(self, settings: Settings, detector: Detector, alert_manager: Optional[AlertManager]) -> None:
        self.settings = settings
        self.detector = detector
        self.alert_manager = alert_manager
        self.ppe_enabled = settings.ppe_enabled

        self._lock = threading.Lock()
        self._latest_jpeg: Optional[bytes] = None
        self._latest_snapshot: Optional[DetectionSnapshot] = None
        self._source_connected = False
        self._fps = 0.0

        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._is_file_source = _is_local_file(settings.VIDEO_SOURCE)

    # ── Lifecycle ─────────────────────────────────────────────────────────

    def start(self) -> None:
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True, name="video-processor")
        self._thread.start()
        logger.info(json.dumps({"event": "video_processor_started", "camera_id": self.settings.CAMERA_ID}))

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=10)
        self.detector.close()
        logger.info(json.dumps({"event": "video_processor_stopped", "camera_id": self.settings.CAMERA_ID}))

    # ── Thread-safe accessors ────────────────────────────────────────────

    def get_latest_jpeg(self) -> Optional[bytes]:
        with self._lock:
            return self._latest_jpeg

    def get_latest_snapshot(self) -> Optional[DetectionSnapshot]:
        with self._lock:
            return self._latest_snapshot

    def is_connected(self) -> bool:
        with self._lock:
            return self._source_connected

    # ── Worker loop ───────────────────────────────────────────────────────

    def _run(self) -> None:
        settings = self.settings
        reconnect_delay = settings.RECONNECT_DELAY_SECS
        cap: Optional[cv2.VideoCapture] = None
        prev_time = time.perf_counter()

        while self._running:
            if cap is None:
                try:
                    cap = _open_capture(
                        settings.VIDEO_SOURCE, settings.FRAME_WIDTH, settings.FRAME_HEIGHT, settings.TARGET_FPS
                    )
                    with self._lock:
                        self._source_connected = True
                    reconnect_delay = settings.RECONNECT_DELAY_SECS
                    logger.info(json.dumps({"event": "source_connected", "source": settings.VIDEO_SOURCE}))
                except Exception as exc:
                    logger.error(json.dumps({"event": "source_connect_failed", "reason": str(exc)}))
                    frame_processing_failures_total.labels(
                        camera_id=settings.CAMERA_ID, reason="connect_failed"
                    ).inc()
                    with self._lock:
                        self._source_connected = False
                    time.sleep(reconnect_delay)
                    reconnect_delay = min(reconnect_delay * 2, settings.MAX_RECONNECT_DELAY_SECS)
                    continue

            ok, frame = cap.read()
            if not ok:
                if self._is_file_source:
                    # End of a finite video file: loop back to the start.
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                logger.warning(json.dumps({"event": "frame_read_failed", "source": settings.VIDEO_SOURCE}))
                frame_processing_failures_total.labels(camera_id=settings.CAMERA_ID, reason="read_failed").inc()
                cap.release()
                cap = None
                with self._lock:
                    self._source_connected = False
                time.sleep(reconnect_delay)
                reconnect_delay = min(reconnect_delay * 2, settings.MAX_RECONNECT_DELAY_SECS)
                continue

            frame_start = time.perf_counter()
            try:
                self._process_frame(frame)
            except Exception as exc:
                logger.error(json.dumps({"event": "inference_failed", "reason": str(exc)}))
                frame_processing_failures_total.labels(camera_id=settings.CAMERA_ID, reason="inference_error").inc()
                continue

            if self._is_file_source:
                # Cameras deliver frames in real time; a file would otherwise be
                # read as fast as inference runs, so pace it to TARGET_FPS.
                remaining = 1.0 / settings.TARGET_FPS - (time.perf_counter() - frame_start)
                if remaining > 0:
                    time.sleep(remaining)

            now = time.perf_counter()
            self._fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now
            processing_fps.labels(camera_id=settings.CAMERA_ID).set(self._fps)

        if cap is not None:
            cap.release()

    def _process_frame(self, frame: np.ndarray) -> None:
        settings = self.settings
        camera_id = settings.CAMERA_ID

        raw_detections, inference_ms = self.detector.infer(frame, camera_id)
        inference_latency_ms.labels(camera_id=camera_id).observe(inference_ms)
        for det in raw_detections:
            detections_total.labels(class_name=det.class_name, camera_id=camera_id).inc()

        persons: list[PersonPPE] = []
        if self.ppe_enabled:
            persons = associate_ppe(
                raw_detections,
                containment_threshold=settings.PPE_CONTAINMENT_THRESHOLD,
                iou_threshold=settings.PPE_ASSOCIATION_IOU,
                min_confidence=settings.PPE_MIN_CONFIDENCE,
                require_gloves=settings.REQUIRE_GLOVES,
            )
            if self.alert_manager is not None:
                new_alerts = self.alert_manager.evaluate(persons, frame, settings.REQUIRE_GLOVES)
                for alert in new_alerts:
                    alerts_total.labels(violation_type=alert.violation_type, camera_id=camera_id).inc()

        annotated = self._annotate(frame, raw_detections, persons)
        ok, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, settings.JPEG_QUALITY])
        jpeg_bytes = buf.tobytes() if ok else None

        person_count = sum(1 for d in raw_detections if classify_ppe_label(d.class_name) == "person")
        snapshot = DetectionSnapshot(
            camera_id=camera_id,
            timestamp=time.time(),
            fps=round(self._fps, 1),
            inference_ms=round(inference_ms, 2),
            person_count=person_count,
            detections=[self._to_detection(d) for d in raw_detections],
            persons=[self._to_person_status(p) for p in persons],
            ppe_enabled=self.ppe_enabled,
            model_path=settings.PPE_MODEL_PATH if self.ppe_enabled else settings.MODEL_PATH,
            ppe_model_path=settings.PPE_MODEL_PATH,
            device=settings.DEVICE,
        )

        with self._lock:
            self._latest_jpeg = jpeg_bytes
            self._latest_snapshot = snapshot

    @staticmethod
    def _to_detection(d: RawDetection) -> Detection:
        return Detection(
            class_name=d.class_name,
            confidence=round(d.confidence, 3),
            bbox=BoundingBox(x1=d.x1, y1=d.y1, x2=d.x2, y2=d.y2),
            timestamp=d.timestamp,
            camera_id=d.camera_id,
        )

    @staticmethod
    def _to_person_status(p: PersonPPE) -> PersonStatus:
        return PersonStatus(
            bbox=BoundingBox(x1=p.person.x1, y1=p.person.y1, x2=p.person.x2, y2=p.person.y2),
            confidence=round(p.person.confidence, 3),
            ppe_state=PPEState(p.ppe_state),
            has_helmet=p.has_helmet,
            has_vest=p.has_vest,
            gloves_present=p.gloves_present,
            helmet_confidence=round(p.helmet_confidence, 3) if p.helmet_confidence else None,
            vest_confidence=round(p.vest_confidence, 3) if p.vest_confidence else None,
        )

    def _annotate(
        self, frame: np.ndarray, detections: list[RawDetection], persons: list[PersonPPE]
    ) -> np.ndarray:
        annotated = frame.copy()
        violating_person_ids = {
            id(p.person) for p in persons if self.ppe_enabled and (not p.has_helmet or not p.has_vest)
        }

        for det in detections:
            color = _VIOLATION_COLOR if id(det) in violating_person_ids else _STATE_COLOR
            cv2.rectangle(annotated, (det.x1, det.y1), (det.x2, det.y2), color, 2)
            label = f"{det.class_name} {det.confidence:.2f}"
            self._draw_label(annotated, label, det.x1, det.y1, color)

        if self.ppe_enabled:
            for p in persons:
                tags = []
                if not p.has_helmet:
                    tags.append("NO HELMET")
                if not p.has_vest:
                    tags.append("NO VEST")
                if tags:
                    self._draw_label(
                        annotated, " / ".join(tags), p.person.x1, max(0, p.person.y1 - 22), _VIOLATION_COLOR
                    )

        timestamp_str = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        overlay_text = f"{timestamp_str}  |  FPS: {self._fps:.1f}  |  {self.settings.CAMERA_ID}"
        cv2.putText(annotated, overlay_text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2, cv2.LINE_AA)
        return annotated

    @staticmethod
    def _draw_label(img: np.ndarray, text: str, x: int, y: int, color: tuple) -> None:
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        y = max(th + 6, y)
        cv2.rectangle(img, (x, y - th - 6), (x + tw + 4, y), color, -1)
        cv2.putText(img, text, (x + 2, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
