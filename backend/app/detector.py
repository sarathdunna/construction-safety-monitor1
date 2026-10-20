"""Detector abstraction over YOLO backends.

Phase 1 ships `YoloDetector` (Ultralytics PyTorch). The `Detector` protocol is
designed so a future `TensorRTDetector` (Phase 4) can be dropped in without
touching `video_stream.py` — both return the same normalized `RawDetection`
list.

IMPORTANT: the standard COCO-pretrained YOLOv8 checkpoint (`yolov8n.pt`, etc.)
only knows COCO classes such as `person`. It does NOT reliably detect
construction helmets, safety vests, or gloves. PPE-specific detection
requires a model fine-tuned on a PPE dataset (see docs/model-training.md),
supplied via `PPE_MODEL_PATH`. Never treat COCO `person`-only output as PPE
compliance data.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

logger = logging.getLogger("safety_monitor.detector")


@dataclass(frozen=True)
class RawDetection:
    """A single detection normalized to pixel coordinates in the source frame."""

    class_name: str
    confidence: float
    x1: int
    y1: int
    x2: int
    y2: int
    timestamp: float
    camera_id: str

    @property
    def cx(self) -> int:
        return (self.x1 + self.x2) // 2

    @property
    def cy(self) -> int:
        return (self.y1 + self.y2) // 2

    @property
    def area(self) -> int:
        return max(0, self.x2 - self.x1) * max(0, self.y2 - self.y1)


class Detector(Protocol):
    """Common interface implemented by every inference backend."""

    class_names: dict[int, str]

    def infer(self, frame: np.ndarray, camera_id: str) -> tuple[list[RawDetection], float]:
        """Run inference on a BGR frame. Returns (detections, inference_ms)."""
        ...

    def close(self) -> None:
        ...


class YoloDetector:
    """Ultralytics YOLOv8 (PyTorch) detector for CPU or CUDA devices."""

    def __init__(
        self,
        model_path: str,
        device: str = "cpu",
        confidence_threshold: float = 0.4,
        iou_threshold: float = 0.45,
        img_size: int = 640,
        allowed_classes: set[str] | None = None,
    ) -> None:
        if not Path(model_path).exists():
            logger.warning(
                "Model path '%s' does not exist locally; Ultralytics will attempt to "
                "download it if it is a known pretrained alias (e.g. yolov8n.pt).",
                model_path,
            )
        self.model_path = model_path
        self.device = device
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.img_size = img_size
        self.allowed_classes = allowed_classes

        from ultralytics import YOLO  # imported lazily so tests can stub this module

        self._model = YOLO(model_path)
        try:
            self._model.to(device)
        except Exception:
            logger.warning("Could not move model to device=%s; using default placement", device)
        self.class_names: dict[int, str] = {
            int(k): str(v).lower() for k, v in self._model.names.items()
        }
        logger.info(
            "YoloDetector ready | model=%s device=%s classes=%s",
            model_path, device, list(self.class_names.values()),
        )

    def infer(self, frame: np.ndarray, camera_id: str) -> tuple[list[RawDetection], float]:
        t0 = time.perf_counter()
        results = self._model.predict(
            source=frame,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            imgsz=self.img_size,
            device=self.device,
            verbose=False,
        )
        inference_ms = (time.perf_counter() - t0) * 1000.0

        detections: list[RawDetection] = []
        ts = time.time()
        if results:
            result = results[0]
            names = {int(k): str(v).lower() for k, v in result.names.items()}
            for box in result.boxes:
                cls_id = int(box.cls[0])
                label = names.get(cls_id, f"class_{cls_id}")
                if self.allowed_classes is not None and label not in self.allowed_classes:
                    continue
                x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
                detections.append(
                    RawDetection(
                        class_name=label,
                        confidence=float(box.conf[0]),
                        x1=x1, y1=y1, x2=x2, y2=y2,
                        timestamp=ts,
                        camera_id=camera_id,
                    )
                )
        return detections, inference_ms

    def close(self) -> None:
        self._model = None
