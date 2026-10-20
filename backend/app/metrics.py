"""Prometheus metrics for the safety monitor.

Uses a dedicated `CollectorRegistry` (rather than the global default) so the
module can be safely re-imported (e.g. under pytest or uvicorn --reload)
without raising "Duplicated timeseries in CollectorRegistry" errors.
"""

from __future__ import annotations

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

REGISTRY = CollectorRegistry()

detections_total = Counter(
    "detections_total",
    "Total object detections",
    ["class_name", "camera_id"],
    registry=REGISTRY,
)

alerts_total = Counter(
    "alerts_total",
    "Total PPE violation alerts",
    ["violation_type", "camera_id"],
    registry=REGISTRY,
)

processing_fps = Gauge(
    "processing_fps",
    "Current end-to-end frame processing rate",
    ["camera_id"],
    registry=REGISTRY,
)

inference_latency_ms = Histogram(
    "inference_latency_ms",
    "Model inference duration in milliseconds",
    ["camera_id"],
    buckets=(5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 500, 1000),
    registry=REGISTRY,
)

frame_processing_failures_total = Counter(
    "frame_processing_failures_total",
    "Frame capture/inference failures",
    ["camera_id", "reason"],
    registry=REGISTRY,
)


def render() -> tuple[bytes, str]:
    return generate_latest(REGISTRY), CONTENT_TYPE_LATEST
