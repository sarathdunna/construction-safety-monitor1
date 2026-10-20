"""Benchmark harness for comparing inference backends (Phase 4).

Runs a detector against a fixed set of frames sampled from a video source
and reports latency/FPS statistics. Used by `scripts/benchmark_models.py`,
which handles CLI argument parsing and report output; this module contains
the reusable measurement logic so it can also be exercised from tests.

Never hard-code results here — every number must come from an actual run
against the hardware present at execution time.
"""

from __future__ import annotations

import platform
import statistics
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from app.detector import Detector


@dataclass
class BenchmarkResult:
    backend_name: str
    model_path: str
    device: str
    num_frames: int
    latencies_ms: list[float] = field(default_factory=list)

    @property
    def mean_ms(self) -> float:
        return statistics.mean(self.latencies_ms) if self.latencies_ms else 0.0

    @property
    def p50_ms(self) -> float:
        return statistics.median(self.latencies_ms) if self.latencies_ms else 0.0

    @property
    def p95_ms(self) -> float:
        if not self.latencies_ms:
            return 0.0
        s = sorted(self.latencies_ms)
        idx = min(len(s) - 1, int(round(0.95 * (len(s) - 1))))
        return s[idx]

    @property
    def mean_fps(self) -> float:
        return 1000.0 / self.mean_ms if self.mean_ms > 0 else 0.0

    def to_dict(self) -> dict:
        return {
            "backend": self.backend_name,
            "model_path": self.model_path,
            "device": self.device,
            "num_frames": self.num_frames,
            "mean_ms": round(self.mean_ms, 2),
            "p50_ms": round(self.p50_ms, 2),
            "p95_ms": round(self.p95_ms, 2),
            "mean_fps": round(self.mean_fps, 2),
            "hardware": platform.platform(),
            "processor": platform.processor(),
        }


def load_sample_frames(video_source: str, num_frames: int, resize: tuple[int, int] | None = None) -> list[np.ndarray]:
    """Reads up to `num_frames` frames from a video source for repeatable benchmarking."""
    cap_source: int | str = int(video_source) if video_source.isdigit() else video_source
    cap = cv2.VideoCapture(cap_source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video source for benchmarking: {video_source}")

    frames: list[np.ndarray] = []
    try:
        while len(frames) < num_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if resize is not None:
                frame = cv2.resize(frame, resize)
            frames.append(frame)
    finally:
        cap.release()

    if not frames:
        raise RuntimeError(f"No frames could be read from source: {video_source}")
    return frames


def run_benchmark(
    detector: Detector,
    frames: list[np.ndarray],
    backend_name: str,
    model_path: str,
    device: str,
    camera_id: str = "benchmark",
    warmup: int = 3,
) -> BenchmarkResult:
    """Runs `detector.infer` over `frames`, discarding `warmup` iterations."""
    for i in range(min(warmup, len(frames))):
        detector.infer(frames[i % len(frames)], camera_id)

    result = BenchmarkResult(backend_name=backend_name, model_path=model_path, device=device, num_frames=len(frames))
    for frame in frames:
        t0 = time.perf_counter()
        detector.infer(frame, camera_id)
        result.latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    return result
