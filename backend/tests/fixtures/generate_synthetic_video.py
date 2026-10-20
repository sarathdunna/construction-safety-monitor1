#!/usr/bin/env python3
"""Regenerates synthetic_test_source.mp4 — a clearly-labeled synthetic video
used to verify the video pipeline (capture -> inference -> annotate ->
stream) end-to-end in environments without webcam access.

This is NOT real footage and will not produce meaningful person/PPE
detections — it exists to prove frames flow through the pipeline
correctly, not to validate detection accuracy. Use real site footage or a
webcam to validate a trained model (see docs/model-training.md).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

OUTPUT_PATH = Path(__file__).parent / "synthetic_test_source.mp4"
WIDTH, HEIGHT, FPS, NUM_FRAMES = 640, 480, 10, 150


def main() -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(OUTPUT_PATH), fourcc, FPS, (WIDTH, HEIGHT))

    for i in range(NUM_FRAMES):
        frame = np.full((HEIGHT, WIDTH, 3), (40, 40, 40), dtype=np.uint8)
        x = 50 + (i * 3) % (WIDTH - 150)
        cv2.rectangle(frame, (x, 120), (x + 100, 420), (90, 60, 30), -1)
        cv2.circle(frame, (x + 50, 90), 35, (180, 170, 150), -1)
        cv2.putText(frame, f"SYNTHETIC frame {i}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        writer.write(frame)

    writer.release()
    print(f"wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
