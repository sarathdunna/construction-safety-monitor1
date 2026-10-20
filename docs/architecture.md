# Architecture

## Pipeline

```
Camera / RTSP / video file
        |
        v
OpenCV capture worker  (VideoProcessor, one background thread)
        |
        v
YOLO inference worker  (Detector: YoloDetector today, TensorRTDetector in Phase 4)
        |
        v
PPE association + safety-rule engine  (ppe_logic.py, alerts.py — inactive without PPE_MODEL_PATH)
        |
        v
Annotated JPEG frame + structured DetectionSnapshot (thread-safe shared state)
        |
        +--> WebSocket /ws/stream  --> React dashboard
        +--> REST /detections, /alerts, /video_feed
        +--> Prometheus /metrics
        +--> Alert snapshot uploader (local disk or S3, background thread)
```

## Why a single background worker, not per-request capture

Opening a `cv2.VideoCapture` per HTTP/WebSocket client would mean N clients
= N camera connections = N model inferences per frame, which does not scale
and can overwhelm an RTSP camera's connection limit. Instead,
`VideoProcessor` (backend/app/video_stream.py) owns exactly one capture and
one detector instance in a daemon thread. All read paths — the MJPEG
generator, the WebSocket handler, and the `/detections` endpoint — only
read the latest annotated JPEG and the latest `DetectionSnapshot` from
thread-safe shared state (guarded by a single `threading.Lock`). The
asyncio event loop that serves HTTP/WS requests is never blocked by frame
capture or model inference.

## Detector abstraction

`app/detector.py` defines a `Detector` protocol: any backend exposing
`infer(frame, camera_id) -> (detections, inference_ms)` and `close()` can be
swapped in without touching `video_stream.py`. Phase 1 ships `YoloDetector`
(Ultralytics PyTorch, CPU or CUDA). Phase 4 adds a `TensorRTDetector`
following the same protocol, selected via `INFERENCE_BACKEND`-style config
without changing calling code.

## Why the PPE model replaces, not supplements, the COCO model

When `PPE_MODEL_PATH` is set, the app loads *that* model as the primary
detector instead of running both the COCO model and the PPE model per
frame. A model fine-tuned for `person`, `helmet`, `vest` (and optionally
`gloves`) already predicts `person` boxes, so running a second model would
double inference cost for no benefit and risks the two models disagreeing
on person boxes used for association. See `backend/app/main.py`'s lifespan
function for the selection logic, and `docs/model-training.md` for how to
produce such a model.

## PPE association

`app/ppe_logic.py` implements a purely geometric association: for each
detected person, helmet candidates are matched against the top half of the
person's bounding box (helmets are worn on the head), and vest/glove
candidates against the full body box. A candidate is associated if it
clears a containment-fraction OR IoU threshold and its own confidence meets
`PPE_MIN_CONFIDENCE`; the highest-confidence qualifying candidate wins. See
the module docstring for full assumptions and limitations (no identity
tracking, no temporal smoothing, occlusion sensitivity).

## Alerting

`app/alerts.py` converts per-person PPE association results into `Alert`
records only when `settings.ppe_enabled` is true. To avoid "alert storms"
from a worker standing still without a helmet, alerts are deduplicated per
`(camera_id, violation_type, spatial grid cell)` key with a configurable
cooldown (`ALERT_COOLDOWN_SECS`). Alerts are persisted via an
`AlertRepository` interface (`SQLiteAlertRepository` in Phase 2; swappable
for PostgreSQL later) and snapshot crops are stored via `SnapshotStore`
(local disk, or S3 when `S3_BUCKET` is set) on a background thread so S3
latency never blocks the video loop.

## Metrics

`app/metrics.py` exposes Prometheus counters/gauges/histograms on a private
`CollectorRegistry` (avoids "duplicated timeseries" errors on reload):
`detections_total{class_name,camera_id}`, `alerts_total{violation_type,camera_id}`,
`processing_fps{camera_id}`, `inference_latency_ms{camera_id}` (histogram),
and `frame_processing_failures_total{camera_id,reason}`.

## Frontend

A React + TypeScript dashboard connects to `WS /ws/stream`, rendering the
binary JPEG frames as they arrive and updating detection/alert state from
interleaved JSON messages. It never opens its own video capture — all
frames come from the shared backend stream. See `frontend/src/App.tsx` and
`frontend/src/services/api.ts`.
