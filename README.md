# Construction Site Safety Monitor

Real-time video pipeline for construction-site PPE (personal protective
equipment) compliance monitoring. Processes webcam, RTSP CCTV, or video-file
input; runs YOLOv8 inference; streams annotated frames and structured
detections to a React dashboard over WebSocket; exposes Prometheus metrics;
and (once a custom PPE model is configured) generates deduplicated
violation alerts with S3-backed snapshots.

> **Decision support only.** This system requires site-specific model
> validation and must not be the sole safety control on a site. See
> [`docs/operations.md`](docs/operations.md).

## Critical model constraint — read this first

The standard COCO-pretrained YOLOv8 checkpoint (`yolov8n.pt`, etc.) detects
`person` reliably. **It does not detect helmets, safety vests, or gloves.**
There is no configuration flag that unlocks PPE detection from the generic
model — it was never trained on those classes.

- **Phase 1 (implemented now)**: the app uses the standard model for
  `person` detection only. `GET /alerts` is always available but returns an
  empty list, because no PPE violations can be determined yet.
- **Phase 2 (scaffolded, activates automatically)**: set `PPE_MODEL_PATH` to
  a model fine-tuned on `person` + `helmet` + `vest` (+ optionally
  `gloves`). PPE association, `W`/`WH`/`WV`/`WHV` classification, and
  violation alerts turn on automatically — no code changes needed. See
  [`docs/model-training.md`](docs/model-training.md) for how to train one.

## Repository structure

```
construction-safety-monitor/
├── backend/            FastAPI + OpenCV + Ultralytics YOLOv8 service
├── frontend/            React + TypeScript + Vite dashboard
├── deploy/              Docker Compose, NGINX, Prometheus, Grafana, systemd
├── scripts/              ONNX export / TensorRT build / benchmark CLIs (Phase 4)
├── docs/                 Architecture, AWS deployment, model training, operations
└── models/               (gitignored) place .pt/.onnx/.engine weights here
```

## Staged roadmap

| Phase | Status | Scope |
|---|---|---|
| 1 | **Implemented & verified** | Working video pipeline: capture, person detection, MJPEG + WebSocket streaming, REST API, Prometheus metrics |
| 2 | Scaffolded (schemas/logic written, activates with a PPE model) | Custom PPE model, W/WH/WV/WHV classification, SQLite alert log, S3 snapshots, explainability UI |
| 3 | Scaffolded (documented, not implemented) | Unsafe-behavior rules: restricted-zone intrusion, working-at-height — requires tracking/calibration/validation before trusting |
| 4 | Scaffolded (scripts provided) | ONNX export, TensorRT engine build, `TensorRTDetector`, cross-backend benchmarking |
| 5 | Scaffolded (artifacts provided) | Docker/Compose/NGINX/Gunicorn, Prometheus + Grafana + DCGM, AWS EC2 GPU deployment |

## Prerequisites

- Python 3.11 or 3.12 (the backend tests pass on 3.12; 3.11 is closest to
  the pinned dependencies)
- Node.js 18+ and npm (for the frontend — not required to run the backend
  alone)
- A webcam, an RTSP camera URL, or a sample video file
- (Optional) an NVIDIA GPU + CUDA for `DEVICE=cuda:0`
- (Optional) Docker + Docker Compose for the full deployment stack
- (Optional) an AWS account for S3 alert snapshots / EC2 GPU deployment

## Backend: install and run

```bash
cd backend
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
# GPU host only, after the base requirements:
# pip install -r requirements-gpu.txt --extra-index-url https://download.pytorch.org/whl/cu121

cp .env.example .env
# Edit .env — see "Selecting a video source" below
```

### Selecting a video source

Set `VIDEO_SOURCE` in `backend/.env`:

| Source | Value |
|---|---|
| Webcam (default device) | `VIDEO_SOURCE=0` |
| Webcam (second device) | `VIDEO_SOURCE=1` |
| RTSP CCTV camera | `VIDEO_SOURCE=rtsp://user:pass@192.168.1.50:554/stream1` |
| Video file | `VIDEO_SOURCE=/absolute/path/to/site_footage.mp4` (loops automatically at end of file) |

`MODEL_PATH=yolov8n.pt` downloads automatically via Ultralytics on first run
if not already present locally. To enable PPE detection, also set
`PPE_MODEL_PATH=models/ppe.pt` once you have a trained model (see
[`docs/model-training.md`](docs/model-training.md)) — Phase 1 works fully
without this.

### Run the backend

```bash
# from backend/, with the venv activated
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

- Dashboard-ready WebSocket stream: `ws://localhost:8000/ws/stream`
- MJPEG fallback (viewable directly in a browser `<img>` tag or by URL): `http://localhost:8000/video_feed`
- API docs: `http://localhost:8000/docs`

### Run the tests

```bash
cd backend
pytest -v
```

## Frontend: install and run

```bash
cd frontend
npm install
cp .env.example .env
# Edit .env if the backend isn't at http://localhost:8000

npm run dev
# Open http://localhost:5173
```

For a production build (also served by NGINX in the Docker Compose stack):

```bash
npm run build   # runs tsc -b && vite build, output in frontend/dist
npm run typecheck
npm run lint
```

## API and WebSocket examples

```bash
# Liveness/readiness
curl http://localhost:8000/health

# Current structured detections
curl http://localhost:8000/detections

# Recent alerts (empty list until PPE_MODEL_PATH is configured)
curl http://localhost:8000/alerts

# Prometheus metrics
curl http://localhost:8000/metrics
```

WebSocket (Python example):

```python
import asyncio
import json
import websockets

async def main():
    async with websockets.connect("ws://localhost:8000/ws/stream") as ws:
        async for message in ws:
            if isinstance(message, bytes):
                print(f"frame: {len(message)} bytes JPEG")
            else:
                payload = json.loads(message)
                if payload["type"] == "detections":
                    print(payload["data"]["person_count"], "person(s), fps=", payload["data"]["fps"])

asyncio.run(main())
```

## Docker Compose (full stack)

```bash
cp backend/.env.example backend/.env   # edit as needed
docker compose -f deploy/docker-compose.yml up -d --build
# GPU host:
# docker compose -f deploy/docker-compose.yml -f deploy/docker-compose.gpu.yml up -d --build
```

Services: `backend` (:8000), `frontend`/NGINX (:80), `prometheus` (:9090),
`grafana` (:3000, provisioned dashboard included), `node_exporter` (:9100),
and (GPU override) `dcgm_exporter` (:9400). See
[`docs/aws-deployment.md`](docs/aws-deployment.md) for a full EC2
walkthrough.

## Troubleshooting

**Webcam access fails / "Cannot open video source: 0"**
- Confirm no other application (Zoom, Teams, another instance of this app)
  is holding the camera.
- On Windows, check Settings → Privacy → Camera → "Let desktop apps access
  your camera" is enabled.
- On Linux, confirm your user is in the `video` group and `/dev/video0`
  exists (`ls /dev/video*`).
- Try `VIDEO_SOURCE=1` if you have multiple capture devices.
- As a fallback for development/CI environments without camera access, point
  `VIDEO_SOURCE` at a video file instead — the pipeline is identical.

**RTSP source keeps reconnecting**
- Verify the RTSP URL works in VLC/ffplay first, independent of this app.
- Check `RECONNECT_DELAY_SECS`/`MAX_RECONNECT_DELAY_SECS` in `.env` —
  `VideoProcessor` retries with exponential backoff and logs
  `source_connect_failed`/`frame_read_failed` JSON events; check backend
  logs for the underlying OpenCV error.

**CUDA not detected / `DEVICE=cuda:0` falls back to CPU speed**
- Verify the driver: `nvidia-smi`.
- Verify PyTorch sees the GPU:
  `python -c "import torch; print(torch.cuda.is_available())"`.
- Install `requirements-gpu.txt` with the CUDA-matched extra index URL
  (see `backend/requirements-gpu.txt` header comment) — the base
  `requirements.txt` installs a CPU-compatible PyTorch build.

**Model download fails (`yolov8n.pt` not found and no internet)**
- Ultralytics downloads pretrained weights on first use. If the host has no
  internet access, pre-download the file on a connected machine and set
  `MODEL_PATH` to its local path.
- For `PPE_MODEL_PATH`, there is no download — you must train or obtain a
  custom weights file yourself (see `docs/model-training.md`); the app logs
  a clear warning and lets Ultralytics attempt (and fail) the load if the
  path doesn't exist.

**`/alerts` is always empty**
- Expected in Phase 1. It only populates once `PPE_MODEL_PATH` is set to a
  model that actually detects helmet/vest classes.

## Further reading

- [`docs/architecture.md`](docs/architecture.md) — pipeline design, why capture is single-threaded, detector abstraction
- [`docs/model-training.md`](docs/model-training.md) — training/validating a custom PPE model
- [`docs/aws-deployment.md`](docs/aws-deployment.md) — EC2 GPU deployment, IAM, TLS, cost/privacy/retention
- [`docs/operations.md`](docs/operations.md) — health checks, logs, scaling, incident response

## Licence

GNU AGPL-3.0. See [LICENSE](LICENSE). The project builds on [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics), which is AGPL-3.0, so this repository uses the same licence. Model weights and datasets are not part of this repository and stay under their own terms.
