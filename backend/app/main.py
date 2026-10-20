"""FastAPI application entrypoint.

Wires together configuration, the detector, the background `VideoProcessor`,
and (when a PPE model is configured) the alert pipeline. Camera capture and
inference run entirely outside the request-handling path.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, Response
from fastapi.middleware.cors import CORSMiddleware

from app.alerts import AlertManager
from app.api import alerts as alerts_api
from app.api import detections as detections_api
from app.api import health as health_api
from app.api import stream as stream_api
from app.config import get_settings
from app.detector import YoloDetector
from app.metrics import render as render_metrics
from app.storage import SQLiteAlertRepository, SnapshotStore
from app.video_stream import VideoProcessor

logging.basicConfig(
    level=logging.INFO,
    format='{"timestamp":"%(asctime)s","level":"%(levelname)s","logger":"%(name)s","message":"%(message)s"}',
)
logger = logging.getLogger("safety_monitor.main")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    app.state.settings = settings
    app.state.video_processor = None
    app.state.alert_manager = None

    logger.info("Starting Construction Safety Monitor | ppe_enabled=%s", settings.ppe_enabled)

    model_path = settings.PPE_MODEL_PATH if settings.ppe_enabled else settings.MODEL_PATH
    allowed_classes = None if settings.ppe_enabled else {"person"}
    detector = YoloDetector(
        model_path=model_path,
        device=settings.DEVICE,
        confidence_threshold=settings.CONFIDENCE_THRESHOLD,
        iou_threshold=settings.IOU_THRESHOLD,
        img_size=settings.IMG_SIZE,
        allowed_classes=allowed_classes,
    )

    alert_manager = None
    if settings.ppe_enabled:
        repository = SQLiteAlertRepository(settings.DB_PATH)
        snapshot_store = SnapshotStore(
            settings.SNAPSHOT_DIR, settings.S3_BUCKET, settings.S3_PREFIX, settings.AWS_REGION
        )
        snapshot_store.start()
        alert_manager = AlertManager(
            camera_id=settings.CAMERA_ID,
            cooldown_secs=settings.ALERT_COOLDOWN_SECS,
            dedup_grid_px=settings.ALERT_DEDUP_GRID_PX,
            max_alerts=settings.MAX_ALERTS_IN_MEMORY,
            repository=repository,
            snapshot_store=snapshot_store,
        )
        app.state.snapshot_store = snapshot_store

    processor = VideoProcessor(settings, detector, alert_manager)
    processor.start()

    app.state.video_processor = processor
    app.state.alert_manager = alert_manager

    logger.info("System ready.")
    yield

    logger.info("Shutting down...")
    processor.stop()
    if getattr(app.state, "snapshot_store", None) is not None:
        app.state.snapshot_store.stop()


app = FastAPI(
    title="Construction Safety Monitor API",
    description=(
        "Real-time PPE compliance monitoring. Phase 1 detects `person` only "
        "using a standard YOLOv8 model — PPE (helmet/vest/glove) detection "
        "and violation alerts require a custom-trained PPE_MODEL_PATH."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

_settings_for_cors = get_settings()
app.add_middleware(
    CORSMiddleware,
    allow_origins=_settings_for_cors.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health_api.router)
app.include_router(stream_api.router)
app.include_router(detections_api.router)
app.include_router(alerts_api.router)


@app.get("/metrics")
async def metrics() -> Response:
    data, content_type = render_metrics()
    return Response(content=data, media_type=content_type)


if __name__ == "__main__":
    import uvicorn

    settings = get_settings()
    uvicorn.run("app.main:app", host=settings.HOST, port=settings.PORT, reload=False)
