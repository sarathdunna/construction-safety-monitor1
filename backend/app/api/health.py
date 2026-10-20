"""GET /health — liveness/readiness endpoint."""

from __future__ import annotations

import time

from fastapi import APIRouter, Request

from app.schemas import HealthStatus

router = APIRouter(tags=["health"])

_start_time = time.time()


@router.get("/health", response_model=HealthStatus)
async def health(request: Request) -> HealthStatus:
    processor = request.app.state.video_processor
    settings = request.app.state.settings
    return HealthStatus(
        status="healthy",
        model_loaded=processor is not None,
        ppe_model_loaded=bool(settings.ppe_enabled),
        video_source_connected=processor.is_connected() if processor else False,
        camera_id=settings.CAMERA_ID,
        device=settings.DEVICE,
        uptime_seconds=round(time.time() - _start_time, 1),
    )
