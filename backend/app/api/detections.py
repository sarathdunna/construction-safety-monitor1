"""GET /detections — current structured detection snapshot."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from app.schemas import DetectionSnapshot

router = APIRouter(tags=["detections"])


@router.get("/detections", response_model=DetectionSnapshot)
async def get_detections(request: Request) -> DetectionSnapshot:
    processor = request.app.state.video_processor
    if processor is None:
        raise HTTPException(status_code=503, detail="Video processor not initialized")
    snapshot = processor.get_latest_snapshot()
    if snapshot is None:
        raise HTTPException(status_code=503, detail="No frame processed yet")
    return snapshot
