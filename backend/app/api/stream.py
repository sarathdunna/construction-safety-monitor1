"""Video streaming endpoints.

* `GET /video_feed` — MJPEG fallback stream (works in a plain <img> tag).
* `WS /ws/stream` — binary JPEG frames interleaved with JSON detection/health
  messages, consumed by the React dashboard.

Both endpoints only ever read the latest frame from the shared
`VideoProcessor` — they never open their own camera capture, so any number
of browser clients can connect without multiplying camera load.
"""

from __future__ import annotations

import asyncio
import logging

from fastapi import APIRouter, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse

logger = logging.getLogger("safety_monitor.stream")

router = APIRouter(tags=["stream"])

_MJPEG_BOUNDARY = b"--frame"
_POLL_INTERVAL_SECS = 0.05


async def _mjpeg_generator(request: Request):
    processor = request.app.state.video_processor
    last_sent: bytes | None = None
    while True:
        if await request.is_disconnected():
            break
        jpeg = processor.get_latest_jpeg() if processor else None
        if jpeg is not None and jpeg is not last_sent:
            last_sent = jpeg
            yield (
                _MJPEG_BOUNDARY + b"\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
            )
        await asyncio.sleep(_POLL_INTERVAL_SECS)


@router.get("/video_feed")
async def video_feed(request: Request) -> StreamingResponse:
    return StreamingResponse(
        _mjpeg_generator(request),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@router.websocket("/ws/stream")
async def ws_stream(websocket: WebSocket) -> None:
    await websocket.accept()
    processor = websocket.app.state.video_processor
    last_sent: bytes | None = None
    try:
        while True:
            jpeg = processor.get_latest_jpeg() if processor else None
            snapshot = processor.get_latest_snapshot() if processor else None

            if jpeg is not None and jpeg is not last_sent:
                last_sent = jpeg
                await websocket.send_bytes(jpeg)

            if snapshot is not None:
                await websocket.send_json({"type": "detections", "data": snapshot.model_dump()})
            else:
                await websocket.send_json({"type": "status", "data": {"connected": False}})

            await asyncio.sleep(_POLL_INTERVAL_SECS)
    except WebSocketDisconnect:
        logger.info("ws_stream client disconnected")
    except Exception as exc:  # pragma: no cover - defensive
        logger.error("ws_stream error: %s", exc)
