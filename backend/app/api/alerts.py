"""GET /alerts — recent PPE violation alert log.

Returns an empty list until a compatible PPE model is configured
(`PPE_MODEL_PATH`); the endpoint itself is always available so the frontend
alert panel can render its "ready but empty" state in Phase 1.
"""

from __future__ import annotations

from fastapi import APIRouter, Query, Request

from app.schemas import AlertList

router = APIRouter(tags=["alerts"])


@router.get("/alerts", response_model=AlertList)
async def get_alerts(request: Request, limit: int = Query(default=50, ge=1, le=500)) -> AlertList:
    alert_manager = request.app.state.alert_manager
    if alert_manager is None:
        return AlertList(count=0, alerts=[])
    alerts = alert_manager.recent_alerts(limit)
    return AlertList(count=len(alerts), alerts=alerts)
