"""Liveness and readiness probes verifying Postgres, Redis, and ML weights."""

from __future__ import annotations

from fastapi import APIRouter, Request, status
from fastapi.responses import ORJSONResponse

from app.schemas.inference import HealthResponse

router = APIRouter(prefix="/health", tags=["Health"])


@router.get("/live", status_code=status.HTTP_200_OK)
async def liveness() -> dict[str, str]:
    return {"status": "alive"}


@router.get("/ready", response_model=HealthResponse)
async def readiness(request: Request) -> ORJSONResponse:
    db_ok = await request.app.state.db.ping()
    redis_ok = await request.app.state.cache.ping()
    ml_ok = bool(request.app.state.ml.is_ready)

    overall_ok = db_ok and redis_ok and ml_ok
    payload = HealthResponse(
        status="ready" if overall_ok else "degraded",
        database=db_ok,
        redis=redis_ok,
        ml_model=ml_ok,
        device=request.app.state.ml.device_name,
    )
    return ORJSONResponse(
        status_code=status.HTTP_200_OK if overall_ok else status.HTTP_503_SERVICE_UNAVAILABLE,
        content=payload.model_dump(),
    )
