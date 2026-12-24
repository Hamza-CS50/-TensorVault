"""FastAPI application factory with lifespan resource management and observability."""

from __future__ import annotations

import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import ORJSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from app.api.v1.router import api_router
from app.cache.redis_client import RedisCache
from app.core.config import get_settings
from app.core.exceptions import register_exception_handlers
from app.core.logging import configure_logging, get_logger, request_id_ctx
from app.db.session import DatabaseManager
from app.ml.model_service import PretrainedVisionService

REQUEST_COUNT = Counter(
    "tensorvault_http_requests_total",
    "Total HTTP requests served",
    ["method", "path", "status"],
)
REQUEST_LATENCY = Histogram(
    "tensorvault_http_request_duration_seconds",
    "HTTP request latency histogram",
    ["method", "path"],
)

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize Postgres pool, Redis cache, and pretrained ML models on boot."""
    settings = get_settings()
    configure_logging(settings.log_level)

    db = DatabaseManager(settings)
    cache = RedisCache(settings)
    ml = PretrainedVisionService(settings)

    app.state.db = db
    app.state.cache = cache
    app.state.ml = ml

    await ml.warmup()
    logger.info("application_started", environment=settings.environment)
    try:
        yield
    finally:
        logger.info("application_shutting_down")
        await ml.shutdown()
        await cache.close()
        await db.dispose()


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version="1.0.0",
        default_response_class=ORJSONResponse,
        lifespan=lifespan,
        docs_url="/docs" if settings.environment != "production" else None,
        redoc_url=None,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", settings.api_key_header, "X-Request-ID"],
        expose_headers=["X-Cache", "X-Image-Hash", "X-Request-ID"],
    )

    @app.middleware("http")
    async def correlation_and_metrics(request: Request, call_next) -> Response:
        req_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        token = request_id_ctx.set(req_id)
        started = time.perf_counter()
        try:
            response = await call_next(request)
        finally:
            request_id_ctx.reset(token)

        elapsed = time.perf_counter() - started
        route = request.scope.get("route")
        route_path = route.path if route is not None else request.url.path
        REQUEST_COUNT.labels(request.method, route_path, str(response.status_code)).inc()
        REQUEST_LATENCY.labels(request.method, route_path).observe(elapsed)
        response.headers["X-Request-ID"] = req_id
        return response

    register_exception_handlers(app)
    app.include_router(api_router, prefix=settings.api_v1_prefix)

    @app.get("/metrics", include_in_schema=False)
    async def prometheus_metrics() -> Response:
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app


app = create_app()
