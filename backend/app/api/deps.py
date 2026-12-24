"""Typed FastAPI Annotated dependencies for clean injection and testing overrides."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import Depends, Header, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.cache.redis_client import RedisCache
from app.core.config import Settings, get_settings
from app.core.exceptions import AuthenticationError, RateLimitExceededError
from app.core.security import verify_api_key
from app.db.session import DatabaseManager
from app.ml.base import VisionModelProtocol
from app.repositories.inference_repo import InferenceRepository
from app.services.inference_service import InferenceService

SettingsDep = Annotated[Settings, Depends(get_settings)]


def get_db_manager(request: Request) -> DatabaseManager:
    return request.app.state.db


def get_redis_cache(request: Request) -> RedisCache:
    return request.app.state.cache


def get_ml_service(request: Request) -> VisionModelProtocol:
    return request.app.state.ml


async def get_db_session(
    db: Annotated[DatabaseManager, Depends(get_db_manager)],
) -> AsyncIterator[AsyncSession]:
    async for session in db.session():
        yield session


async def enforce_auth_and_rate_limit(
    request: Request,
    settings: SettingsDep,
    cache: Annotated[RedisCache, Depends(get_redis_cache)],
    x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
) -> None:
    if not verify_api_key(x_api_key, settings.api_keys_set):
        raise AuthenticationError("Invalid or missing API key.")
    client_host = request.client.host if request.client else "unknown"
    client_id = x_api_key or client_host
    if not await cache.allow_request(client_id):
        raise RateLimitExceededError("Rate limit exceeded. Retry shortly.")


def get_inference_service(
    settings: SettingsDep,
    cache: Annotated[RedisCache, Depends(get_redis_cache)],
    ml: Annotated[VisionModelProtocol, Depends(get_ml_service)],
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> InferenceService:
    repo = InferenceRepository(session)
    return InferenceService(settings=settings, cache=cache, ml_service=ml, repo=repo)


CacheDep = Annotated[RedisCache, Depends(get_redis_cache)]
InferenceServiceDep = Annotated[InferenceService, Depends(get_inference_service)]
