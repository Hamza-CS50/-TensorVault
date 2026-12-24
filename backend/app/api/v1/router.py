"""Aggregated v1 API router."""

from __future__ import annotations

from fastapi import APIRouter

from app.api.v1.endpoints import health, inference

api_router = APIRouter()
api_router.include_router(health.router)
api_router.include_router(inference.router)
